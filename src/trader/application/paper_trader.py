"""Modo Paper Trading (simulación en vivo conectada al JournalService)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from trader.application.journal_service import JournalService
from trader.domain.events import (
    CandleUpdated,
    PaperPositionUpdated,
    PaperTradeClosed,
    PositionPriceTick,
    SignalConfirmed,
    StrategyContextUpdated,
    TradeLevelsUpdated,
)
from trader.domain.journal.context import normalize_origin
from trader.domain.journal.levels import HitLevel, check_sl_tp_hit, replay_offline_candles
from trader.domain.models import Candle, MarketType, Side, TradeRecord


@dataclass(frozen=True, slots=True)
class PaperAccountConfig:
    initial_balance: float = 10_000.0
    risk_per_trade_pct: float = 1.0
    auto_execute_signals: bool = True


@dataclass(slots=True)
class _PaperPosition:
    trade: TradeRecord
    risk_amount: float
    worst_price: float = 0.0
    best_price: float = 0.0

    def update_excursions(self, high: float, low: float) -> None:
        if self.trade.side is Side.BUY:
            if low < self.worst_price:
                self.worst_price = low
            if high > self.best_price:
                self.best_price = high
        else:
            if high > self.worst_price:
                self.worst_price = high
            if low < self.best_price:
                self.best_price = low


class PaperTrader:
    """Ejecuta señales confirmadas en simulado y registra cada trade en el diario."""

    def __init__(
        self,
        journal: JournalService,
        config: PaperAccountConfig | None = None,
        market: MarketType = MarketType.CRYPTO,
        publish: Callable[[object], None] | None = None,
    ) -> None:
        self._journal = journal
        self._cfg = config or PaperAccountConfig()
        self._publish = publish or (lambda _evt: None)
        self.market = market
        self.enabled: bool = True
        self.delegated_to_autopilot: bool = False
        self.balance: float = self._cfg.initial_balance
        self._open_positions: dict[str, _PaperPosition] = {}
        self._last_ctx_by_symbol: dict[str, StrategyContextUpdated] = {}

    @property
    def open_positions(self) -> dict[str, TradeRecord]:
        return {sym: pos.trade for sym, pos in self._open_positions.items()}

    def track_existing(
        self,
        trades: Sequence[TradeRecord],
        *,
        candles_loader: Callable[[str, str, int], Sequence[Candle]] | None = None,
    ) -> list[TradeRecord]:
        """Re-hidrata posiciones Paper abiertas tras reinicio + catch-up offline High/Low."""
        closed_offline: list[TradeRecord] = []
        for t in trades:
            if t.closed_at is None and normalize_origin(t.origin) == "paper":
                sym = t.symbol.upper()
                risk_amount = self.balance * (self._cfg.risk_per_trade_pct / 100.0)
                worst_p = t.entry_price
                best_p = t.entry_price
                if candles_loader is not None:
                    opened_ms = int(t.opened_at.timestamp() * 1000.0)
                    candles = candles_loader(sym, t.timeframe, opened_ms)
                    res = replay_offline_candles(
                        side=t.side,
                        entry_price=t.entry_price,
                        stop_loss=t.stop_loss,
                        take_profit=t.take_profit,
                        opened_at_ms=opened_ms,
                        candles=candles,
                    )
                    worst_p, best_p = res.worst_price, res.best_price
                    if res.hit_level is not None and res.hit_price is not None:
                        closed_at = (
                            datetime.fromtimestamp(res.hit_close_time_ms / 1000.0, tz=UTC)
                            if res.hit_close_time_ms is not None
                            else datetime.now(tz=UTC)
                        )
                        closed = self._journal.close_trade(
                            t.trade_id,
                            exit_price=res.hit_price,
                            risk_amount=risk_amount,
                            closed_at=closed_at,
                            worst_price=worst_p,
                            best_price=best_p,
                            extra_note=(
                                f"Cierre offline (catch-up): tocó {res.hit_level.value} "
                                f"en {res.hit_price:,.5f} mientras la app estuvo cerrada."
                            ),
                        )
                        if closed.pnl is not None:
                            self.balance += closed.pnl
                        self._publish(
                            PaperTradeClosed(
                                trade=closed,
                                balance=self.balance,
                                open_count=len(self._open_positions),
                            )
                        )
                        closed_offline.append(closed)
                        continue

                self._open_positions[sym] = _PaperPosition(
                    trade=t,
                    risk_amount=risk_amount,
                    worst_price=worst_p,
                    best_price=best_p,
                )
        return closed_offline

    def catch_up_candles(self, symbol: str, timeframe: str, candles: Sequence[Candle]) -> TradeRecord | None:
        """Aplica catch-up High/Low sobre una posición Paper abierta al sincronizar histórico nuevo."""
        sym = symbol.upper()
        pos = self._open_positions.get(sym)
        if pos is None or pos.trade.timeframe != timeframe or not candles:
            return None
        t = pos.trade
        opened_ms = int(t.opened_at.timestamp() * 1000.0)
        res = replay_offline_candles(
            side=t.side,
            entry_price=t.entry_price,
            stop_loss=t.stop_loss,
            take_profit=t.take_profit,
            opened_at_ms=opened_ms,
            candles=candles,
            initial_worst=pos.worst_price,
            initial_best=pos.best_price,
        )
        pos.worst_price = res.worst_price
        pos.best_price = res.best_price
        if res.hit_level is not None and res.hit_price is not None:
            self._open_positions.pop(sym, None)
            closed_at = (
                datetime.fromtimestamp(res.hit_close_time_ms / 1000.0, tz=UTC)
                if res.hit_close_time_ms is not None
                else datetime.now(tz=UTC)
            )
            closed = self._journal.close_trade(
                t.trade_id,
                exit_price=res.hit_price,
                risk_amount=pos.risk_amount,
                closed_at=closed_at,
                worst_price=pos.worst_price,
                best_price=pos.best_price,
                extra_note=(
                    f"Cierre offline (catch-up): tocó {res.hit_level.value} "
                    f"en {res.hit_price:,.5f} mientras la app estuvo cerrada."
                ),
            )
            if closed.pnl is not None:
                self.balance += closed.pnl
            self._publish(
                PaperTradeClosed(
                    trade=closed,
                    balance=self.balance,
                    open_count=len(self._open_positions),
                )
            )
            return closed
        return None

    def update_account(
        self,
        *,
        initial_balance: float,
        risk_per_trade_pct: float,
        reset_balance: bool = False,
    ) -> None:
        """Actualiza capital virtual y % de riesgo por operación en Paper Trading."""
        bal = max(10.0, min(10_000_000.0, float(initial_balance)))
        risk = max(0.1, min(25.0, float(risk_per_trade_pct)))
        self._cfg = PaperAccountConfig(
            initial_balance=bal,
            risk_per_trade_pct=risk,
            auto_execute_signals=self._cfg.auto_execute_signals,
        )
        if reset_balance:
            self.balance = bal

    def open_manual(
        self,
        *,
        market: MarketType,
        symbol: str,
        timeframe: str,
        side: Side,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        indicators_snapshot: dict[str, float] | None = None,
    ) -> TradeRecord:
        sym = symbol.upper()
        risk_amount = self.balance * (self._cfg.risk_per_trade_pct / 100.0)
        trade = self._journal.open_trade(
            market=market,
            symbol=sym,
            timeframe=timeframe,
            side=side,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            origin="paper_manual",
            indicators_snapshot=indicators_snapshot,
        )
        self._open_positions[sym] = _PaperPosition(
            trade=trade,
            risk_amount=risk_amount,
            worst_price=entry_price,
            best_price=entry_price,
        )
        self._publish(
            PaperPositionUpdated(
                trade=trade,
                balance=self.balance,
                open_count=len(self._open_positions),
            )
        )
        return trade

    def open_autopilot_trade(
        self,
        *,
        symbol: str,
        timeframe: str,
        side: Side,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        risk_multiplier: float = 1.0,
        indicators_snapshot: dict[str, float] | None = None,
        strategy_group_id: str = "",
        regime: str = "",
        mtf_trend: str = "",
        mtf_aligned: bool | None = None,
    ) -> TradeRecord:
        """Abre una operación 100% simulada decidida por AutoPilotService (Solo Paper)."""
        sym = symbol.upper()
        mult = max(0.25, min(1.5, float(risk_multiplier)))
        risk_amount = self.balance * (self._cfg.risk_per_trade_pct / 100.0) * mult
        trade = self._journal.open_trade(
            market=self.market,
            symbol=sym,
            timeframe=timeframe,
            side=side,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            origin="paper_signal",
            indicators_snapshot=indicators_snapshot,
            strategy_group_id=strategy_group_id,
            regime=regime,
            mtf_trend=mtf_trend,
            mtf_aligned=mtf_aligned,
        )
        self._open_positions[sym] = _PaperPosition(
            trade=trade,
            risk_amount=risk_amount,
            worst_price=entry_price,
            best_price=entry_price,
        )
        self._publish(
            PaperPositionUpdated(
                trade=trade,
                balance=self.balance,
                open_count=len(self._open_positions),
            )
        )
        return trade

    def close_position(self, symbol: str, exit_price: float) -> TradeRecord | None:
        sym = symbol.upper()
        pos = self._open_positions.pop(sym, None)
        if pos is None:
            return None
        closed = self._journal.close_trade(
            pos.trade.trade_id,
            exit_price=exit_price,
            risk_amount=pos.risk_amount,
            worst_price=pos.worst_price if pos.worst_price > 0.0 else exit_price,
            best_price=pos.best_price if pos.best_price > 0.0 else exit_price,
        )
        if closed.pnl is not None:
            self.balance += closed.pnl
        self._publish(
            PaperTradeClosed(
                trade=closed,
                balance=self.balance,
                open_count=len(self._open_positions),
            )
        )
        return closed

    def _evaluate_price_for_symbol(
        self,
        sym: str,
        *,
        price: float,
        high: float,
        low: float,
    ) -> None:
        pos = self._open_positions.get(sym)
        if pos is None:
            return
        pos.update_excursions(high, low)
        t = pos.trade
        hit = check_sl_tp_hit(
            side=t.side,
            stop_loss=t.stop_loss,
            take_profit=t.take_profit,
            price=price,
            high=high,
            low=low,
        )
        if hit is HitLevel.SL:
            self.close_position(sym, t.stop_loss)
        elif hit is HitLevel.TP:
            self.close_position(sym, t.take_profit)

    def handle(self, event: object) -> None:
        """Escucha eventos del motor y ejecuta entradas/salidas simuladas SL/TP."""
        if isinstance(event, PositionPriceTick):
            # Evaluar cierres SL/TP de posiciones abiertas aunque el usuario haya cambiado de par
            self._evaluate_price_for_symbol(
                event.symbol.upper(),
                price=event.price,
                high=event.high,
                low=event.low,
            )
            return

        if isinstance(event, CandleUpdated):
            c = event.candle
            self._evaluate_price_for_symbol(
                c.symbol.upper(),
                price=c.close,
                high=c.high,
                low=c.low,
            )
            return

        if not self.enabled:
            return

        if isinstance(event, StrategyContextUpdated):
            self._last_ctx_by_symbol[event.symbol.upper()] = event
            return

        if isinstance(event, TradeLevelsUpdated):
            sym = event.trade.symbol.upper()
            pos = self._open_positions.get(sym)
            if pos is not None and pos.trade.trade_id == event.trade.trade_id:
                self._open_positions[sym] = _PaperPosition(
                    trade=event.trade,
                    risk_amount=pos.risk_amount,
                    worst_price=pos.worst_price,
                    best_price=pos.best_price,
                )
            return

        if (
            isinstance(event, SignalConfirmed)
            and self._cfg.auto_execute_signals
            and not self.delegated_to_autopilot
        ):
            sig = event.signal
            sym = sig.symbol.upper()
            if sig.side is None or sym in self._open_positions:
                return
            sl = sig.indicators.get("stop_suggest")
            tp = sig.indicators.get("target_suggest")
            if sl is None or tp is None:
                return
            risk_amount = self.balance * (self._cfg.risk_per_trade_pct / 100.0)
            ctx = self._last_ctx_by_symbol.get(sym)
            trade = self._journal.open_trade(
                market=self.market,
                symbol=sym,
                timeframe=sig.timeframe,
                side=sig.side,
                entry_price=sig.price,
                stop_loss=sl,
                take_profit=tp,
                origin="paper_signal",
                indicators_snapshot=sig.indicators,
                strategy_group_id=ctx.group_id if ctx is not None else "",
                regime=ctx.regime if ctx is not None else "",
                mtf_trend=ctx.mtf_direction if ctx is not None else "",
                mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
            )
            self._open_positions[sym] = _PaperPosition(
                trade=trade,
                risk_amount=risk_amount,
                worst_price=sig.price,
                best_price=sig.price,
            )
            self._publish(
                PaperPositionUpdated(
                    trade=trade,
                    balance=self.balance,
                    open_count=len(self._open_positions),
                )
            )
