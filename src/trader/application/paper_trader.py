"""Modo Paper Trading (simulación en vivo conectada al JournalService)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from trader.application.journal_service import JournalService
from trader.domain.events import (
    CandleUpdated,
    PaperPositionUpdated,
    PaperTradeClosed,
    SignalConfirmed,
    TradeLevelsUpdated,
)
from trader.domain.journal.levels import HitLevel, check_sl_tp_hit
from trader.domain.models import MarketType, Side, TradeRecord


@dataclass(frozen=True, slots=True)
class PaperAccountConfig:
    initial_balance: float = 10_000.0
    risk_per_trade_pct: float = 1.0
    auto_execute_signals: bool = True


@dataclass(slots=True)
class _PaperPosition:
    trade: TradeRecord
    risk_amount: float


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
        self.balance: float = self._cfg.initial_balance
        self._open_positions: dict[str, _PaperPosition] = {}

    @property
    def open_positions(self) -> dict[str, TradeRecord]:
        return {sym: pos.trade for sym, pos in self._open_positions.items()}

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
        self._open_positions[sym] = _PaperPosition(trade=trade, risk_amount=risk_amount)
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

    def handle(self, event: object) -> None:
        """Escucha eventos del motor y ejecuta entradas/salidas simuladas SL/TP."""
        if not self.enabled:
            return

        if isinstance(event, TradeLevelsUpdated):
            sym = event.trade.symbol.upper()
            pos = self._open_positions.get(sym)
            if pos is not None and pos.trade.trade_id == event.trade.trade_id:
                self._open_positions[sym] = _PaperPosition(
                    trade=event.trade,
                    risk_amount=pos.risk_amount,
                )
            return

        if isinstance(event, CandleUpdated):
            c = event.candle
            sym = c.symbol.upper()
            pos = self._open_positions.get(sym)
            if pos is None:
                return
            t = pos.trade
            hit = check_sl_tp_hit(
                side=t.side,
                stop_loss=t.stop_loss,
                take_profit=t.take_profit,
                price=c.close,
                high=c.high,
                low=c.low,
            )
            if hit is HitLevel.SL:
                self.close_position(sym, t.stop_loss)
            elif hit is HitLevel.TP:
                self.close_position(sym, t.take_profit)
            return

        if isinstance(event, SignalConfirmed) and self._cfg.auto_execute_signals:
            sig = event.signal
            sym = sig.symbol.upper()
            if sig.side is None or sym in self._open_positions:
                return
            sl = sig.indicators.get("stop_suggest")
            tp = sig.indicators.get("target_suggest")
            if sl is None or tp is None:
                return
            risk_amount = self.balance * (self._cfg.risk_per_trade_pct / 100.0)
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
            )
            self._open_positions[sym] = _PaperPosition(trade=trade, risk_amount=risk_amount)
            self._publish(
                PaperPositionUpdated(
                    trade=trade,
                    balance=self.balance,
                    open_count=len(self._open_positions),
                )
            )
