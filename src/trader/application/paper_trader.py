"""Modo Paper Trading (simulación en vivo conectada al JournalService)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from trader.application.journal_service import JournalService
from trader.domain.events import (
    AutoPilotSignalSkipped,
    CandleUpdated,
    PaperPositionUpdated,
    PaperTradeClosed,
    PositionPriceTick,
    SignalConfirmed,
    StrategyContextUpdated,
    TradeLevelsUpdated,
)
from trader.domain.journal.context import normalize_origin
from trader.domain.journal.levels import (
    HitLevel,
    check_sl_tp_hit,
    compute_paper_sl_management,
    replay_offline_candles,
)
from trader.domain.journal.metrics import compute_friction_r
from trader.domain.models import Candle, MarketType, Side, TradeRecord
from trader.domain.trading.broker_rules import (
    BROKER_PROFILES,
    BrokerAccountRules,
    InstrumentSpec,
    OrderValidationResult,
    default_instrument_spec,
    round_sl_to_tick,
    validate_and_size_order,
)
from trader.ports.broker import InstrumentSpecProvider


@dataclass(frozen=True, slots=True)
class PaperAccountConfig:
    initial_balance: float = 10_000.0
    current_balance: float | None = None
    risk_per_trade_pct: float = 1.0
    auto_execute_signals: bool = True
    fee_bps_per_side: float = 0.0
    spread_bps: float = 0.0
    broker_profile: str = "crypto_futures"
    max_leverage: float = 5.0
    allow_short: bool = True
    min_notional_usd: float = 5.0
    min_sl_pct: float = 0.15
    auto_breakeven_enabled: bool = False
    auto_breakeven_trigger_r: float = 1.2
    auto_trailing_enabled: bool = False
    auto_trailing_trigger_r: float = 1.5
    auto_trailing_atr_mult: float = 1.0


@dataclass(slots=True)
class _PaperPosition:
    trade: TradeRecord
    risk_amount: float
    original_sl: float = 0.0
    worst_price: float = 0.0
    best_price: float = 0.0
    breakeven_applied: bool = False
    quantity: float = 0.0
    notional_usd: float = 0.0
    margin_used: float = 0.0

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
        spec_provider: InstrumentSpecProvider | None = None,
    ) -> None:
        self._journal = journal
        self._cfg = config or PaperAccountConfig()
        self._publish = publish or (lambda _evt: None)
        self._spec_provider = spec_provider
        self.market = market
        self.enabled: bool = True
        self.delegated_to_autopilot: bool = False
        self.balance: float = (
            max(0.0, float(self._cfg.current_balance))
            if self._cfg.current_balance is not None
            else self._cfg.initial_balance
        )
        self._open_positions: dict[str, _PaperPosition] = {}
        self._last_ctx_by_symbol: dict[str, StrategyContextUpdated] = {}
        self.last_rejection_reason: str = ""

    @property
    def open_positions(self) -> dict[str, TradeRecord]:
        return {sym: pos.trade for sym, pos in self._open_positions.items()}

    @property
    def used_margin(self) -> float:
        """Margen total actualmente reservado por todas las posiciones abiertas."""
        return round(sum(max(0.0, pos.margin_used) for pos in self._open_positions.values()), 6)

    @property
    def free_margin(self) -> float:
        """Margen libre disponible para nuevas órdenes."""
        return max(0.0, round(self.balance - self.used_margin, 6))

    @property
    def base_risk_pct(self) -> float:
        return float(self._cfg.risk_per_trade_pct)

    @property
    def open_live_risk_pct(self) -> float:
        """Riesgo vivo residual (%) en posiciones abiertas: cuenta 0.0% si el SL ya cubre entrada + fricción (Auto-BE)."""
        if self.balance <= 0.0 or not self._open_positions:
            return 0.0
        total_risk_usd = 0.0
        for pos in self._open_positions.values():
            t = pos.trade
            fee_bps, spread_bps = self._effective_friction_bps(t.market)
            f_pct = (2.0 * fee_bps + spread_bps) / 10_000.0
            be_price = (
                t.entry_price * (1.0 + f_pct)
                if t.side is Side.BUY
                else t.entry_price * (1.0 - f_pct)
            )
            tol = max(abs(t.entry_price) * 1e-6, 1e-9)
            if t.side is Side.BUY:
                if t.stop_loss >= be_price - tol:
                    continue  # Protegido en Auto-BE neto o trailing en ganancia -> 0.0% riesgo vivo
                rem_dist = max(0.0, t.entry_price - t.stop_loss)
            else:
                if t.stop_loss <= be_price + tol:
                    continue
                rem_dist = max(0.0, t.stop_loss - t.entry_price)
            if pos.quantity > 0.0:
                total_risk_usd += pos.quantity * rem_dist
            else:
                orig_dist = abs(t.entry_price - pos.original_sl)
                ratio = (rem_dist / orig_dist) if orig_dist > 1e-12 else 1.0
                total_risk_usd += pos.risk_amount * min(1.5, ratio)
        return round((total_risk_usd / self.balance) * 100.0, 4)

    def _effective_broker_rules(self, market: MarketType) -> BrokerAccountRules:
        fee_bps, spread_bps = self._effective_friction_bps(market)
        if market is MarketType.FOREX and self._cfg.broker_profile != "forex_cfd":
            fx_prof = BROKER_PROFILES["forex_cfd"]
            return BrokerAccountRules(
                max_leverage=fx_prof.max_leverage,
                allow_short=fx_prof.allow_short,
                min_notional_usd=fx_prof.min_notional_usd,
                min_sl_pct=fx_prof.min_sl_pct,
                profile="forex_cfd",
                fee_bps_per_side=0.0,
                spread_bps=spread_bps or fx_prof.spread_bps,
            )
        return BrokerAccountRules(
            max_leverage=self._cfg.max_leverage,
            allow_short=self._cfg.allow_short,
            min_notional_usd=self._cfg.min_notional_usd,
            min_sl_pct=self._cfg.min_sl_pct,
            profile=self._cfg.broker_profile,
            fee_bps_per_side=fee_bps,
            spread_bps=spread_bps,
        )

    def _resolve_spec(
        self,
        symbol: str,
        market: MarketType,
        *,
        reference_price: float = 0.0,
        min_notional_override: float | None = None,
    ) -> InstrumentSpec:
        if self._spec_provider is not None:
            return self._spec_provider.get_spec(
                symbol,
                market,
                profile=self._cfg.broker_profile,
                reference_price=reference_price,
                min_notional_override=min_notional_override,
            )
        return default_instrument_spec(
            symbol,
            market,
            reference_price=reference_price,
            min_notional_override=min_notional_override,
        )

    def validate_order(
        self,
        *,
        market: MarketType,
        symbol: str,
        side: Side,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        risk_multiplier: float = 1.0,
        spec: InstrumentSpec | None = None,
    ) -> OrderValidationResult:
        """Valida y normaliza una orden Paper bajo reglas reales de broker (O(1), < 1 µs)."""
        rules = self._effective_broker_rules(market)
        inst = spec or self._resolve_spec(
            symbol,
            market,
            reference_price=entry_price,
            min_notional_override=rules.min_notional_usd,
        )
        return validate_and_size_order(
            equity=self.balance,
            free_margin=self.free_margin,
            risk_pct=self._cfg.risk_per_trade_pct,
            side=side,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            rules=rules,
            spec=inst,
            risk_multiplier=risk_multiplier,
        )

    def _effective_friction_bps(self, market: MarketType) -> tuple[float, float]:
        """En Cripto aplica fee_bps_per_side + spread_bps; en Forex solo spread_bps (0 fee Spot)."""
        fee = self._cfg.fee_bps_per_side if market is MarketType.CRYPTO else 0.0
        return max(0.0, float(fee)), max(0.0, float(self._cfg.spread_bps))

    def _friction_note(self, trade: TradeRecord, risk_amount: float) -> str:
        fee_bps, spread_bps = self._effective_friction_bps(trade.market)
        if fee_bps <= 0.0 and spread_bps <= 0.0:
            return ""
        orig_sl = float(trade.indicators_snapshot.get("original_sl", trade.stop_loss))
        _fp, fr_r = compute_friction_r(
            trade.entry_price,
            orig_sl,
            fee_bps_per_side=fee_bps,
            spread_bps=spread_bps,
        )
        est_cost = fr_r * risk_amount
        return f"Fricción neta descontada: -{fr_r:.2f}R (-${est_cost:.2f}; {fee_bps:g}×2+{spread_bps:g} bps)."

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
                        fee_bps, spread_bps = self._effective_friction_bps(t.market)
                        f_note = self._friction_note(t, risk_amount)
                        off_note = (
                            f"Cierre offline (catch-up): tocó {res.hit_level.value} "
                            f"en {res.hit_price:,.5f} mientras la app estuvo cerrada."
                        )
                        closed = self._journal.close_trade(
                            t.trade_id,
                            exit_price=res.hit_price,
                            risk_amount=risk_amount,
                            closed_at=closed_at,
                            worst_price=worst_p,
                            best_price=best_p,
                            fee_bps_per_side=fee_bps,
                            spread_bps=spread_bps,
                            extra_note=f"{off_note} {f_note}".strip(),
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

                orig_sl = float(t.indicators_snapshot.get("original_sl", t.stop_loss))
                saved_qty = float(t.indicators_snapshot.get("broker_qty", 0.0))
                saved_notional = float(t.indicators_snapshot.get("broker_notional_usd", 0.0))
                saved_margin = float(t.indicators_snapshot.get("broker_margin_usd", 0.0))
                if saved_margin <= 0.0 and t.entry_price > 0.0 and abs(t.entry_price - orig_sl) > 1e-12:
                    sl_pct = abs(t.entry_price - orig_sl) / t.entry_price
                    max_lev = max(1.0, self._effective_broker_rules(t.market).max_leverage)
                    est_notional = min(risk_amount / sl_pct, max(0.0, self.free_margin) * max_lev)
                    saved_notional = est_notional
                    saved_margin = est_notional / max_lev
                self._open_positions[sym] = _PaperPosition(
                    trade=t,
                    risk_amount=risk_amount,
                    original_sl=orig_sl,
                    worst_price=worst_p,
                    best_price=best_p,
                    breakeven_applied=bool(
                        (t.side is Side.BUY and t.stop_loss >= t.entry_price)
                        or (t.side is Side.SELL and t.stop_loss <= t.entry_price)
                    ),
                    quantity=saved_qty,
                    notional_usd=saved_notional,
                    margin_used=saved_margin,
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
            fee_bps, spread_bps = self._effective_friction_bps(t.market)
            f_note = self._friction_note(t, pos.risk_amount)
            off_note = (
                f"Cierre offline (catch-up): tocó {res.hit_level.value} "
                f"en {res.hit_price:,.5f} mientras la app estuvo cerrada."
            )
            closed = self._journal.close_trade(
                t.trade_id,
                exit_price=res.hit_price,
                risk_amount=pos.risk_amount,
                closed_at=closed_at,
                worst_price=pos.worst_price,
                best_price=pos.best_price,
                fee_bps_per_side=fee_bps,
                spread_bps=spread_bps,
                extra_note=f"{off_note} {f_note}".strip(),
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
        fee_bps_per_side: float | None = None,
        spread_bps: float | None = None,
        broker_profile: str | None = None,
        max_leverage: float | None = None,
        allow_short: bool | None = None,
        min_notional_usd: float | None = None,
        min_sl_pct: float | None = None,
        auto_breakeven_enabled: bool | None = None,
        auto_breakeven_trigger_r: float | None = None,
        auto_trailing_enabled: bool | None = None,
        auto_trailing_trigger_r: float | None = None,
        auto_trailing_atr_mult: float | None = None,
    ) -> None:
        """Actualiza capital virtual, reglas de broker, fricción y gestión autónoma en Paper."""
        bal = max(10.0, min(10_000_000.0, float(initial_balance)))
        risk = max(0.1, min(25.0, float(risk_per_trade_pct)))
        self._cfg = PaperAccountConfig(
            initial_balance=bal,
            risk_per_trade_pct=risk,
            auto_execute_signals=self._cfg.auto_execute_signals,
            fee_bps_per_side=(
                self._cfg.fee_bps_per_side
                if fee_bps_per_side is None
                else max(0.0, min(50.0, float(fee_bps_per_side)))
            ),
            spread_bps=(
                self._cfg.spread_bps
                if spread_bps is None
                else max(0.0, min(30.0, float(spread_bps)))
            ),
            broker_profile=(
                self._cfg.broker_profile
                if broker_profile is None
                else str(broker_profile)
            ),
            max_leverage=(
                self._cfg.max_leverage
                if max_leverage is None
                else max(1.0, min(100.0, float(max_leverage)))
            ),
            allow_short=(
                self._cfg.allow_short
                if allow_short is None
                else bool(allow_short)
            ),
            min_notional_usd=(
                self._cfg.min_notional_usd
                if min_notional_usd is None
                else max(1.0, min(1_000.0, float(min_notional_usd)))
            ),
            min_sl_pct=(
                self._cfg.min_sl_pct
                if min_sl_pct is None
                else max(0.02, min(5.0, float(min_sl_pct)))
            ),
            auto_breakeven_enabled=(
                self._cfg.auto_breakeven_enabled
                if auto_breakeven_enabled is None
                else bool(auto_breakeven_enabled)
            ),
            auto_breakeven_trigger_r=(
                self._cfg.auto_breakeven_trigger_r
                if auto_breakeven_trigger_r is None
                else max(0.75, min(2.0, float(auto_breakeven_trigger_r)))
            ),
            auto_trailing_enabled=(
                self._cfg.auto_trailing_enabled
                if auto_trailing_enabled is None
                else bool(auto_trailing_enabled)
            ),
            auto_trailing_trigger_r=(
                self._cfg.auto_trailing_trigger_r
                if auto_trailing_trigger_r is None
                else max(1.0, min(3.0, float(auto_trailing_trigger_r)))
            ),
            auto_trailing_atr_mult=(
                self._cfg.auto_trailing_atr_mult
                if auto_trailing_atr_mult is None
                else max(0.5, min(2.5, float(auto_trailing_atr_mult)))
            ),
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
        spec: InstrumentSpec | None = None,
    ) -> TradeRecord | None:
        sym = symbol.upper()
        val = self.validate_order(
            market=market,
            symbol=sym,
            side=side,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            spec=spec,
        )
        if not val.accepted:
            self.last_rejection_reason = val.reason
            self._publish(
                AutoPilotSignalSkipped(
                    symbol=sym,
                    timeframe=timeframe,
                    reason=val.reason,
                    open_count=len(self._open_positions),
                    max_open=max(1, len(self._open_positions)),
                    category="broker",
                )
            )
            return None
        self.last_rejection_reason = ""
        ind = dict(indicators_snapshot or {})
        ind["original_sl"] = val.stop_loss
        ind["broker_qty"] = val.quantity
        ind["broker_notional_usd"] = val.notional_usd
        ind["broker_margin_usd"] = val.margin_required_usd
        trade = self._journal.open_trade(
            market=market,
            symbol=sym,
            timeframe=timeframe,
            side=side,
            entry_price=val.entry_price,
            stop_loss=val.stop_loss,
            take_profit=val.take_profit,
            origin="paper_manual",
            indicators_snapshot=ind,
        )
        self._open_positions[sym] = _PaperPosition(
            trade=trade,
            risk_amount=val.effective_risk_usd,
            original_sl=val.stop_loss,
            worst_price=val.entry_price,
            best_price=val.entry_price,
            quantity=val.quantity,
            notional_usd=val.notional_usd,
            margin_used=val.margin_required_usd,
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
        spec: InstrumentSpec | None = None,
        sizing_reason: str = "",
    ) -> TradeRecord | None:
        """Abre una operación 100% simulada decidida por AutoPilotService (validada por reglas de broker)."""
        sym = symbol.upper()
        val = self.validate_order(
            market=self.market,
            symbol=sym,
            side=side,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=risk_multiplier,
            spec=spec,
        )
        if not val.accepted:
            self.last_rejection_reason = val.reason
            return None
        self.last_rejection_reason = ""
        ind = dict(indicators_snapshot or {})
        ind["original_sl"] = val.stop_loss
        ind["broker_qty"] = val.quantity
        ind["broker_notional_usd"] = val.notional_usd
        ind["broker_margin_usd"] = val.margin_required_usd
        ind["risk_multiplier"] = round(float(risk_multiplier), 4)
        ind["effective_risk_pct"] = (
            round((val.effective_risk_usd / self.balance) * 100.0, 4)
            if self.balance > 0.0
            else 0.0
        )
        trade = self._journal.open_trade(
            market=self.market,
            symbol=sym,
            timeframe=timeframe,
            side=side,
            entry_price=val.entry_price,
            stop_loss=val.stop_loss,
            take_profit=val.take_profit,
            origin="paper_signal",
            notes=sizing_reason,
            indicators_snapshot=ind,
            strategy_group_id=strategy_group_id,
            regime=regime,
            mtf_trend=mtf_trend,
            mtf_aligned=mtf_aligned,
        )
        self._open_positions[sym] = _PaperPosition(
            trade=trade,
            risk_amount=val.effective_risk_usd,
            original_sl=val.stop_loss,
            worst_price=val.entry_price,
            best_price=val.entry_price,
            quantity=val.quantity,
            notional_usd=val.notional_usd,
            margin_used=val.margin_required_usd,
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
        fee_bps, spread_bps = self._effective_friction_bps(pos.trade.market)
        f_note = self._friction_note(pos.trade, pos.risk_amount)
        closed = self._journal.close_trade(
            pos.trade.trade_id,
            exit_price=exit_price,
            risk_amount=pos.risk_amount,
            worst_price=pos.worst_price if pos.worst_price > 0.0 else exit_price,
            best_price=pos.best_price if pos.best_price > 0.0 else exit_price,
            fee_bps_per_side=fee_bps,
            spread_bps=spread_bps,
            extra_note=f_note,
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
            return
        if hit is HitLevel.TP:
            self.close_position(sym, t.take_profit)
            return

        # Gestión autónoma (< 1 µs solo con posición abierta): Auto-BE neto y Auto-Trailing opcional
        if not (self._cfg.auto_breakeven_enabled or self._cfg.auto_trailing_enabled):
            return
        fee_bps, spread_bps = self._effective_friction_bps(t.market)
        total_f_pct, _ = compute_friction_r(
            t.entry_price,
            pos.original_sl or t.stop_loss,
            fee_bps_per_side=fee_bps,
            spread_bps=spread_bps,
        )
        atr_val = float(t.indicators_snapshot.get("atr", 0.0))
        action = compute_paper_sl_management(
            side=t.side,
            entry_price=t.entry_price,
            original_sl=pos.original_sl or t.stop_loss,
            current_sl=t.stop_loss,
            take_profit=t.take_profit,
            price=price,
            high=high,
            low=low,
            atr=atr_val,
            total_friction_pct=total_f_pct,
            breakeven_enabled=self._cfg.auto_breakeven_enabled,
            breakeven_trigger_r=self._cfg.auto_breakeven_trigger_r,
            trailing_enabled=self._cfg.auto_trailing_enabled,
            trailing_trigger_r=self._cfg.auto_trailing_trigger_r,
            trailing_atr_mult=self._cfg.auto_trailing_atr_mult,
            breakeven_applied=pos.breakeven_applied,
        )
        if action.new_sl is not None:
            inst = self._resolve_spec(t.symbol, t.market, reference_price=t.entry_price)
            snapped_sl = round_sl_to_tick(
                action.new_sl,
                inst.tick_size,
                t.side,
                conservative_favor=(action.kind == "BREAKEVEN"),
            )
            # Asegurar mejora estricta tras redondeo al tick_size (jamás mover en contra)
            improved = (
                (t.side is Side.BUY and snapped_sl > t.stop_loss + 1e-12)
                or (t.side is Side.SELL and snapped_sl < t.stop_loss - 1e-12)
            )
            if not improved:
                return
            try:
                updated, _note = self._journal.update_trade_levels(
                    t.trade_id,
                    stop_loss=snapped_sl,
                    take_profit=t.take_profit,
                    lock_sl_widening=True,
                    extra_note=action.reason,
                )
            except ValueError:
                return
            pos.trade = updated
            if action.kind == "BREAKEVEN":
                pos.breakeven_applied = True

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
                    original_sl=pos.original_sl or event.trade.stop_loss,
                    worst_price=pos.worst_price,
                    best_price=pos.best_price,
                    breakeven_applied=pos.breakeven_applied,
                    quantity=pos.quantity,
                    notional_usd=pos.notional_usd,
                    margin_used=pos.margin_used,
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
            val = self.validate_order(
                market=self.market,
                symbol=sym,
                side=sig.side,
                entry_price=sig.price,
                stop_loss=sl,
                take_profit=tp,
            )
            if not val.accepted:
                self.last_rejection_reason = val.reason
                self._publish(
                    AutoPilotSignalSkipped(
                        symbol=sym,
                        timeframe=sig.timeframe,
                        reason=val.reason,
                        open_count=len(self._open_positions),
                        max_open=max(1, len(self._open_positions)),
                        category="broker",
                    )
                )
                return
            self.last_rejection_reason = ""
            ctx = self._last_ctx_by_symbol.get(sym)
            ind = dict(sig.indicators)
            ind["original_sl"] = val.stop_loss
            ind["broker_qty"] = val.quantity
            ind["broker_notional_usd"] = val.notional_usd
            ind["broker_margin_usd"] = val.margin_required_usd
            trade = self._journal.open_trade(
                market=self.market,
                symbol=sym,
                timeframe=sig.timeframe,
                side=sig.side,
                entry_price=val.entry_price,
                stop_loss=val.stop_loss,
                take_profit=val.take_profit,
                origin="paper_signal",
                indicators_snapshot=ind,
                strategy_group_id=ctx.group_id if ctx is not None else "",
                regime=ctx.regime if ctx is not None else "",
                mtf_trend=ctx.mtf_direction if ctx is not None else "",
                mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
            )
            self._open_positions[sym] = _PaperPosition(
                trade=trade,
                risk_amount=val.effective_risk_usd,
                original_sl=val.stop_loss,
                worst_price=val.entry_price,
                best_price=val.entry_price,
                quantity=val.quantity,
                notional_usd=val.notional_usd,
                margin_used=val.margin_required_usd,
            )
            self._publish(
                PaperPositionUpdated(
                    trade=trade,
                    balance=self.balance,
                    open_count=len(self._open_positions),
                )
            )
