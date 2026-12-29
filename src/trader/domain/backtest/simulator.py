"""Simulador determinista de backtesting sin look-ahead usando SignalEngine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from trader.domain.backtest.models import (
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    ExitReason,
    SimulatedTrade,
)
from trader.domain.engine.rules import EngineParams
from trader.domain.engine.signal_engine import SignalEngine
from trader.domain.events import SignalConfirmed, StrategyContextUpdated
from trader.domain.journal.context import compute_excursions, session_from_ms
from trader.domain.models import Candle, Side, SignalSnapshot


@dataclass(slots=True)
class _OpenPosition:
    trade_id: int
    side: Side
    entry_time_ms: int
    entry_price: float
    stop_loss: float
    take_profit: float
    quantity: float
    risk_amount: float
    atr: float = 0.0
    worst_price: float = 0.0
    best_price: float = 0.0
    regime: str = ""
    session: str = ""
    hour_utc: int = 0
    bars_held: int = 0

    def update_excursions(self, high: float, low: float) -> None:
        if self.side is Side.BUY:
            if low < self.worst_price:
                self.worst_price = low
            if high > self.best_price:
                self.best_price = high
        else:
            if high > self.worst_price:
                self.worst_price = high
            if low < self.best_price:
                self.best_price = low


def compute_metrics(
    trades: Sequence[SimulatedTrade],
    equity_curve: Sequence[float],
    initial_capital: float,
) -> BacktestMetrics:
    """Calcula métricas clave de desempeño y drawdown desde trades y curva de capital."""
    total = len(trades)
    wins = sum(1 for t in trades if t.net_pnl > 0.0)
    losses = sum(1 for t in trades if t.net_pnl < 0.0)
    breakeven = total - wins - losses

    gross_profit = sum(t.net_pnl for t in trades if t.net_pnl > 0.0)
    gross_loss = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0.0))
    net_pnl = sum(t.net_pnl for t in trades)
    total_fees = sum(t.fees for t in trades)

    win_rate_pct = (wins / total) * 100.0 if total > 0 else 0.0
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    expectancy_r = sum(t.r_multiple for t in trades) / total if total > 0 else 0.0
    win_rs = [t.r_multiple for t in trades if t.net_pnl > 0.0]
    loss_rs = [t.r_multiple for t in trades if t.net_pnl < 0.0]
    avg_win_r = sum(win_rs) / len(win_rs) if win_rs else 0.0
    avg_loss_r = sum(loss_rs) / len(loss_rs) if loss_rs else 0.0

    peak = initial_capital
    max_dd_abs = 0.0
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd_abs = peak - eq
        if dd_abs > max_dd_abs:
            max_dd_abs = dd_abs
        if peak > 0.0:
            dd_pct = (dd_abs / peak) * 100.0
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

    final_capital = equity_curve[-1] if equity_curve else initial_capital
    net_return_pct = ((final_capital - initial_capital) / initial_capital) * 100.0

    exit_counts: dict[str, int] = {}
    for t in trades:
        key = t.exit_reason.value
        exit_counts[key] = exit_counts.get(key, 0) + 1

    return BacktestMetrics(
        total_trades=total,
        wins=wins,
        losses=losses,
        breakeven=breakeven,
        win_rate_pct=win_rate_pct,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        net_pnl=net_pnl,
        net_return_pct=net_return_pct,
        profit_factor=profit_factor,
        expectancy_r=expectancy_r,
        avg_win_r=avg_win_r,
        avg_loss_r=avg_loss_r,
        max_drawdown_pct=max_dd_pct,
        max_drawdown_abs=max_dd_abs,
        total_fees=total_fees,
        final_capital=final_capital,
        exit_counts=exit_counts,
    )


def _close_position(
    pos: _OpenPosition,
    symbol: str,
    timeframe: str,
    exit_time_ms: int,
    exit_price: float,
    exit_reason: ExitReason,
    commission_rate: float,
) -> SimulatedTrade:
    if pos.side is Side.BUY:
        gross_pnl = (exit_price - pos.entry_price) * pos.quantity
    else:
        gross_pnl = (pos.entry_price - exit_price) * pos.quantity
    fees = (pos.entry_price + exit_price) * pos.quantity * commission_rate
    net_pnl = gross_pnl - fees
    r_multiple = net_pnl / pos.risk_amount if pos.risk_amount > 0.0 else 0.0
    exc = compute_excursions(
        side=pos.side,
        entry_price=pos.entry_price,
        stop_loss=pos.stop_loss,
        worst_price=pos.worst_price if pos.worst_price > 0.0 else exit_price,
        best_price=pos.best_price if pos.best_price > 0.0 else exit_price,
        atr=pos.atr,
    )
    return SimulatedTrade(
        trade_id=pos.trade_id,
        symbol=symbol,
        timeframe=timeframe,
        side=pos.side,
        entry_time_ms=pos.entry_time_ms,
        exit_time_ms=exit_time_ms,
        entry_price=pos.entry_price,
        exit_price=exit_price,
        stop_loss=pos.stop_loss,
        take_profit=pos.take_profit,
        quantity=pos.quantity,
        risk_amount=pos.risk_amount,
        gross_pnl=gross_pnl,
        fees=fees,
        net_pnl=net_pnl,
        r_multiple=r_multiple,
        bars_held=pos.bars_held,
        exit_reason=exit_reason,
        mae_atr=exc.mae_atr,
        mfe_atr=exc.mfe_atr,
        mae_r=exc.mae_r,
        mfe_r=exc.mfe_r,
        regime=pos.regime,
        session=pos.session,
        hour_utc=pos.hour_utc,
    )


def _extract_confirmed_signal(events: Sequence[object]) -> SignalSnapshot | None:
    for event in events:
        if isinstance(event, SignalConfirmed):
            return event.signal
    return None


def run_backtest(
    candles: Sequence[Candle],
    engine_params: EngineParams | None = None,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Ejecuta una simulación reproducible sobre velas cerradas usando SignalEngine."""
    params = engine_params or EngineParams()
    cfg = config or BacktestConfig()

    closed = [c for c in candles if c.is_closed]
    if not closed:
        empty_metrics = compute_metrics([], [cfg.initial_capital], cfg.initial_capital)
        return BacktestResult(
            symbol="",
            timeframe="",
            candles_evaluated=0,
            warmup_used=0,
            start_ms=0,
            end_ms=0,
            config=cfg,
            engine_params=params,
            metrics=empty_metrics,
            trades=(),
            equity_curve=(cfg.initial_capital,),
        )

    symbol = closed[0].symbol.upper()
    timeframe = closed[0].timeframe

    if len(closed) <= cfg.warmup_candles:
        empty_metrics = compute_metrics([], [cfg.initial_capital], cfg.initial_capital)
        return BacktestResult(
            symbol=symbol,
            timeframe=timeframe,
            candles_evaluated=0,
            warmup_used=len(closed),
            start_ms=closed[0].open_time_ms,
            end_ms=closed[-1].close_time_ms,
            config=cfg,
            engine_params=params,
            metrics=empty_metrics,
            trades=(),
            equity_curve=(cfg.initial_capital,),
        )

    engine = SignalEngine(
        symbol=symbol,
        timeframe=timeframe,
        params=params,
        history_capacity=max(500, cfg.warmup_candles),
    )
    warmup_used = engine.warmup(closed[: cfg.warmup_candles])
    eval_candles = closed[cfg.warmup_candles :]

    half_spread = cfg.spread_bps / 20_000.0
    commission_rate = cfg.commission_bps / 10_000.0

    equity = cfg.initial_capital
    equity_curve: list[float] = [equity]
    trades: list[SimulatedTrade] = []
    position: _OpenPosition | None = None
    pending_signal: SignalSnapshot | None = None
    next_trade_id = 1

    for candle in eval_candles:
        # 1. Entrada pendiente de la señal confirmada en el cierre anterior (apertura actual -> sin look-ahead)
        if position is None and pending_signal is not None and pending_signal.side is not None:
            atr = float(pending_signal.indicators.get("atr", 0.0))
            side = pending_signal.side
            if side is Side.BUY:
                entry_fill = candle.open * (1.0 + half_spread)
                stop_loss = entry_fill - atr * params.atr_stop_multiplier
                take_profit = entry_fill + atr * params.atr_target_multiplier
            else:
                entry_fill = candle.open * (1.0 - half_spread)
                stop_loss = entry_fill + atr * params.atr_stop_multiplier
                take_profit = entry_fill - atr * params.atr_target_multiplier

            sl_dist = abs(entry_fill - stop_loss)
            risk_amount = equity * (cfg.risk_per_trade_pct / 100.0)
            if sl_dist > 0.0 and risk_amount > 0.0 and equity > 0.0:
                sess, h_utc = session_from_ms(candle.open_time_ms)
                position = _OpenPosition(
                    trade_id=next_trade_id,
                    side=side,
                    entry_time_ms=candle.open_time_ms,
                    entry_price=entry_fill,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    quantity=risk_amount / sl_dist,
                    risk_amount=risk_amount,
                    atr=atr,
                    worst_price=entry_fill,
                    best_price=entry_fill,
                    session=sess,
                    hour_utc=h_utc,
                )
                next_trade_id += 1
            pending_signal = None

        # 2. Comprobar SL / TP dentro de la vela actual (desempate conservador: SL gana si ambos tocan)
        if position is not None:
            position.bars_held += 1
            position.update_excursions(candle.high, candle.low)
            if position.side is Side.BUY:
                hit_sl = candle.low <= position.stop_loss
                hit_tp = candle.high >= position.take_profit
                sl_fill = position.stop_loss * (1.0 - half_spread)
                tp_fill = position.take_profit
            else:
                hit_sl = candle.high >= position.stop_loss
                hit_tp = candle.low <= position.take_profit
                sl_fill = position.stop_loss * (1.0 + half_spread)
                tp_fill = position.take_profit

            if hit_sl:
                trade = _close_position(
                    position,
                    symbol,
                    timeframe,
                    candle.close_time_ms,
                    sl_fill,
                    ExitReason.STOP_LOSS,
                    commission_rate,
                )
                trades.append(trade)
                equity += trade.net_pnl
                position = None
            elif hit_tp:
                trade = _close_position(
                    position,
                    symbol,
                    timeframe,
                    candle.close_time_ms,
                    tp_fill,
                    ExitReason.TAKE_PROFIT,
                    commission_rate,
                )
                trades.append(trade)
                equity += trade.net_pnl
                position = None

        # 3. Evaluar la vela cerrada en el mismo SignalEngine de producción
        confirmed = _extract_confirmed_signal(engine.on_candle(candle))

        # 4. Salidas al cierre (señal contraria o límite de tiempo)
        if position is not None:
            exit_reason: ExitReason | None = None
            if (
                cfg.close_on_opposite_signal
                and confirmed is not None
                and confirmed.side is not None
                and confirmed.side is not position.side
            ):
                exit_reason = ExitReason.OPPOSITE_SIGNAL
                pending_signal = confirmed
            elif cfg.max_hold_candles > 0 and position.bars_held >= cfg.max_hold_candles:
                exit_reason = ExitReason.TIME_STOP

            if exit_reason is not None:
                close_fill = (
                    candle.close * (1.0 - half_spread)
                    if position.side is Side.BUY
                    else candle.close * (1.0 + half_spread)
                )
                trade = _close_position(
                    position,
                    symbol,
                    timeframe,
                    candle.close_time_ms,
                    close_fill,
                    exit_reason,
                    commission_rate,
                )
                trades.append(trade)
                equity += trade.net_pnl
                position = None
        elif confirmed is not None and confirmed.side is not None:
            pending_signal = confirmed

        equity_curve.append(equity)

    # 5. Cierre de posición abierta al final del histórico
    if position is not None:
        last_candle = eval_candles[-1]
        close_fill = (
            last_candle.close * (1.0 - half_spread)
            if position.side is Side.BUY
            else last_candle.close * (1.0 + half_spread)
        )
        trade = _close_position(
            position,
            symbol,
            timeframe,
            last_candle.close_time_ms,
            close_fill,
            ExitReason.END_OF_DATA,
            commission_rate,
        )
        trades.append(trade)
        equity += trade.net_pnl
        equity_curve[-1] = equity

    metrics = compute_metrics(trades, equity_curve, cfg.initial_capital)
    return BacktestResult(
        symbol=symbol,
        timeframe=timeframe,
        candles_evaluated=len(eval_candles),
        warmup_used=warmup_used,
        start_ms=eval_candles[0].open_time_ms,
        end_ms=eval_candles[-1].close_time_ms,
        config=cfg,
        engine_params=params,
        metrics=metrics,
        trades=tuple(trades),
        equity_curve=tuple(equity_curve),
    )


def run_group_backtest(
    candles: Sequence[Candle],
    group_id: str,
    engine_params: EngineParams | None = None,
    config: BacktestConfig | None = None,
    *,
    override_sl_atr_mult: float | None = None,
    override_rr_reward: float | None = None,
) -> BacktestResult:
    """Simulador determinista sin look-ahead usando IndicatorHub + StrategyComposer."""
    from trader.domain.strategies.composer import StrategyComposer

    params = engine_params or EngineParams()
    cfg = config or BacktestConfig()

    closed = [c for c in candles if c.is_closed]
    if not closed:
        empty_metrics = compute_metrics([], [cfg.initial_capital], cfg.initial_capital)
        return BacktestResult(
            symbol="",
            timeframe="",
            candles_evaluated=0,
            warmup_used=0,
            start_ms=0,
            end_ms=0,
            config=cfg,
            engine_params=params,
            metrics=empty_metrics,
            trades=(),
            equity_curve=(cfg.initial_capital,),
        )

    symbol = closed[0].symbol.upper()
    timeframe = closed[0].timeframe
    if len(closed) <= cfg.warmup_candles:
        empty_metrics = compute_metrics([], [cfg.initial_capital], cfg.initial_capital)
        return BacktestResult(
            symbol=symbol,
            timeframe=timeframe,
            candles_evaluated=0,
            warmup_used=len(closed),
            start_ms=closed[0].open_time_ms,
            end_ms=closed[-1].close_time_ms,
            config=cfg,
            engine_params=params,
            metrics=empty_metrics,
            trades=(),
            equity_curve=(cfg.initial_capital,),
        )

    composer = StrategyComposer(
        symbol=symbol,
        timeframe=timeframe,
        group_id=group_id,
        engine_params=params,
        history_capacity=max(500, cfg.warmup_candles),
    )
    warmup_used = composer.warmup(closed[: cfg.warmup_candles])
    eval_candles = closed[cfg.warmup_candles :]

    half_spread = cfg.spread_bps / 20_000.0
    commission_rate = cfg.commission_bps / 10_000.0

    equity = cfg.initial_capital
    equity_curve: list[float] = [equity]
    trades: list[SimulatedTrade] = []
    position: _OpenPosition | None = None
    pending_signal: SignalSnapshot | None = None
    pending_regime: str = ""
    last_regime: str = ""
    next_trade_id = 1

    for candle in eval_candles:
        if position is None and pending_signal is not None and pending_signal.side is not None:
            side = pending_signal.side
            entry_fill = (
                candle.open * (1.0 + half_spread)
                if side is Side.BUY
                else candle.open * (1.0 - half_spread)
            )
            atr = float(pending_signal.indicators.get("atr", 0.0))
            if override_sl_atr_mult is not None and override_rr_reward is not None and atr > 0.0:
                sl_offset = atr * override_sl_atr_mult
                tp_offset = sl_offset * override_rr_reward
                stop_loss = entry_fill - sl_offset if side is Side.BUY else entry_fill + sl_offset
                take_profit = entry_fill + tp_offset if side is Side.BUY else entry_fill - tp_offset
            else:
                raw_sl = pending_signal.indicators.get("stop_suggest")
                raw_tp = pending_signal.indicators.get("target_suggest")
                if raw_sl is not None and raw_tp is not None:
                    sl_offset = abs(pending_signal.price - raw_sl)
                    tp_offset = abs(raw_tp - pending_signal.price)
                    stop_loss = entry_fill - sl_offset if side is Side.BUY else entry_fill + sl_offset
                    take_profit = entry_fill + tp_offset if side is Side.BUY else entry_fill - tp_offset
                else:
                    stop_loss = (
                        entry_fill - atr * params.atr_stop_multiplier
                        if side is Side.BUY
                        else entry_fill + atr * params.atr_stop_multiplier
                    )
                    take_profit = (
                        entry_fill + atr * params.atr_target_multiplier
                        if side is Side.BUY
                        else entry_fill - atr * params.atr_target_multiplier
                    )

            sl_dist = abs(entry_fill - stop_loss)
            risk_amount = equity * (cfg.risk_per_trade_pct / 100.0)
            if sl_dist > 0.0 and risk_amount > 0.0 and equity > 0.0:
                sess, h_utc = session_from_ms(candle.open_time_ms)
                position = _OpenPosition(
                    trade_id=next_trade_id,
                    side=side,
                    entry_time_ms=candle.open_time_ms,
                    entry_price=entry_fill,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    quantity=risk_amount / sl_dist,
                    risk_amount=risk_amount,
                    atr=atr,
                    worst_price=entry_fill,
                    best_price=entry_fill,
                    regime=pending_regime,
                    session=sess,
                    hour_utc=h_utc,
                )
                next_trade_id += 1
            pending_signal = None

        if position is not None:
            position.bars_held += 1
            position.update_excursions(candle.high, candle.low)
            if position.side is Side.BUY:
                hit_sl = candle.low <= position.stop_loss
                hit_tp = candle.high >= position.take_profit
                sl_fill = position.stop_loss * (1.0 - half_spread)
            else:
                hit_sl = candle.high >= position.stop_loss
                hit_tp = candle.low <= position.take_profit
                sl_fill = position.stop_loss * (1.0 + half_spread)

            if hit_sl:
                trade = _close_position(
                    position, symbol, timeframe, candle.close_time_ms, sl_fill, ExitReason.STOP_LOSS, commission_rate
                )
                trades.append(trade)
                equity += trade.net_pnl
                position = None
            elif hit_tp:
                trade = _close_position(
                    position, symbol, timeframe, candle.close_time_ms, position.take_profit, ExitReason.TAKE_PROFIT, commission_rate
                )
                trades.append(trade)
                equity += trade.net_pnl
                position = None

        out_events = composer.on_candle(candle)
        for ev in out_events:
            if isinstance(ev, StrategyContextUpdated):
                last_regime = ev.regime
        confirmed = _extract_confirmed_signal(out_events)

        if position is not None:
            exit_reason: ExitReason | None = None
            if (
                cfg.close_on_opposite_signal
                and confirmed is not None
                and confirmed.side is not None
                and confirmed.side is not position.side
            ):
                exit_reason = ExitReason.OPPOSITE_SIGNAL
                pending_signal = confirmed
                pending_regime = last_regime
            elif cfg.max_hold_candles > 0 and position.bars_held >= cfg.max_hold_candles:
                exit_reason = ExitReason.TIME_STOP

            if exit_reason is not None:
                close_fill = (
                    candle.close * (1.0 - half_spread)
                    if position.side is Side.BUY
                    else candle.close * (1.0 + half_spread)
                )
                trade = _close_position(
                    position, symbol, timeframe, candle.close_time_ms, close_fill, exit_reason, commission_rate
                )
                trades.append(trade)
                equity += trade.net_pnl
                position = None
        elif confirmed is not None and confirmed.side is not None:
            pending_signal = confirmed
            pending_regime = last_regime

        equity_curve.append(equity)

    if position is not None:
        last_candle = eval_candles[-1]
        close_fill = (
            last_candle.close * (1.0 - half_spread)
            if position.side is Side.BUY
            else last_candle.close * (1.0 + half_spread)
        )
        trade = _close_position(
            position, symbol, timeframe, last_candle.close_time_ms, close_fill, ExitReason.END_OF_DATA, commission_rate
        )
        trades.append(trade)
        equity += trade.net_pnl
        equity_curve[-1] = equity

    metrics = compute_metrics(trades, equity_curve, cfg.initial_capital)
    return BacktestResult(
        symbol=symbol,
        timeframe=timeframe,
        candles_evaluated=len(eval_candles),
        warmup_used=warmup_used,
        start_ms=eval_candles[0].open_time_ms,
        end_ms=eval_candles[-1].close_time_ms,
        config=cfg,
        engine_params=params,
        metrics=metrics,
        trades=tuple(trades),
        equity_curve=tuple(equity_curve),
    )
