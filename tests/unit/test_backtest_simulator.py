"""Pruebas unitarias del simulador de backtesting (sin look-ahead, costos y métricas)."""

from __future__ import annotations

import pytest

from trader.domain.backtest.models import BacktestConfig, ExitReason, SimulatedTrade
from trader.domain.backtest.simulator import compute_metrics, run_backtest
from trader.domain.engine.rules import EngineParams
from trader.domain.models import Candle, MarketType, Side


def _candle(
    idx: int,
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    volume: float = 10.0,
) -> Candle:
    open_ms = 1_700_000_000_000 + idx * 60_000
    return Candle(
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="1m",
        open_time_ms=open_ms,
        close_time_ms=open_ms + 59_999,
        open=open_p,
        high=high_p,
        low=low_p,
        close=close_p,
        volume=volume,
        is_closed=True,
    )


def _uptrend_warmup(count: int = 80, start: float = 1000.0) -> tuple[list[Candle], float]:
    candles: list[Candle] = []
    price = start
    for i in range(count):
        delta = 3.0 if i % 2 == 0 else -2.0
        nxt = price + delta
        candles.append(_candle(i, price, max(price, nxt) + 0.5, min(price, nxt) - 0.5, nxt, volume=10.0))
        price = nxt
    return candles, price


def test_backtest_config_validation() -> None:
    with pytest.raises(ValueError):
        BacktestConfig(initial_capital=0.0)
    with pytest.raises(ValueError):
        BacktestConfig(risk_per_trade_pct=0.0)
    with pytest.raises(ValueError):
        BacktestConfig(commission_bps=-1.0)
    with pytest.raises(ValueError):
        BacktestConfig(spread_bps=-0.5)
    with pytest.raises(ValueError):
        BacktestConfig(max_hold_candles=-1)


def test_backtest_no_lookahead_reproducibility_and_take_profit() -> None:
    params = EngineParams()
    warmup, price = _uptrend_warmup(80)

    # Vela 80 dispara SignalConfirmed COMPRA (vol=25) -> entrada debe ser en apertura de vela 81
    c80 = _candle(80, price, price + 3.5, price - 0.5, price + 3.0, volume=25.0)
    entry_open = c80.close + 2.0  # gap visible para comprobar que entra en open de vela 81, no close 80
    # Vela 81 alcanza claramente el TP (+30 sobre entry_open, sin tocar SL)
    c81 = _candle(81, entry_open, entry_open + 30.0, entry_open - 0.5, entry_open + 25.0, volume=10.0)
    candles = [*warmup, c80, c81]

    cfg_zero = BacktestConfig(
        initial_capital=10_000.0,
        risk_per_trade_pct=1.0,
        commission_bps=0.0,
        spread_bps=0.0,
        warmup_candles=80,
    )
    res1 = run_backtest(candles, params, cfg_zero)
    res2 = run_backtest(candles, params, cfg_zero)

    assert res1 == res2  # determinista 100%
    assert len(res1.trades) == 1
    trade = res1.trades[0]
    assert trade.side is Side.BUY
    assert trade.entry_time_ms == c81.open_time_ms
    assert trade.entry_price == pytest.approx(entry_open)
    assert trade.exit_reason is ExitReason.TAKE_PROFIT
    assert trade.r_multiple == pytest.approx(2.0, abs=1e-6)  # TP=3*ATR / SL=1.5*ATR = 2R sin costos

    # Con comisiones y spread, net_pnl y r_multiple deben ser estrictamente menores
    cfg_costs = BacktestConfig(
        initial_capital=10_000.0,
        risk_per_trade_pct=1.0,
        commission_bps=10.0,
        spread_bps=4.0,
        warmup_candles=80,
    )
    res_costs = run_backtest(candles, params, cfg_costs)
    assert len(res_costs.trades) == 1
    assert res_costs.trades[0].fees > 0.0
    assert res_costs.trades[0].net_pnl < trade.net_pnl
    assert res_costs.trades[0].r_multiple < trade.r_multiple


def test_backtest_conservative_sl_tiebreak_same_candle() -> None:
    params = EngineParams()
    warmup, price = _uptrend_warmup(80)

    c80 = _candle(80, price, price + 3.5, price - 0.5, price + 3.0, volume=25.0)
    entry_open = c80.close
    # Vela 81 barre ambos extremos (toca tanto SL como TP) -> debe cerrar por STOP_LOSS
    c81 = _candle(81, entry_open, entry_open + 50.0, entry_open - 50.0, entry_open + 10.0, volume=10.0)

    cfg = BacktestConfig(commission_bps=0.0, spread_bps=0.0, warmup_candles=80)
    res = run_backtest([*warmup, c80, c81], params, cfg)

    assert len(res.trades) == 1
    assert res.trades[0].exit_reason is ExitReason.STOP_LOSS
    assert res.trades[0].r_multiple == pytest.approx(-1.0, abs=1e-6)


def test_backtest_time_stop_and_end_of_data() -> None:
    params = EngineParams()
    warmup, price = _uptrend_warmup(80)
    c80 = _candle(80, price, price + 3.5, price - 0.5, price + 3.0, volume=25.0)
    flat = c80.close
    # Velas quietas que no tocan SL ni TP
    c81 = _candle(81, flat, flat + 0.2, flat - 0.2, flat + 0.1, volume=5.0)
    c82 = _candle(82, flat + 0.1, flat + 0.3, flat - 0.1, flat + 0.2, volume=5.0)

    cfg_time = BacktestConfig(max_hold_candles=2, commission_bps=0.0, spread_bps=0.0, warmup_candles=80)
    res_time = run_backtest([*warmup, c80, c81, c82], params, cfg_time)
    assert len(res_time.trades) == 1
    assert res_time.trades[0].exit_reason is ExitReason.TIME_STOP
    assert res_time.trades[0].bars_held == 2

    cfg_eod = BacktestConfig(max_hold_candles=0, commission_bps=0.0, spread_bps=0.0, warmup_candles=80)
    res_eod = run_backtest([*warmup, c80, c81], params, cfg_eod)
    assert len(res_eod.trades) == 1
    assert res_eod.trades[0].exit_reason is ExitReason.END_OF_DATA


def test_compute_metrics_exact_values() -> None:
    t1 = SimulatedTrade(
        1, "BTCUSDT", "15m", Side.BUY, 1, 2, 100.0, 102.0, 99.0, 102.0,
        100.0, 100.0, 200.0, 5.0, 195.0, 1.95, 3, ExitReason.TAKE_PROFIT,
    )
    t2 = SimulatedTrade(
        2, "BTCUSDT", "15m", Side.BUY, 3, 4, 100.0, 99.0, 99.0, 102.0,
        100.0, 100.0, -100.0, 5.0, -105.0, -1.05, 2, ExitReason.STOP_LOSS,
    )
    equity = [10_000.0, 10_195.0, 10_090.0]
    m = compute_metrics([t1, t2], equity, initial_capital=10_000.0)

    assert m.total_trades == 2
    assert m.wins == 1 and m.losses == 1
    assert m.win_rate_pct == pytest.approx(50.0)
    assert m.profit_factor == pytest.approx(195.0 / 105.0)
    assert m.expectancy_r == pytest.approx((1.95 - 1.05) / 2.0)
    assert m.max_drawdown_abs == pytest.approx(105.0)
    assert m.max_drawdown_pct == pytest.approx((105.0 / 10_195.0) * 100.0)
    assert m.total_fees == pytest.approx(10.0)
    assert m.exit_counts == {"take_profit": 1, "stop_loss": 1}
