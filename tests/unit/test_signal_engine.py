"""Pruebas unitarias de SignalEngine (warmup, 2 etapas, cooldown, despeje y velocidad)."""

from __future__ import annotations

import time

from trader.domain.engine.rules import EngineParams
from trader.domain.engine.signal_engine import SignalEngine
from trader.domain.events import (
    SignalCleared,
    SignalConfirmed,
    SignalEvaluated,
    SignalPreparing,
)
from trader.domain.models import Candle, MarketType, Side, SignalStage


def _make_candle(
    idx: int,
    open_p: float,
    close_p: float,
    volume: float = 10.0,
    is_closed: bool = True,
) -> Candle:
    open_ms = 1_700_000_000_000 + idx * 60_000
    return Candle(
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="1m",
        open_time_ms=open_ms,
        close_time_ms=open_ms + 59_999,
        open=open_p,
        high=max(open_p, close_p) + 0.5,
        low=min(open_p, close_p) - 0.5,
        close=close_p,
        volume=volume,
        is_closed=is_closed,
    )


def _trend_series(count: int, up_step: float, down_step: float, start: float = 1000.0) -> tuple[list[Candle], float]:
    candles: list[Candle] = []
    price = start
    for i in range(count):
        delta = up_step if i % 2 == 0 else down_step
        nxt = price + delta
        candles.append(_make_candle(i, price, nxt, volume=10.0, is_closed=True))
        price = nxt
    return candles, price


def test_signal_engine_buy_preparing_confirmed_cooldown_and_clear() -> None:
    params = EngineParams()
    engine = SignalEngine("BTCUSDT", "1m", params=params, timer=time.perf_counter)

    history, price = _trend_series(200, up_step=3.0, down_step=-2.0)
    assert engine.warmup(history) == 200
    assert engine.ready

    # Vela 200 intravela (+3, vol 10) -> 3/4 -> PREPARANDO COMPRA una sola vez
    intra = _make_candle(200, price, price + 3.0, volume=10.0, is_closed=False)
    ev1 = engine.on_candle(intra)
    prep = [e for e in ev1 if isinstance(e, SignalPreparing)]
    assert len(prep) == 1
    assert prep[0].signal.side is Side.BUY
    assert prep[0].signal.confluences == 3

    # Repetir intravela -> anti-spam: sin evento nuevo
    assert engine.on_candle(intra) == []

    # Cierre con volumen 20 (x2) -> CONFIRMADA COMPRA 4/4
    close_200 = _make_candle(200, price, price + 3.0, volume=20.0, is_closed=True)
    ev2 = engine.on_candle(close_200)
    assert any(isinstance(e, SignalEvaluated) for e in ev2)
    conf = [e for e in ev2 if isinstance(e, SignalConfirmed)]
    assert len(conf) == 1
    sig = conf[0].signal
    assert sig.side is Side.BUY
    assert sig.confluences == 4
    assert sig.indicators["stop_suggest"] < sig.price < sig.indicators["target_suggest"]
    price = close_200.close

    # Vela 201 dentro del cooldown (cooldown=2) aunque tenga 4/4 -> degradada a PREPARANDO, NO CONFIRMED
    c201 = _make_candle(201, price, price - 2.0, volume=20.0, is_closed=True)
    ev3 = engine.on_candle(c201)
    assert not any(isinstance(e, SignalConfirmed) for e in ev3)
    price = c201.close

    # Vela 202 sigue en cooldown (al cerrar baja a 0) -> tampoco confirma
    c202 = _make_candle(202, price, price + 3.0, volume=25.0, is_closed=True)
    ev4 = engine.on_candle(c202)
    assert not any(isinstance(e, SignalConfirmed) for e in ev4)
    price = c202.close

    # Vela 203 fuera de cooldown -> confirma COMPRA otra vez (puede requerir caída leve antes para RSI<70)
    c203 = _make_candle(203, price, price - 1.5, volume=10.0, is_closed=True)
    engine.on_candle(c203)
    price = c203.close

    c204 = _make_candle(204, price, price + 2.0, volume=30.0, is_closed=True)
    ev5 = engine.on_candle(c204)
    conf_after = [e for e in ev5 if isinstance(e, SignalConfirmed)]
    assert len(conf_after) == 1
    assert conf_after[0].signal.side is Side.BUY
    price = c204.close

    # Transición PREPARING -> NEUTRAL emite SignalCleared
    prep_intra = _make_candle(205, price, price + 1.0, volume=10.0, is_closed=False)
    ev_p = engine.on_candle(prep_intra)
    assert any(isinstance(e, SignalPreparing) for e in ev_p)

    break_intra = _make_candle(205, price, price - 40.0, volume=10.0, is_closed=False)
    ev_c = engine.on_candle(break_intra)
    assert any(isinstance(e, SignalCleared) for e in ev_c)


def test_signal_engine_sell_confirmed() -> None:
    engine = SignalEngine("BTCUSDT", "1m", params=EngineParams())
    history, price = _trend_series(200, up_step=-3.0, down_step=2.0)
    engine.warmup(history)

    candle = _make_candle(200, price, price - 3.0, volume=25.0, is_closed=True)
    events = engine.on_candle(candle)
    conf = [e for e in events if isinstance(e, SignalConfirmed)]
    assert len(conf) == 1
    assert conf[0].signal.side is Side.SELL
    assert conf[0].signal.indicators["target_suggest"] < conf[0].signal.price < conf[0].signal.indicators["stop_suggest"]


def test_signal_engine_returns_empty_without_warmup() -> None:
    engine = SignalEngine("BTCUSDT", "1m", params=EngineParams())
    short_hist, price = _trend_series(10, up_step=3.0, down_step=-2.0)
    engine.warmup(short_hist)
    assert not engine.ready
    assert engine.on_candle(_make_candle(10, price, price + 1.0, is_closed=True)) == []


def test_signal_engine_speed_under_5ms_per_update() -> None:
    engine = SignalEngine("BTCUSDT", "1m", params=EngineParams())
    history, price = _trend_series(200, up_step=2.0, down_step=-1.5)
    engine.warmup(history)

    total_updates = 3_000
    t0 = time.perf_counter()
    for i in range(total_updates):
        idx = 200 + i // 3
        is_closed = (i % 3) == 2
        nxt = price + (1.0 if i % 2 == 0 else -0.8)
        engine.on_candle(_make_candle(idx, price, nxt, volume=12.0, is_closed=is_closed))
        if is_closed:
            price = nxt
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = elapsed_ms / total_updates
    assert avg_ms < 5.0
    assert engine.last_snapshot is not None
    assert engine.last_snapshot.stage in {SignalStage.NEUTRAL, SignalStage.PREPARING, SignalStage.CONFIRMED}
