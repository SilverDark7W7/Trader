"""Pruebas unitarias del buffer circular CandleSeries."""

from __future__ import annotations

import pytest

from trader.domain.engine.ring_buffer import CandleSeries, UpdateKind
from trader.domain.models import Candle, MarketType


def _candle(open_ms: int, close: float, is_closed: bool, symbol: str = "BTCUSDT", tf: str = "1m") -> Candle:
    return Candle(
        market=MarketType.CRYPTO,
        symbol=symbol,
        timeframe=tf,
        open_time_ms=open_ms,
        close_time_ms=open_ms + 59_999,
        open=close,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        volume=10.0,
        is_closed=is_closed,
    )


def test_ring_buffer_intrabar_closed_and_capacity() -> None:
    series = CandleSeries("btcusdt", "1m", capacity=3)

    assert series.update(_candle(1_000, 100.0, False)) is UpdateKind.INTRABAR
    assert series.current is not None
    assert len(series) == 0

    assert series.update(_candle(1_000, 101.0, True)) is UpdateKind.CLOSED
    assert series.current is None
    assert len(series) == 1
    assert series.last_closed is not None
    assert series.last_closed.close == 101.0

    # Duplicado o fuera de orden se ignora
    assert series.update(_candle(1_000, 102.0, True)) is UpdateKind.IGNORED
    assert series.update(_candle(500, 99.0, False)) is UpdateKind.IGNORED

    # Respeta capacidad máxima
    assert series.update(_candle(61_000, 102.0, True)) is UpdateKind.CLOSED
    assert series.update(_candle(121_000, 103.0, True)) is UpdateKind.CLOSED
    assert series.update(_candle(181_000, 104.0, True)) is UpdateKind.CLOSED
    assert len(series) == 3
    assert [c.open_time_ms for c in series.closed] == [61_000, 121_000, 181_000]


def test_ring_buffer_ignores_older_intrabar_and_rejects_mismatch() -> None:
    series = CandleSeries("BTCUSDT", "1m")
    assert series.update(_candle(61_000, 100.0, False)) is UpdateKind.INTRABAR
    assert series.update(_candle(1_000, 99.0, False)) is UpdateKind.IGNORED

    with pytest.raises(ValueError):
        series.update(_candle(121_000, 100.0, True, symbol="ETHUSDT"))

    with pytest.raises(ValueError):
        series.update(_candle(121_000, 100.0, True, tf="5m"))
