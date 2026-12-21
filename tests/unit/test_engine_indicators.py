"""Pruebas unitarias de indicadores incrementales O(1) vs referencia numpy."""

from __future__ import annotations

import numpy as np
import pytest

from trader.domain.engine.indicators import (
    IncrementalATR,
    IncrementalEMA,
    IncrementalRSI,
    RollingMean,
)


def _reference_ema(values: np.ndarray, period: int) -> list[float | None]:
    alpha = 2.0 / (period + 1.0)
    out: list[float | None] = [None] * (period - 1)
    ema = float(values[:period].mean())
    out.append(ema)
    for x in values[period:]:
        ema = float(x) * alpha + ema * (1.0 - alpha)
        out.append(ema)
    return out


def test_incremental_ema_matches_numpy_reference() -> None:
    rng = np.random.default_rng(7)
    values = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=120))
    period = 20
    ema = IncrementalEMA(period)
    expected = _reference_ema(values, period)

    for x, exp in zip(values, expected, strict=True):
        prev = ema.preview(float(x))
        got = ema.update(float(x))
        if exp is None:
            assert prev is None
            assert got is None
        else:
            assert prev == pytest.approx(exp, rel=1e-12, abs=1e-12)
            assert got == pytest.approx(exp, rel=1e-12, abs=1e-12)


def test_incremental_rsi_extremes() -> None:
    up = IncrementalRSI(14)
    for i in range(30):
        up.update(100.0 + i)
    assert up.ready
    assert up.value == pytest.approx(100.0)

    down = IncrementalRSI(14)
    for i in range(30):
        down.update(200.0 - i)
    assert down.ready
    assert down.value == pytest.approx(0.0)

    flat = IncrementalRSI(14)
    for _ in range(30):
        flat.update(100.0)
    assert flat.ready
    assert flat.value == pytest.approx(50.0)


def test_incremental_atr_constant_range() -> None:
    atr = IncrementalATR(14)
    for i in range(25):
        base = 100.0 + i * 0.0  # rango constante = 4.0
        atr.update(base + 2.0, base - 2.0, base)
    assert atr.ready
    assert atr.value == pytest.approx(4.0, abs=1e-12)


def test_preview_does_not_mutate_indicator_state() -> None:
    ema = IncrementalEMA(5)
    rsi = IncrementalRSI(5)
    atr = IncrementalATR(5)
    vol = RollingMean(5)

    for i in range(10):
        c = 100.0 + i
        ema.update(c)
        rsi.update(c)
        atr.update(c + 1.0, c - 1.0, c)
        vol.update(10.0 + i)

    snap = (ema.value, rsi.value, atr.value, vol.value)

    p1 = (ema.preview(120.0), rsi.preview(120.0), atr.preview(125.0, 118.0, 120.0), vol.preview(30.0))
    p2 = (ema.preview(120.0), rsi.preview(120.0), atr.preview(125.0, 118.0, 120.0), vol.preview(30.0))
    assert p1 == p2
    assert (ema.value, rsi.value, atr.value, vol.value) == snap

    u = (ema.update(120.0), rsi.update(120.0), atr.update(125.0, 118.0, 120.0), vol.update(30.0))
    assert u == p1


def test_rolling_mean() -> None:
    rm = RollingMean(3)
    assert rm.update(10.0) is None
    assert rm.update(20.0) is None
    assert rm.update(30.0) == pytest.approx(20.0)
    assert rm.update(40.0) == pytest.approx(30.0)
    assert rm.ready
