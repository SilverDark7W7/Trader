"""Pruebas unitarias para cálculo de reloj, latencia, countdown y detección stale."""

from __future__ import annotations

from trader.domain.latency import (
    LatencyTracker,
    candle_countdown_ms,
    estimate_clock_offset_ms,
    network_latency_ms,
)
from trader.domain.models import Candle, LatencyStatus, MarketTick, MarketType


def _make_tick(event_time_ms: int, received_local_ms: int, app_ms: float = 1.0) -> MarketTick:
    candle = Candle(
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="1m",
        open_time_ms=1_000,
        close_time_ms=60_999,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.5,
        volume=10.0,
        is_closed=False,
    )
    return MarketTick(
        candle=candle,
        event_time_ms=event_time_ms,
        received_local_ms=received_local_ms,
        app_ms=app_ms,
    )


def test_estimate_clock_offset_ms() -> None:
    # Local retrasado 50 ms respecto al exchange (RTT = 20 ms -> midpoint 1010)
    assert estimate_clock_offset_ms(1_000, 1_060, 1_020) == 50.0


def test_network_latency_ms_clamps_to_zero() -> None:
    assert network_latency_ms(1_000, 1_045, 0.0) == 45.0
    assert network_latency_ms(1_000, 990, 50.0) == 40.0
    assert network_latency_ms(2_000, 1_000, 0.0) == 0.0


def test_candle_countdown_ms() -> None:
    # Binance: close_time = open + 60_000 - 1 = 60_999
    assert candle_countdown_ms(60_999, 32_000, 0.0) == 29_000
    assert candle_countdown_ms(60_999, 32_000, 1_000.0) == 28_000
    assert candle_countdown_ms(60_999, 70_000, 0.0) == 0


def test_tracker_record_thresholds_and_stats() -> None:
    tracker = LatencyTracker(ok_ms=150.0, warn_ms=400.0, stale_limit_s=3.0)

    s_ok = tracker.record(_make_tick(1_000, 1_050, app_ms=2.0), clock_offset_ms=0.0)
    s_warn = tracker.record(_make_tick(2_000, 2_200, app_ms=2.0), clock_offset_ms=0.0)
    s_crit = tracker.record(_make_tick(3_000, 3_450, app_ms=4.0), clock_offset_ms=0.0)

    assert s_ok.status is LatencyStatus.OK
    assert s_warn.status is LatencyStatus.WARN
    assert s_crit.status is LatencyStatus.CRITICAL

    stats = tracker.stats()
    assert stats.samples == 3
    assert stats.p50_network_ms == 200.0
    assert stats.p95_network_ms == 450.0
    assert stats.max_network_ms == 450.0
    assert stats.avg_app_ms == (2.0 + 2.0 + 4.0) / 3.0


def test_tracker_stats_when_empty() -> None:
    tracker = LatencyTracker()
    stats = tracker.stats()
    assert stats.samples == 0
    assert stats.p50_network_ms == 0.0
    assert stats.avg_app_ms == 0.0


def test_tracker_check_stale_fires_once_and_resets() -> None:
    tracker = LatencyTracker(stale_limit_s=3.0)
    assert tracker.check_stale(10_000) is None

    tracker.record(_make_tick(1_000, 1_020), clock_offset_ms=0.0)
    assert tracker.check_stale(4_020) is None  # exactamente 3.0 s no supera el límite

    stale = tracker.check_stale(4_520)
    assert stale is not None
    assert stale.status is LatencyStatus.CRITICAL
    assert stale.stale_seconds == 3.5

    # No repite dentro del mismo episodio
    assert tracker.check_stale(6_000) is None

    # Un nuevo tick resetea el estado stale
    tracker.record(_make_tick(6_100, 6_120), clock_offset_ms=0.0)
    assert tracker.check_stale(7_000) is None
    stale_again = tracker.check_stale(9_500)
    assert stale_again is not None
    assert stale_again.status is LatencyStatus.CRITICAL


def test_tracker_uses_measured_network_ms_and_separates_candle_age() -> None:
    tracker = LatencyTracker(ok_ms=150.0, warn_ms=400.0, stale_limit_s=3.0)
    candle = Candle(
        market=MarketType.FOREX,
        symbol="EURUSD",
        timeframe="5m",
        open_time_ms=1_700_000_000_000,
        close_time_ms=1_700_000_299_999,
        open=1.0850,
        high=1.0855,
        low=1.0848,
        close=1.0852,
        volume=1.0,
        is_closed=False,
    )
    # Timestamp redondeado al minuto (42 s atrás), pero RTT real medido = 45 ms
    tick = MarketTick(
        candle=candle,
        event_time_ms=1_700_000_000_000,
        received_local_ms=1_700_000_042_000,
        app_ms=0.8,
        measured_network_ms=45.0,
    )
    snap = tracker.record(tick, clock_offset_ms=0.0)
    assert snap.network_ms == 45.0
    assert snap.candle_age_ms == 42_000.0
    assert snap.status is LatencyStatus.OK
