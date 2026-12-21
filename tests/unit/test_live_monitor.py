"""Pruebas unitarias de LiveMonitor (flujo normal y alerta stale) usando feed falso."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Sequence

from trader.application.live_monitor import LiveMonitor
from trader.domain.events import CandleUpdated, LatencyUpdated
from trader.domain.latency import LatencyTracker
from trader.domain.models import Candle, LatencyStatus, MarketTick, MarketType


def _make_candle(timeframe: str, close: float, is_closed: bool) -> Candle:
    return Candle(
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe=timeframe,
        open_time_ms=1_000,
        close_time_ms=60_999,
        open=100.0,
        high=102.0,
        low=99.0,
        close=close,
        volume=5.0,
        is_closed=is_closed,
    )


class _FakeFeed:
    def __init__(self, ticks: list[MarketTick], pause_after_last_s: float = 0.0) -> None:
        self._ticks = ticks
        self._pause_after_last_s = pause_after_last_s
        self.closed = False

    async def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[Candle]:
        return [_make_candle(timeframe, 100.0 + i, True) for i in range(min(3, limit))]

    async def stream(
        self,
        symbol: str,
        timeframes: Sequence[str],
    ) -> AsyncIterator[MarketTick]:
        for tick in self._ticks:
            yield tick
        if self._pause_after_last_s > 0:
            await asyncio.sleep(self._pause_after_last_s)

    async def sync_clock_offset_ms(self) -> float:
        return 12.5

    def current_clock_offset_ms(self) -> float:
        return 12.5

    async def close(self) -> None:
        self.closed = True


async def test_live_monitor_publishes_candles_latency_and_report() -> None:
    events: list[object] = []
    warmups: list[tuple[str, str, int]] = []
    ticks = [
        MarketTick(_make_candle("1m", 101.0, False), 1_000, 1_020, 0.5),
        MarketTick(_make_candle("1m", 102.0, True), 2_000, 2_030, 0.6),
    ]
    feed = _FakeFeed(ticks)
    tracker = LatencyTracker(ok_ms=150.0, warn_ms=400.0, stale_limit_s=3.0)
    monitor = LiveMonitor(
        feed=feed,
        tracker=tracker,
        publish=events.append,
        clock_ms=lambda: 2_050,
        stale_check_interval_s=0.05,
        on_history=lambda sym, tf, rows: warmups.append((sym, tf, len(rows))),
    )

    report = await monitor.run("BTCUSDT", ["1m", "5m"], history_limit=10, duration_s=None)

    assert feed.closed is True
    assert report.ticks == 2
    assert report.closed_candles == 1
    assert report.initial_clock_offset_ms == 12.5
    assert report.final_clock_offset_ms == 12.5
    assert report.history_counts == {"1m": 3, "5m": 3}
    assert warmups == [("BTCUSDT", "1m", 3), ("BTCUSDT", "5m", 3)]
    assert report.stale_alerts == 0
    assert len([e for e in events if isinstance(e, CandleUpdated)]) == 2
    assert len([e for e in events if isinstance(e, LatencyUpdated)]) == 2


async def test_live_monitor_emits_stale_critical_alert() -> None:
    events: list[object] = []
    now_ms = time.time_ns() // 1_000_000
    ticks = [MarketTick(_make_candle("1m", 101.0, False), now_ms - 10, now_ms, 0.5)]
    feed = _FakeFeed(ticks, pause_after_last_s=0.3)
    tracker = LatencyTracker(ok_ms=150.0, warn_ms=400.0, stale_limit_s=0.1)
    monitor = LiveMonitor(
        feed=feed,
        tracker=tracker,
        publish=events.append,
        clock_ms=lambda: time.time_ns() // 1_000_000,
        stale_check_interval_s=0.02,
    )

    report = await monitor.run("BTCUSDT", ["1m"], history_limit=5, duration_s=None)

    assert report.stale_alerts >= 1
    stale_events = [
        e
        for e in events
        if isinstance(e, LatencyUpdated) and e.snapshot.status is LatencyStatus.CRITICAL
    ]
    assert stale_events, "Se esperaba al menos un evento CRITICAL por feed congelado (stale)."
    assert stale_events[0].snapshot.stale_seconds > 0.1
