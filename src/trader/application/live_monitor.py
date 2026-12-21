"""Caso de uso: monitoreo en vivo de velas, latencia y detección stale."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from trader.domain.events import CandleUpdated, FeedStatusChanged, LatencyUpdated
from trader.domain.latency import LatencyStats, LatencyTracker
from trader.domain.models import Candle, FeedStatus
from trader.ports.feed import MarketFeed


@dataclass(frozen=True, slots=True)
class LiveSessionReport:
    symbol: str
    timeframes: tuple[str, ...]
    initial_clock_offset_ms: float
    final_clock_offset_ms: float
    history_counts: dict[str, int]
    ticks: int
    closed_candles: int
    reconnects: int
    stale_alerts: int
    latency: LatencyStats


class LiveMonitor:
    """Orquesta sincronización de reloj, históricos, stream en vivo y watchdog stale."""

    def __init__(
        self,
        feed: MarketFeed,
        tracker: LatencyTracker,
        publish: Callable[[object], None],
        clock_ms: Callable[[], int],
        stale_check_interval_s: float = 0.5,
        on_history: Callable[[str, str, list[Candle]], object] | None = None,
    ) -> None:
        self._feed = feed
        self._tracker = tracker
        self._publish = publish
        self._clock_ms = clock_ms
        self._stale_check_interval_s = stale_check_interval_s
        self._on_history = on_history
        self._reconnects = 0
        self._stale_alerts = 0

    def handle_status(self, event: FeedStatusChanged) -> None:
        if event.status is FeedStatus.RECONNECTING:
            self._reconnects += 1
        self._publish(event)

    async def _stale_watchdog(self) -> None:
        while True:
            await asyncio.sleep(self._stale_check_interval_s)
            snapshot = self._tracker.check_stale(self._clock_ms())
            if snapshot is not None:
                self._stale_alerts += 1
                self._publish(LatencyUpdated(snapshot=snapshot))

    async def run(
        self,
        symbol: str,
        timeframes: Sequence[str],
        history_limit: int = 500,
        duration_s: float | None = None,
    ) -> LiveSessionReport:
        tf_tuple = tuple(timeframes)
        initial_clock_offset_ms = await self._feed.sync_clock_offset_ms()

        history_counts: dict[str, int] = {}
        for tf in tf_tuple:
            candles = await self._feed.fetch_historical(symbol, tf, history_limit)
            history_counts[tf] = len(candles)
            if self._on_history is not None:
                self._on_history(symbol.upper(), tf, candles)

        ticks = 0
        closed_candles = 0
        watchdog = asyncio.create_task(self._stale_watchdog())
        try:
            async with asyncio.timeout(duration_s):
                async with contextlib.aclosing(self._feed.stream(symbol, tf_tuple)) as stream:
                    async for tick in stream:
                        snapshot = self._tracker.record(
                            tick=tick,
                            clock_offset_ms=self._feed.current_clock_offset_ms(),
                        )
                        ticks += 1
                        if tick.candle.is_closed:
                            closed_candles += 1
                        self._publish(
                            CandleUpdated(
                                candle=tick.candle,
                                received_at_ms=tick.received_local_ms,
                            )
                        )
                        self._publish(LatencyUpdated(snapshot=snapshot))
        except TimeoutError:
            pass
        finally:
            watchdog.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog
            await self._feed.close()

        return LiveSessionReport(
            symbol=symbol.upper(),
            timeframes=tf_tuple,
            initial_clock_offset_ms=initial_clock_offset_ms,
            final_clock_offset_ms=self._feed.current_clock_offset_ms(),
            history_counts=history_counts,
            ticks=ticks,
            closed_candles=closed_candles,
            reconnects=self._reconnects,
            stale_alerts=self._stale_alerts,
            latency=self._tracker.stats(),
        )
