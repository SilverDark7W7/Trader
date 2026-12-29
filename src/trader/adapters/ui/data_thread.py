"""Hilo de datos asyncio (Thread 2) desacoplado del hilo principal Qt."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Sequence

from trader.adapters.feeds.binance import wall_clock_ms
from trader.adapters.feeds.factory import create_market_feed
from trader.application.live_monitor import LiveMonitor
from trader.application.signal_service import SignalService
from trader.config import Settings
from trader.domain.engine.rules import EngineParams
from trader.domain.events import FeedStatusChanged
from trader.domain.latency import LatencyTracker
from trader.domain.models import Candle, FeedStatus, MarketType
from trader.ports.bus import EventBus
from trader.runtime import run_async


class DataWorkerThread:
    """Ejecuta LiveMonitor + SignalService en un hilo dedicado con uvloop/winloop."""

    def __init__(
        self,
        settings: Settings,
        engine_params: EngineParams,
        bus: EventBus,
        symbol: str,
        timeframes: Sequence[str],
        market: MarketType = MarketType.CRYPTO,
        on_history: Callable[[str, str, list[Candle]], None] | None = None,
    ) -> None:
        self._settings = settings
        self._engine_params = engine_params
        self._bus = bus
        self._symbol = symbol.upper()
        self._timeframes = tuple(timeframes)
        self._market = market
        self._on_history = on_history

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[object] | None = None
        self._stop_requested = threading.Event()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_requested.clear()
        self._thread = threading.Thread(target=self._run_thread, name="trader-data", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 3.0) -> None:
        self._stop_requested.set()
        loop = self._loop
        task = self._task
        if loop is not None and task is not None and not loop.is_closed():
            loop.call_soon_threadsafe(task.cancel)
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def _run_thread(self) -> None:
        try:
            run_async(self._async_main())
        except Exception as exc:
            logging.getLogger("trader").exception("Error en hilo de datos (%s): %s", self._symbol, exc)
            self._bus.publish(FeedStatusChanged(status=FeedStatus.DISCONNECTED, detail=str(exc)))

    async def _async_main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()

        signal_service = SignalService(
            params=self._engine_params,
            publish=self._bus.publish,
            timer=time.perf_counter,
            history_capacity=self._settings.markets.history_candles,
        )

        def handle_history(sym: str, tf: str, candles: list[Candle]) -> None:
            signal_service.warmup(sym, tf, candles)
            if self._on_history is not None:
                self._on_history(sym, tf, candles)

        def publish_from_monitor(event: object) -> None:
            self._bus.publish(event)
            signal_service.handle(event)

        tracker = LatencyTracker(
            ok_ms=self._settings.latency.ok_ms,
            warn_ms=self._settings.latency.warn_ms,
            stale_limit_s=self._settings.latency.stale_seconds,
        )

        monitor_holder: list[LiveMonitor] = []

        def forward_status(event: FeedStatusChanged) -> None:
            if monitor_holder:
                monitor_holder[0].handle_status(event)
            else:
                self._bus.publish(event)

        feed = create_market_feed(
            market=self._market,
            settings=self._settings,
            on_status=forward_status,
        )
        monitor = LiveMonitor(
            feed=feed,
            tracker=tracker,
            publish=publish_from_monitor,
            clock_ms=wall_clock_ms,
            stale_check_interval_s=self._settings.feeds.stale_check_interval_seconds,
            on_history=handle_history,
        )
        monitor_holder.append(monitor)

        try:
            await monitor.run(
                symbol=self._symbol,
                timeframes=self._timeframes,
                history_limit=self._settings.markets.history_candles,
                duration_s=None,
            )
        except asyncio.CancelledError:
            await feed.close()
