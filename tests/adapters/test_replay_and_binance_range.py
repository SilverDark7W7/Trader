"""Pruebas offline de ReplayFeed (mismo motor SignalEngine) y paginación Binance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trader.adapters.feeds.binance import TIMEFRAME_MS, BinanceFeed
from trader.adapters.feeds.replay import ReplayFeed
from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.application.backtest_service import sync_historical_cache
from trader.application.live_monitor import LiveMonitor
from trader.application.signal_service import SignalService
from trader.domain.engine.rules import EngineParams
from trader.domain.engine.signal_engine import SignalEngine
from trader.domain.events import SignalConfirmed
from trader.domain.latency import LatencyTracker
from trader.domain.models import Candle, MarketType


def _trend_candles(count: int, spike_idx: int) -> list[Candle]:
    candles: list[Candle] = []
    price = 1000.0
    for i in range(count):
        delta = 3.0 if i % 2 == 0 else -2.0
        nxt = price + delta
        vol = 25.0 if i == spike_idx else 10.0
        open_ms = 1_700_000_000_000 + i * 60_000
        candles.append(
            Candle(
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="1m",
                open_time_ms=open_ms,
                close_time_ms=open_ms + 59_999,
                open=price,
                high=max(price, nxt) + 0.5,
                low=min(price, nxt) - 0.5,
                close=nxt,
                volume=vol,
                is_closed=True,
            )
        )
        price = nxt
    return candles


async def test_replay_feed_matches_direct_signal_engine() -> None:
    candles = _trend_candles(count=90, spike_idx=82)
    params = EngineParams()

    # 1. Motor directo
    direct_engine = SignalEngine("BTCUSDT", "1m", params=params)
    direct_engine.warmup(candles[:80])
    direct_confirmed: list[SignalConfirmed] = []
    for c in candles[80:]:
        direct_confirmed.extend(
            e for e in direct_engine.on_candle(c, timestamp_ms=c.close_time_ms)
            if isinstance(e, SignalConfirmed)
        )

    # 2. A través de ReplayFeed + LiveMonitor + SignalService
    replay_feed = ReplayFeed(candles)
    replay_confirmed: list[SignalConfirmed] = []

    def on_signal(evt: object) -> None:
        if isinstance(evt, SignalConfirmed):
            replay_confirmed.append(evt)

    service = SignalService(params=params, publish=on_signal)
    monitor = LiveMonitor(
        feed=replay_feed,
        tracker=LatencyTracker(),
        publish=service.handle,
        clock_ms=lambda: 1_700_000_000_000,
        stale_check_interval_s=10.0,
        on_history=service.warmup,
    )
    report = await monitor.run("BTCUSDT", ["1m"], history_limit=80, duration_s=None)

    assert report.ticks == 10
    assert len(direct_confirmed) >= 1
    assert [e.signal.side for e in replay_confirmed] == [e.signal.side for e in direct_confirmed]
    assert [e.signal.price for e in replay_confirmed] == [e.signal.price for e in direct_confirmed]


async def test_binance_fetch_historical_range_paginates_and_syncs_cache(tmp_path: Path) -> None:
    interval = TIMEFRAME_MS["15m"]
    start_ms = 1_700_000_000_000
    total_rows = 1_250
    all_rows = [
        [
            start_ms + i * interval,
            "100.0",
            "101.0",
            "99.0",
            str(100.0 + i * 0.01),
            "10.0",
            start_ms + (i + 1) * interval - 1,
            "0",
            5,
            "0",
            "0",
            "0",
        ]
        for i in range(total_rows)
    ]
    end_ms = start_ms + (total_rows - 1) * interval
    calls = 0

    async def fake_http_get(_url: str, params: dict[str, Any] | None) -> list[list[Any]]:
        nonlocal calls
        calls += 1
        assert params is not None
        s = int(params["startTime"])
        e = int(params["endTime"])
        lim = int(params["limit"])
        return [r for r in all_rows if s <= int(r[0]) <= e][:lim]

    async def fake_sleep(_: float) -> None:
        return None

    feed = BinanceFeed(
        http_get_json=fake_http_get,
        sleep=fake_sleep,
        clock_ms=lambda: end_ms + interval * 5,
    )

    with SqliteCandleCache(tmp_path / "trader.db") as cache:
        downloaded, total = await sync_historical_cache(
            cache=cache,
            fetcher=feed,
            symbol="BTCUSDT",
            timeframe="15m",
            start_ms=start_ms,
            end_ms=end_ms,
            interval_ms=interval,
        )
        assert calls == 2  # 1000 + 250
        assert downloaded == total_rows
        assert total == total_rows

        # Segunda llamada con el mismo rango no debe volver a consultar la red
        downloaded_again, total_again = await sync_historical_cache(
            cache=cache,
            fetcher=feed,
            symbol="BTCUSDT",
            timeframe="15m",
            start_ms=start_ms,
            end_ms=end_ms,
            interval_ms=interval,
        )
        assert calls == 2
        assert downloaded_again == 0
        assert total_again == total_rows
