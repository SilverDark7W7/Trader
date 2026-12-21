"""Pruebas offline de reconexión automática del adaptador BinanceFeed."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

import orjson

from trader.adapters.feeds.binance import BinanceFeed
from trader.domain.events import FeedStatusChanged
from trader.domain.models import FeedStatus


def _kline_payload(event_time_ms: int, close_price: str, closed: bool = False) -> bytes:
    return orjson.dumps(
        {
            "stream": "btcusdt@kline_1m",
            "data": {
                "e": "kline",
                "E": event_time_ms,
                "s": "BTCUSDT",
                "k": {
                    "t": 1_700_000_000_000,
                    "T": 1_700_000_059_999,
                    "s": "BTCUSDT",
                    "i": "1m",
                    "o": "94000.0",
                    "c": close_price,
                    "h": "94300.0",
                    "l": "93950.0",
                    "v": "5.0",
                    "x": closed,
                },
            },
        }
    )


class _FakeWebSocket:
    def __init__(self, messages: list[bytes], fail_after: bool) -> None:
        self._messages = messages
        self._fail_after = fail_after

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[bytes]:
        for msg in self._messages:
            yield msg
        if self._fail_after:
            raise ConnectionError("dropped")


async def test_binance_feed_reconnects_with_backoff() -> None:
    statuses: list[FeedStatusChanged] = []
    delays: list[float] = []
    connections = 0

    @contextlib.asynccontextmanager
    async def fake_ws_connect(_url: str) -> AsyncIterator[_FakeWebSocket]:
        nonlocal connections
        connections += 1
        if connections == 1:
            yield _FakeWebSocket(
                [_kline_payload(1_000, "94001.0"), _kline_payload(2_000, "94002.0")],
                fail_after=True,
            )
        else:
            yield _FakeWebSocket(
                [_kline_payload(3_000, "94003.0"), _kline_payload(4_000, "94004.0", True)],
                fail_after=False,
            )

    async def fake_http_get(_url: str, _params: dict[str, Any] | None) -> dict[str, int]:
        return {"serverTime": 1_010}

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    feed = BinanceFeed(
        http_get_json=fake_http_get,
        ws_connect=fake_ws_connect,
        sleep=fake_sleep,
        clock_ms=lambda: 1_000,
        on_status=statuses.append,
        backoff_base_s=0.5,
        backoff_cap_s=30.0,
        backoff_jitter_ratio=0.0,
    )

    received_closes: list[float] = []
    async with contextlib.aclosing(feed.stream("BTCUSDT", ["1m"])) as stream:
        async for tick in stream:
            received_closes.append(tick.candle.close)
            if len(received_closes) == 4:
                await feed.close()

    assert received_closes == [94_001.0, 94_002.0, 94_003.0, 94_004.0]
    assert connections == 2
    assert delays == [0.5]
    connected_events = [e for e in statuses if e.status is FeedStatus.CONNECTED]
    reconnecting_events = [e for e in statuses if e.status is FeedStatus.RECONNECTING]
    assert len(connected_events) == 2
    assert len(reconnecting_events) == 1
    assert any(e.retry_in_s == 0.5 for e in reconnecting_events)
