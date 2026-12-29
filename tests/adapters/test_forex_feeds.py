"""Pruebas offline de conectores Forex (Twelve Data REST/WS y guardia MT5 en Linux)."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import AsyncIterator
from typing import Any

import orjson
import pytest

from trader.adapters.feeds.binance import FeedError
from trader.adapters.feeds.mt5 import Mt5ForexFeed
from trader.adapters.feeds.twelvedata import (
    TwelveDataForexFeed,
    compact_symbol,
    normalize_forex_symbol,
)
from trader.domain.models import MarketType


class _FakeTdWs:
    def __init__(self, messages: list[bytes]) -> None:
        self._messages = messages
        self.sent: list[str] = []

    async def send(self, data: str) -> None:
        self.sent.append(data)

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[bytes]:
        for msg in self._messages:
            yield msg


def test_forex_symbol_normalization() -> None:
    assert normalize_forex_symbol("EURUSD") == "EUR/USD"
    assert normalize_forex_symbol("eur/usd") == "EUR/USD"
    assert compact_symbol("EUR/USD") == "EURUSD"


async def test_twelvedata_missing_api_key_raises_clear_error() -> None:
    feed = TwelveDataForexFeed(api_key="")
    with pytest.raises(FeedError, match="TWELVEDATA_API_KEY"):
        await feed.fetch_historical("EURUSD", "5m", 10)


async def test_twelvedata_rest_history_and_ws_candle_aggregation() -> None:
    async def fake_http_get(_url: str, params: dict[str, Any] | None) -> dict[str, Any]:
        assert params is not None
        assert params["symbol"] == "EUR/USD"
        assert params["interval"] == "5min"
        return {
            "status": "ok",
            "values": [
                {"datetime": "2026-12-21 10:05:00", "open": "1.0850", "high": "1.0860", "low": "1.0845", "close": "1.0855"},
                {"datetime": "2026-12-21 10:00:00", "open": "1.0840", "high": "1.0852", "low": "1.0838", "close": "1.0850"},
            ],
        }

    ws_messages = [
        orjson.dumps({"event": "subscribe-status", "status": "ok"}),
        orjson.dumps({"event": "price", "symbol": "EUR/USD", "price": 1.0855, "timestamp": 1_700_000_040}),
        orjson.dumps({"event": "price", "symbol": "EUR/USD", "price": 1.0862, "timestamp": 1_700_000_050}),
        # Nuevo minuto -> debe cerrar la vela anterior y abrir la nueva
        orjson.dumps({"event": "price", "symbol": "EUR/USD", "price": 1.0865, "timestamp": 1_700_000_100}),
    ]
    fake_ws = _FakeTdWs(ws_messages)

    @contextlib.asynccontextmanager
    async def fake_ws_connect(_url: str) -> AsyncIterator[_FakeTdWs]:
        yield fake_ws

    feed = TwelveDataForexFeed(
        api_key="demo-key",
        http_get_json=fake_http_get,
        ws_connect=fake_ws_connect,
        clock_ms=lambda: 1_700_000_100_050,
    )

    history = await feed.fetch_historical("EURUSD", "5m", 2)
    assert len(history) == 2
    assert history[0].open_time_ms < history[1].open_time_ms
    assert history[0].market is MarketType.FOREX
    assert history[0].symbol == "EURUSD"

    ticks = []
    async with contextlib.aclosing(feed.stream("EURUSD", ["1m"])) as stream:
        async for tick in stream:
            ticks.append(tick)
            if len(ticks) == 4:
                await feed.close()

    assert fake_ws.sent and "EUR/USD" in fake_ws.sent[0]
    closed_ticks = [t for t in ticks if t.candle.is_closed]
    assert len(closed_ticks) == 1
    assert closed_ticks[0].candle.market is MarketType.FOREX
    assert closed_ticks[0].candle.high == pytest.approx(1.0862)


async def test_twelvedata_minute_floored_timestamp_does_not_trigger_false_critical_latency() -> None:
    from trader.domain.latency import LatencyTracker
    from trader.domain.models import LatencyStatus

    # Twelve Data redondea timestamp al inicio del minuto (:00), 42 segundos antes del reloj local
    minute_start_s = 1_700_000_040
    local_now_ms = (minute_start_s + 42) * 1000
    ws_messages = [
        orjson.dumps({"event": "subscribe-status", "status": "ok"}),
        orjson.dumps({"event": "price", "symbol": "EUR/USD", "price": 1.0855, "timestamp": minute_start_s}),
    ]
    fake_ws = _FakeTdWs(ws_messages)

    @contextlib.asynccontextmanager
    async def fake_ws_connect(_url: str) -> AsyncIterator[_FakeTdWs]:
        yield fake_ws

    feed = TwelveDataForexFeed(
        api_key="demo-key",
        ws_connect=fake_ws_connect,
        clock_ms=lambda: local_now_ms,
    )

    received = []
    async with contextlib.aclosing(feed.stream("EURUSD", ["5m"])) as stream:
        async for tick in stream:
            received.append(tick)
            await feed.close()

    assert len(received) == 1
    tick = received[0]
    assert tick.measured_network_ms is not None
    assert tick.measured_network_ms < 500.0

    tracker = LatencyTracker(ok_ms=150.0, warn_ms=400.0, stale_limit_s=3.0)
    snap = tracker.record(tick, clock_offset_ms=0.0)
    assert snap.status is LatencyStatus.OK
    assert snap.network_ms < 150.0
    assert snap.candle_age_ms >= 42_000.0


async def test_mt5_guard_on_non_windows() -> None:
    if sys.platform != "win32":
        feed = Mt5ForexFeed()
        with pytest.raises(FeedError, match="Windows"):
            await feed.fetch_historical("EURUSD", "1m", 10)


async def test_yahoo_forex_feed_parses_eurusd_without_api_key() -> None:
    from trader.adapters.feeds.yahoo_forex import YahooForexFeed, to_yahoo_forex_ticker

    assert to_yahoo_forex_ticker("EURUSD") == "EURUSD=X"
    assert to_yahoo_forex_ticker("eur/usd") == "EURUSD=X"

    async def fake_get(_url: str, _params: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "chart": {
                "result": [
                    {
                        "timestamp": [1_700_000_000, 1_700_000_300],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [1.0680, 1.0685],
                                    "high": [1.0690, 1.0695],
                                    "low": [1.0675, 1.0682],
                                    "close": [1.0685, 1.0691],
                                    "volume": [0, 0],
                                }
                            ]
                        },
                    }
                ],
                "error": None,
            }
        }

    feed = YahooForexFeed(http_get_json=fake_get)
    candles = await feed.fetch_historical("EURUSD", "5m", 10)
    assert len(candles) == 2
    assert candles[0].market is MarketType.FOREX
    assert candles[0].symbol == "EURUSD"
    assert candles[0].is_closed is True
    assert candles[1].close == pytest.approx(1.0691)


def test_factory_injects_forex_api_key_from_central_settings(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trader.adapters.feeds.factory import create_market_feed
    from trader.adapters.feeds.yahoo_forex import YahooForexFeed
    from trader.config import load_settings

    monkeypatch.delenv("TWELVEDATA_API_KEY", raising=False)

    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")
    settings_no_key = load_settings(env_path=empty_env)
    assert isinstance(create_market_feed(MarketType.FOREX, settings_no_key), YahooForexFeed)

    key_env = tmp_path / ".env.withkey"
    key_env.write_text("TWELVEDATA_API_KEY=injected-key-123\n", encoding="utf-8")
    settings_with_key = load_settings(env_path=key_env)
    feed = create_market_feed(MarketType.FOREX, settings_with_key)
    assert isinstance(feed, TwelveDataForexFeed)
    assert feed._api_key == "injected-key-123"
