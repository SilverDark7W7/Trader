"""Pruebas de parseo, URL y backoff del adaptador Binance (100% offline)."""

from __future__ import annotations

import orjson
import pytest

from trader.adapters.feeds.backoff import next_backoff_delay
from trader.adapters.feeds.binance import (
    build_stream_url,
    parse_rest_kline,
    parse_ws_kline_message,
)
from trader.domain.models import MarketType


def test_parse_combined_ws_kline_message() -> None:
    raw = orjson.dumps(
        {
            "stream": "btcusdt@kline_1m",
            "data": {
                "e": "kline",
                "E": 1_700_000_010_000,
                "s": "BTCUSDT",
                "k": {
                    "t": 1_700_000_000_000,
                    "T": 1_700_000_059_999,
                    "s": "BTCUSDT",
                    "i": "1m",
                    "o": "94000.0",
                    "c": "94200.5",
                    "h": "94300.0",
                    "l": "93950.0",
                    "v": "12.5",
                    "x": False,
                },
            },
        }
    )

    tick = parse_ws_kline_message(raw, received_local_ms=1_700_000_010_042)
    assert tick is not None
    assert tick.event_time_ms == 1_700_000_010_000
    assert tick.received_local_ms == 1_700_000_010_042
    assert tick.app_ms >= 0.0
    assert tick.candle.market is MarketType.CRYPTO
    assert tick.candle.symbol == "BTCUSDT"
    assert tick.candle.timeframe == "1m"
    assert tick.candle.open == 94_000.0
    assert tick.candle.close == 94_200.5
    assert tick.candle.high == 94_300.0
    assert tick.candle.low == 93_950.0
    assert tick.candle.volume == 12.5
    assert tick.candle.is_closed is False


def test_parse_non_kline_message_returns_none() -> None:
    assert parse_ws_kline_message(b'{"result":null,"id":1}', 1_000) is None
    assert parse_ws_kline_message(b'{"e":"trade","E":123}', 1_000) is None


def test_parse_rest_kline() -> None:
    row = [
        1_700_000_000_000,
        "94000.0",
        "94300.0",
        "93950.0",
        "94200.5",
        "12.5",
        1_700_000_059_999,
        "0",
        10,
        "0",
        "0",
        "0",
    ]
    closed = parse_rest_kline(row, "btcusdt", "1m", server_now_ms=1_700_000_060_000)
    open_c = parse_rest_kline(row, "btcusdt", "1m", server_now_ms=1_700_000_050_000)

    assert closed.symbol == "BTCUSDT"
    assert closed.is_closed is True
    assert closed.close == 94_200.5
    assert open_c.is_closed is False


def test_build_stream_url_and_validation() -> None:
    url = build_stream_url("wss://stream.binance.com:9443/", "BTCUSDT", ["1m", "5m", "15m"])
    assert (
        url
        == "wss://stream.binance.com:9443/stream?streams="
        "btcusdt@kline_1m/btcusdt@kline_5m/btcusdt@kline_15m"
    )

    with pytest.raises(ValueError):
        build_stream_url("wss://stream.binance.com:9443", "BTCUSDT", [])

    with pytest.raises(ValueError):
        build_stream_url("wss://stream.binance.com:9443", "BTCUSDT", ["7m"])


def test_next_backoff_delay_without_jitter() -> None:
    delays = [
        next_backoff_delay(attempt, base_s=0.5, cap_s=30.0, jitter_ratio=0.0)
        for attempt in range(1, 9)
    ]
    assert delays == [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
