"""Pruebas de remuestreo OHLCV y soporte completo de velas 1m a 1h en todos los feeds."""

from __future__ import annotations

from typing import Any

import pytest

from trader.adapters.feeds.binance import BinanceFeed
from trader.adapters.feeds.resampling import (
    INTRADAY_TIMEFRAMES,
    CandleResampler,
    resample_candles,
)
from trader.adapters.feeds.twelvedata import TwelveDataForexFeed
from trader.adapters.feeds.yahoo_forex import YahooForexFeed
from trader.domain.models import Candle, MarketType


def _one_min_candles(count: int, market: MarketType = MarketType.CRYPTO, symbol: str = "BTCUSDT") -> list[Candle]:
    base = (1_700_000_000_000 // 3_600_000) * 3_600_000  # límite exacto de 1h UTC
    out: list[Candle] = []
    for i in range(count):
        open_ms = base + i * 60_000
        out.append(
            Candle(
                market=market,
                symbol=symbol,
                timeframe="1m",
                open_time_ms=open_ms,
                close_time_ms=open_ms + 59_999,
                open=100.0 + i,
                high=102.0 + i,
                low=99.0 + i,
                close=101.0 + i,
                volume=10.0,
                is_closed=True,
            )
        )
    return out


def test_resample_candles_2m_and_3m_preserves_exact_ohlcv() -> None:
    c1m = _one_min_candles(6)
    c2m = resample_candles(c1m, "2m", 120_000)
    assert len(c2m) == 3
    assert c2m[0].timeframe == "2m"
    assert c2m[0].open == 100.0
    assert c2m[0].high == 103.0
    assert c2m[0].low == 99.0
    assert c2m[0].close == 102.0
    assert c2m[0].volume == pytest.approx(20.0)
    assert c2m[0].is_closed is True

    c3m = resample_candles(c1m, "3m", 180_000)
    assert len(c3m) == 2
    assert c3m[0].volume == pytest.approx(30.0)
    assert c3m[1].close == 106.0


def test_candle_resampler_streaming_closes_on_boundary() -> None:
    resampler = CandleResampler("2m", 120_000)
    c1m = _one_min_candles(3)

    emitted_0 = resampler.on_candle(c1m[0])
    assert len(emitted_0) == 1
    assert emitted_0[0].is_closed is False

    emitted_1 = resampler.on_candle(c1m[1])
    assert len(emitted_1) == 1
    assert emitted_1[0].is_closed is True
    assert emitted_1[0].volume == pytest.approx(20.0)

    emitted_2 = resampler.on_candle(c1m[2])
    assert len(emitted_2) == 2
    assert emitted_2[0].is_closed is True
    assert emitted_2[1].is_closed is False


async def test_binance_supports_derived_2m_and_10m_historical() -> None:
    base = 1_700_000_400_000

    async def fake_get(_url: str, params: dict[str, Any] | None) -> list[list[Any]]:
        assert params is not None
        step = 60_000 if params["interval"] == "1m" else 300_000
        return [
            [base + i * step, "100.0", "105.0", "98.0", "102.0", "5.0", base + (i + 1) * step - 1]
            for i in range(6)
        ]

    feed = BinanceFeed(http_get_json=fake_get, clock_ms=lambda: base + 5_000_000)
    c2m = await feed.fetch_historical("BTCUSDT", "2m", 3)
    assert len(c2m) == 3
    assert all(c.timeframe == "2m" for c in c2m)

    c10m = await feed.fetch_historical("BTCUSDT", "10m", 3)
    assert len(c10m) == 3
    assert all(c.timeframe == "10m" for c in c10m)


async def test_forex_feeds_support_3m_and_45m_variants() -> None:
    async def fake_td_get(_url: str, _params: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "status": "ok",
            "values": [
                {"datetime": f"2026-12-21 10:0{5 - i}:00", "open": "1.0800", "high": "1.0810", "low": "1.0790", "close": "1.0805"}
                for i in range(6)
            ],
        }

    td = TwelveDataForexFeed(api_key="demo", http_get_json=fake_td_get)
    td_3m = await td.fetch_historical("EURUSD", "3m", 2)
    assert len(td_3m) == 2
    assert all(c.timeframe == "3m" for c in td_3m)

    async def fake_yf_get(_url: str, _params: dict[str, Any] | None) -> dict[str, Any]:
        base_s = 1_700_000_400
        return {
            "chart": {
                "result": [
                    {
                        "timestamp": [base_s + i * 900 for i in range(6)],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [1.08] * 6,
                                    "high": [1.09] * 6,
                                    "low": [1.07] * 6,
                                    "close": [1.085] * 6,
                                    "volume": [10] * 6,
                                }
                            ]
                        },
                    }
                ],
                "error": None,
            }
        }

    yf = YahooForexFeed(http_get_json=fake_yf_get)
    yf_45m = await yf.fetch_historical("EURUSD", "45m", 2)
    assert len(yf_45m) == 2
    assert all(c.timeframe == "45m" for c in yf_45m)
    assert INTRADAY_TIMEFRAMES == (
        "1m",
        "2m",
        "3m",
        "5m",
        "10m",
        "15m",
        "30m",
        "45m",
        "1h",
        "2h",
        "3h",
        "4h",
        "6h",
        "8h",
        "12h",
    )


async def test_multi_hour_timeframes_supported_without_days() -> None:
    base = (1_700_000_000_000 // 43_200_000) * 43_200_000  # límite exacto 12h UTC

    async def fake_binance(_url: str, _params: dict[str, Any] | None) -> list[list[Any]]:
        step = 3_600_000
        return [
            [base + i * step, "100.0", "105.0", "98.0", "102.0", "5.0", base + (i + 1) * step - 1]
            for i in range(6)
        ]

    b_feed = BinanceFeed(http_get_json=fake_binance, clock_ms=lambda: base + 50_000_000)
    c3h = await b_feed.fetch_historical("BTCUSDT", "3h", 2)
    assert len(c3h) == 2
    assert all(c.timeframe == "3h" for c in c3h)

    async def fake_td(_url: str, _params: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "status": "ok",
            "values": [
                {"datetime": f"2026-12-21 {11 - i:02d}:00:00", "open": "1.0800", "high": "1.0820", "low": "1.0780", "close": "1.0810"}
                for i in range(12)
            ],
        }

    td = TwelveDataForexFeed(api_key="demo", http_get_json=fake_td)
    td_6h = await td.fetch_historical("EURUSD", "6h", 2)
    assert len(td_6h) == 2
    assert all(c.timeframe == "6h" for c in td_6h)

    async def fake_yf(_url: str, _params: dict[str, Any] | None) -> dict[str, Any]:
        base_s = base // 1000
        return {
            "chart": {
                "result": [
                    {
                        "timestamp": [base_s + i * 3600 for i in range(12)],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [1.08] * 12,
                                    "high": [1.09] * 12,
                                    "low": [1.07] * 12,
                                    "close": [1.085] * 12,
                                    "volume": [10] * 12,
                                }
                            ]
                        },
                    }
                ],
                "error": None,
            }
        }

    yf = YahooForexFeed(http_get_json=fake_yf)
    yf_12h = await yf.fetch_historical("EURUSD", "12h", 1)
    assert len(yf_12h) == 1
    assert yf_12h[0].timeframe == "12h"
