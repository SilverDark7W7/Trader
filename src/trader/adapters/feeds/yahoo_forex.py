"""Adaptador Forex gratuito sin API key (Linux y Windows) usando Yahoo Finance Chart API."""

from __future__ import annotations

import asyncio
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import orjson

from trader.adapters.feeds.binance import (
    FeedError,
    HttpGetJson,
    SleepFn,
    StatusCallback,
    wall_clock_ms,
)
from trader.adapters.feeds.resampling import resample_candles
from trader.adapters.feeds.twelvedata import compact_symbol
from trader.domain.events import FeedStatusChanged
from trader.domain.models import Candle, FeedStatus, MarketTick, MarketType

YAHOO_INTERVALS: dict[str, tuple[str, str, int]] = {
    "1m": ("1m", "1d", 60_000),
    "2m": ("2m", "5d", 120_000),
    "5m": ("5m", "5d", 300_000),
    "15m": ("15m", "5d", 900_000),
    "30m": ("30m", "1mo", 1_800_000),
    "1h": ("60m", "3mo", 3_600_000),
    "1d": ("1d", "1y", 86_400_000),
}

_YAHOO_RESAMPLED: dict[str, tuple[str, int, int]] = {
    "3m": ("1m", 3, 180_000),
    "10m": ("5m", 2, 600_000),
    "45m": ("15m", 3, 2_700_000),
    "2h": ("1h", 2, 7_200_000),
    "3h": ("1h", 3, 10_800_000),
    "4h": ("1h", 4, 14_400_000),
    "6h": ("1h", 6, 21_600_000),
    "8h": ("1h", 8, 28_800_000),
    "12h": ("1h", 12, 43_200_000),
}


_YAHOO_SPECIAL_TICKERS: dict[str, str] = {
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
}


def to_yahoo_forex_ticker(symbol: str) -> str:
    """Convierte 'EURUSD' -> 'EURUSD=X' y metales ('XAUUSD' -> 'GC=F')."""
    clean = compact_symbol(symbol)
    if clean in _YAHOO_SPECIAL_TICKERS:
        return _YAHOO_SPECIAL_TICKERS[clean]
    return clean if clean.endswith(("=X", "=F")) else f"{clean}=X"


def _yahoo_http_get_sync(url: str, params: dict[str, Any] | None = None) -> Any:
    full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    req = urllib.request.Request(full_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return orjson.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise FeedError(f"Yahoo Finance HTTP {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise FeedError(f"Error de red Yahoo Finance: {exc.reason}") from exc


async def _default_yahoo_http_get(url: str, params: dict[str, Any] | None = None) -> Any:
    return await asyncio.to_thread(_yahoo_http_get_sync, url, params)


def parse_yahoo_chart_candles(
    payload: dict[str, Any],
    symbol: str,
    timeframe: str,
    interval_ms: int,
) -> list[Candle]:
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        err = chart.get("error")
        raise FeedError(f"Yahoo Finance sin datos para {symbol}: {err}")

    result = results[0]
    timestamps = result.get("timestamp") or []
    quotes = (result.get("indicators") or {}).get("quote") or []
    if not timestamps or not quotes:
        return []

    q = quotes[0]
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    vols = q.get("volume") or []

    sym = compact_symbol(symbol)
    candles: list[Candle] = []
    count = len(timestamps)
    for i in range(count):
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        lo = lows[i] if i < len(lows) else None
        c = closes[i] if i < len(closes) else None
        if o is None or h is None or lo is None or c is None:
            continue
        v = float(vols[i]) if (i < len(vols) and vols[i] is not None) else 1.0
        open_ms = int(timestamps[i]) * 1000
        candles.append(
            Candle(
                market=MarketType.FOREX,
                symbol=sym,
                timeframe=timeframe,
                open_time_ms=open_ms,
                close_time_ms=open_ms + interval_ms - 1,
                open=float(o),
                high=float(h),
                low=float(lo),
                close=float(c),
                volume=v if v > 0.0 else 1.0,
                is_closed=i < count - 1,
            )
        )
    return candles


class YahooForexFeed:
    """Conector Forex gratuito sin API key (cumple MarketFeed)."""

    def __init__(
        self,
        *,
        http_get_json: HttpGetJson | None = None,
        sleep: SleepFn = asyncio.sleep,
        clock_ms: Callable[[], int] = wall_clock_ms,
        on_status: StatusCallback | None = None,
        poll_interval_s: float = 2.0,
    ) -> None:
        self._http_get_json = http_get_json or _default_yahoo_http_get
        self._sleep = sleep
        self._clock_ms = clock_ms
        self._on_status = on_status
        self._poll_interval_s = poll_interval_s
        self._closed = False

    def _emit_status(self, status: FeedStatus, detail: str = "") -> None:
        if self._on_status is not None:
            self._on_status(FeedStatusChanged(status=status, detail=detail))

    async def sync_clock_offset_ms(self) -> float:
        return 0.0

    def current_clock_offset_ms(self) -> float:
        return 0.0

    async def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[Candle]:
        if timeframe in _YAHOO_RESAMPLED:
            base_tf, factor, target_ms = _YAHOO_RESAMPLED[timeframe]
            base_candles = await self.fetch_historical(
                symbol,
                base_tf,
                max(1, limit) * factor if limit > 0 else 0,
            )
            resampled = resample_candles(base_candles, timeframe, target_ms)
            return resampled[-limit:] if limit > 0 else resampled
        if timeframe not in YAHOO_INTERVALS:
            raise ValueError(f"Timeframe Forex no soportado: {timeframe}")
        interval, range_str, interval_ms = YAHOO_INTERVALS[timeframe]
        ticker = to_yahoo_forex_ticker(symbol)
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        payload = await self._http_get_json(url, {"interval": interval, "range": range_str})
        candles = parse_yahoo_chart_candles(payload, symbol, timeframe, interval_ms)
        return candles[-limit:] if limit > 0 else candles

    async def stream(
        self,
        symbol: str,
        timeframes: Sequence[str],
    ) -> AsyncIterator[MarketTick]:
        self._closed = False
        sym = compact_symbol(symbol)
        self._emit_status(FeedStatus.CONNECTING, f"Forex {sym} (Yahoo sin API key)")
        connected = False

        try:
            while not self._closed:
                for tf in timeframes:
                    if self._closed:
                        return
                    t0 = time.perf_counter()
                    try:
                        candles = await self.fetch_historical(sym, tf, 3)
                    except (FeedError, OSError, TimeoutError) as exc:
                        self._emit_status(FeedStatus.DISCONNECTED, str(exc))
                        connected = False
                        continue
                    if not connected:
                        connected = True
                        self._emit_status(FeedStatus.CONNECTED, f"{sym} ({', '.join(timeframes)})")
                    if candles:
                        latest = candles[-1]
                        now_ms = self._clock_ms()
                        app_ms = (time.perf_counter() - t0) * 1000.0
                        yield MarketTick(
                            candle=latest,
                            event_time_ms=now_ms,
                            received_local_ms=now_ms,
                            app_ms=app_ms,
                        )
                await self._sleep(self._poll_interval_s)
        finally:
            self._emit_status(FeedStatus.STOPPED, "Feed Forex detenido")

    async def close(self) -> None:
        self._closed = True
