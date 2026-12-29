"""Adaptador Forex multiplataforma (Linux y Windows) usando Twelve Data REST + WebSocket."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson
from websockets.exceptions import ConnectionClosed

from trader.adapters.feeds.backoff import next_backoff_delay
from trader.adapters.feeds.binance import (
    FeedError,
    HttpGetJson,
    SleepFn,
    StatusCallback,
    WsConnect,
    _default_http_get_json,
    _default_ws_connect,
    wall_clock_ms,
)
from trader.adapters.feeds.resampling import TIMEFRAME_INTERVAL_MS, resample_candles
from trader.domain.events import FeedStatusChanged
from trader.domain.models import Candle, FeedStatus, MarketTick, MarketType

TWELVE_INTERVALS: dict[str, tuple[str, int]] = {
    "1m": ("1min", 60_000),
    "5m": ("5min", 300_000),
    "15m": ("15min", 900_000),
    "30m": ("30min", 1_800_000),
    "45m": ("45min", 2_700_000),
    "1h": ("1h", 3_600_000),
    "4h": ("4h", 14_400_000),
    "1d": ("1day", 86_400_000),
}

_TWELVE_RESAMPLED: dict[str, tuple[str, int, int]] = {
    "2m": ("1m", 2, 120_000),
    "3m": ("1m", 3, 180_000),
    "10m": ("5m", 2, 600_000),
}


def normalize_forex_symbol(symbol: str) -> str:
    """Convierte 'EURUSD' -> 'EUR/USD' para Twelve Data (mantiene si ya tiene '/')."""
    clean = symbol.strip().upper()
    if "/" in clean:
        return clean
    if len(clean) == 6 and clean.isalpha():
        return f"{clean[:3]}/{clean[3:]}"
    return clean


def compact_symbol(symbol: str) -> str:
    """Convierte 'EUR/USD' -> 'EURUSD' para uso interno uniforme."""
    return symbol.strip().upper().replace("/", "")


def load_env_value(key: str, env_path: Path | None = None) -> str:
    """Lee una variable de entorno o un archivo .env local sin dependencias externas."""
    val = os.environ.get(key, "").strip()
    if val:
        return val
    path = env_path or (Path.cwd() / ".env")
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return ""


def _parse_iso_ms(dt_str: str) -> int:
    # Twelve Data devuelve 'YYYY-MM-DD HH:MM:SS' o 'YYYY-MM-DD' en UTC
    normalized = dt_str.strip().replace(" ", "T")
    if len(normalized) == 10:
        normalized += "T00:00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)


def parse_twelvedata_rest_row(
    row: dict[str, Any],
    symbol: str,
    timeframe: str,
    interval_ms: int,
) -> Candle:
    open_ms = _parse_iso_ms(str(row["datetime"]))
    return Candle(
        market=MarketType.FOREX,
        symbol=compact_symbol(symbol),
        timeframe=timeframe,
        open_time_ms=open_ms,
        close_time_ms=open_ms + interval_ms - 1,
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
        volume=float(row.get("volume", 0.0) or 0.0),
        is_closed=True,
    )


class _CandleAggregator:
    """Agrega ticks de precio en vivo en velas OHLCV por timeframe."""

    def __init__(self, symbol: str, timeframe: str, interval_ms: int) -> None:
        self._symbol = compact_symbol(symbol)
        self._timeframe = timeframe
        self._interval_ms = interval_ms
        self._bucket_open: int | None = None
        self._open = 0.0
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self._volume = 0.0

    def on_price(self, price: float, event_time_ms: int, volume: float = 1.0) -> list[Candle]:
        bucket_open = (event_time_ms // self._interval_ms) * self._interval_ms
        emitted: list[Candle] = []

        if self._bucket_open is not None and bucket_open > self._bucket_open:
            emitted.append(
                Candle(
                    market=MarketType.FOREX,
                    symbol=self._symbol,
                    timeframe=self._timeframe,
                    open_time_ms=self._bucket_open,
                    close_time_ms=self._bucket_open + self._interval_ms - 1,
                    open=self._open,
                    high=self._high,
                    low=self._low,
                    close=self._close,
                    volume=self._volume,
                    is_closed=True,
                )
            )
            self._bucket_open = None

        if self._bucket_open is None:
            self._bucket_open = bucket_open
            self._open = self._high = self._low = self._close = price
            self._volume = volume
        else:
            self._high = max(self._high, price)
            self._low = min(self._low, price)
            self._close = price
            self._volume += volume

        emitted.append(
            Candle(
                market=MarketType.FOREX,
                symbol=self._symbol,
                timeframe=self._timeframe,
                open_time_ms=self._bucket_open,
                close_time_ms=self._bucket_open + self._interval_ms - 1,
                open=self._open,
                high=self._high,
                low=self._low,
                close=self._close,
                volume=self._volume,
                is_closed=False,
            )
        )
        return emitted


class TwelveDataForexFeed:
    """Implementación multiplataforma del puerto MarketFeed para Forex vía Twelve Data."""

    def __init__(
        self,
        api_key: str | None = None,
        rest_base_url: str = "https://api.twelvedata.com",
        ws_base_url: str = "wss://ws.twelvedata.com/v1/quotes/price",
        *,
        http_get_json: HttpGetJson | None = None,
        ws_connect: WsConnect | None = None,
        sleep: SleepFn = asyncio.sleep,
        clock_ms: Callable[[], int] = wall_clock_ms,
        on_status: StatusCallback | None = None,
        backoff_base_s: float = 0.5,
        backoff_cap_s: float = 30.0,
        backoff_jitter_ratio: float = 0.2,
        max_reconnect_attempts: int | None = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else load_env_value("TWELVEDATA_API_KEY")).strip()
        self._rest_base_url = rest_base_url.rstrip("/")
        self._ws_base_url = ws_base_url.rstrip("/")
        self._http_get_json = http_get_json or _default_http_get_json
        self._ws_connect = ws_connect or _default_ws_connect
        self._sleep = sleep
        self._clock_ms = clock_ms
        self._on_status = on_status
        self._backoff_base_s = backoff_base_s
        self._backoff_cap_s = backoff_cap_s
        self._backoff_jitter_ratio = backoff_jitter_ratio
        self._max_reconnect_attempts = max_reconnect_attempts
        self._closed = False
        self._measured_network_ms: float = 0.0
        self._ping_interval_s: float = 15.0

    def _require_key(self) -> str:
        if not self._api_key:
            raise FeedError(
                "Falta TWELVEDATA_API_KEY para conectar a Forex. "
                "Obtén una clave gratuita en twelvedata.com y agrégala a tu archivo .env."
            )
        return self._api_key

    def _emit_status(
        self,
        status: FeedStatus,
        detail: str = "",
        attempt: int = 0,
        retry_in_s: float = 0.0,
    ) -> None:
        if self._on_status is not None:
            self._on_status(
                FeedStatusChanged(
                    status=status,
                    detail=detail,
                    attempt=attempt,
                    retry_in_s=retry_in_s,
                )
            )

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
        if timeframe in _TWELVE_RESAMPLED:
            base_tf, factor, target_ms = _TWELVE_RESAMPLED[timeframe]
            base_candles = await self.fetch_historical(
                symbol,
                base_tf,
                min(max(1, limit) * factor, 5000),
            )
            resampled = resample_candles(base_candles, timeframe, target_ms)
            return resampled[-limit:] if limit > 0 else resampled
        if timeframe not in TWELVE_INTERVALS:
            raise ValueError(f"Timeframe Forex no soportado por Twelve Data: {timeframe}")
        key = self._require_key()
        td_interval, interval_ms = TWELVE_INTERVALS[timeframe]
        td_symbol = normalize_forex_symbol(symbol)
        url = f"{self._rest_base_url}/time_series"
        params = {
            "symbol": td_symbol,
            "interval": td_interval,
            "outputsize": min(max(1, limit), 5000),
            "timezone": "UTC",
            "apikey": key,
        }
        payload = await self._http_get_json(url, params)
        if isinstance(payload, dict) and payload.get("status") == "error":
            raise FeedError(f"Twelve Data error: {payload.get('message', 'desconocido')}")
        values = payload.get("values", []) if isinstance(payload, dict) else []
        # Twelve Data devuelve más reciente primero -> invertir a orden cronológico ASC
        candles = [
            parse_twelvedata_rest_row(row, symbol, timeframe, interval_ms)
            for row in reversed(values)
        ]
        return candles

    async def _measure_ws_ping_ms(self, ws: Any) -> float | None:
        """Mide latencia real one-way (RTT / 2) vía ping WebSocket si está disponible."""
        ping_fn = getattr(ws, "ping", None)
        if not callable(ping_fn):
            return None
        try:
            t0 = time.perf_counter()
            pong_waiter = await ping_fn()
            if pong_waiter is not None:
                await asyncio.wait_for(pong_waiter, timeout=3.0)
            return max(0.0, (time.perf_counter() - t0) * 500.0)
        except Exception:
            return None

    async def stream(
        self,
        symbol: str,
        timeframes: Sequence[str],
    ) -> AsyncIterator[MarketTick]:
        key = self._require_key()
        if not timeframes:
            raise ValueError("Debe indicarse al menos un timeframe.")
        for tf in timeframes:
            if tf not in TWELVE_INTERVALS and tf not in _TWELVE_RESAMPLED:
                raise ValueError(f"Timeframe Forex no soportado: {tf}")

        td_symbol = normalize_forex_symbol(symbol)
        url = f"{self._ws_base_url}?apikey={key}"
        aggregators = {
            tf: _CandleAggregator(
                symbol,
                tf,
                TWELVE_INTERVALS[tf][1]
                if tf in TWELVE_INTERVALS
                else TIMEFRAME_INTERVAL_MS[tf],
            )
            for tf in timeframes
        }
        self._closed = False
        attempt = 0

        try:
            while not self._closed:
                self._emit_status(FeedStatus.CONNECTING, f"Forex {td_symbol}", attempt=attempt)
                try:
                    async with self._ws_connect(url) as ws:
                        attempt = 0
                        sub_msg = orjson.dumps(
                            {"action": "subscribe", "params": {"symbols": td_symbol}}
                        ).decode("utf-8")
                        sub_sent_at = time.perf_counter()
                        await ws.send(sub_msg)
                        measured_sub_rtt = False
                        last_ping_at = time.monotonic()
                        self._emit_status(FeedStatus.CONNECTED, f"{td_symbol} ({', '.join(timeframes)})")

                        async for raw in ws:
                            if self._closed:
                                return
                            t0 = time.perf_counter()
                            if not measured_sub_rtt:
                                self._measured_network_ms = max(0.0, (t0 - sub_sent_at) * 500.0)
                                measured_sub_rtt = True
                            msg = orjson.loads(raw)
                            if not isinstance(msg, dict) or msg.get("event") != "price":
                                continue

                            # Refrescar RTT real cada ~15 s sin bloquear el parseo
                            now_mono = time.monotonic()
                            if (now_mono - last_ping_at) >= self._ping_interval_s:
                                last_ping_at = now_mono
                                ping_ms = await self._measure_ws_ping_ms(ws)
                                if ping_ms is not None:
                                    self._measured_network_ms = ping_ms

                            price = float(msg["price"])
                            ts_s = float(msg.get("timestamp", self._clock_ms() / 1000.0))
                            candle_ts_ms = int(ts_s * 1000)
                            recv_ms = self._clock_ms()
                            app_ms = (time.perf_counter() - t0) * 1000.0
                            vol = float(msg.get("day_volume", 1.0) or 1.0)
                            for agg in aggregators.values():
                                for candle in agg.on_price(price, candle_ts_ms, volume=vol):
                                    yield MarketTick(
                                        candle=candle,
                                        event_time_ms=candle_ts_ms,
                                        received_local_ms=recv_ms,
                                        app_ms=app_ms,
                                        measured_network_ms=self._measured_network_ms,
                                    )

                    if self._closed:
                        return
                    raise ConnectionError("Stream Forex cerrado por el servidor")
                except asyncio.CancelledError:
                    raise
                except (ConnectionClosed, OSError, TimeoutError, ConnectionError) as exc:
                    if self._closed:
                        return
                    self._emit_status(FeedStatus.DISCONNECTED, str(exc))
                    attempt += 1
                    if (
                        self._max_reconnect_attempts is not None
                        and attempt > self._max_reconnect_attempts
                    ):
                        raise FeedError(
                            f"Se superó el máximo de reconexiones Forex ({self._max_reconnect_attempts})."
                        ) from exc
                    delay = next_backoff_delay(
                        attempt=attempt,
                        base_s=self._backoff_base_s,
                        cap_s=self._backoff_cap_s,
                        jitter_ratio=self._backoff_jitter_ratio,
                    )
                    self._emit_status(
                        FeedStatus.RECONNECTING,
                        f"Reintentando Forex tras: {exc}",
                        attempt=attempt,
                        retry_in_s=delay,
                    )
                    await self._sleep(delay)
        finally:
            self._emit_status(FeedStatus.STOPPED, "Feed Forex detenido")

    async def close(self) -> None:
        self._closed = True
