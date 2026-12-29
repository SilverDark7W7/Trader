"""Adaptador de mercado para Binance (REST histórico + WebSocket en vivo)."""

from __future__ import annotations

import asyncio
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

import orjson
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from trader.adapters.feeds.backoff import next_backoff_delay
from trader.adapters.feeds.resampling import CandleResampler, resample_candles
from trader.domain.events import FeedStatusChanged
from trader.domain.latency import estimate_clock_offset_ms
from trader.domain.models import Candle, FeedStatus, MarketTick, MarketType

TIMEFRAME_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

# Variantes intermedias derivadas sin look-ahead desde velas nativas de Binance
_BINANCE_RESAMPLED: dict[str, tuple[str, int, int]] = {
    "2m": ("1m", 2, 120_000),
    "10m": ("5m", 2, 600_000),
    "45m": ("15m", 3, 2_700_000),
    "3h": ("1h", 3, 10_800_000),
}

SUPPORTED_TIMEFRAMES = frozenset(TIMEFRAME_MS.keys())

_REGION_BLOCK_MESSAGE = (
    "Binance bloqueado en tu región: cambia a "
    "https://data-api.binance.vision y wss://data-stream.binance.vision "
    "en settings.yaml"
)


class FeedError(RuntimeError):
    """Error fatal o HTTP al comunicarse con el proveedor de mercado."""


def wall_clock_ms() -> int:
    """Hora actual local en milisegundos (epoch)."""
    return time.time_ns() // 1_000_000


def build_stream_url(ws_base_url: str, symbol: str, timeframes: Sequence[str]) -> str:
    """Construye la URL de stream combinado de klines de Binance."""
    if not timeframes:
        raise ValueError("Debe indicarse al menos un timeframe.")
    invalid = [tf for tf in timeframes if tf not in SUPPORTED_TIMEFRAMES]
    if invalid:
        raise ValueError(f"Timeframes no soportados por Binance: {', '.join(invalid)}")
    base = ws_base_url.rstrip("/")
    lower_sym = symbol.strip().lower()
    streams = "/".join(f"{lower_sym}@kline_{tf}" for tf in timeframes)
    return f"{base}/stream?streams={streams}"


def parse_rest_kline(
    row: list[Any],
    symbol: str,
    timeframe: str,
    server_now_ms: int,
) -> Candle:
    """Convierte una fila de GET /api/v3/klines en una entidad Candle."""
    open_time_ms = int(row[0])
    close_time_ms = int(row[6])
    return Candle(
        market=MarketType.CRYPTO,
        symbol=symbol.upper(),
        timeframe=timeframe,
        open_time_ms=open_time_ms,
        close_time_ms=close_time_ms,
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
        volume=float(row[5]),
        is_closed=close_time_ms < server_now_ms,
    )


def parse_ws_kline_message(
    raw: str | bytes,
    received_local_ms: int,
) -> MarketTick | None:
    """Decodifica un mensaje WebSocket kline (simple o combinado) con orjson."""
    t0 = time.perf_counter()
    payload = orjson.loads(raw)
    if not isinstance(payload, dict):
        return None
    data = payload.get("data", payload)
    if not isinstance(data, dict) or data.get("e") != "kline":
        return None

    kline = data["k"]
    candle = Candle(
        market=MarketType.CRYPTO,
        symbol=str(kline["s"]),
        timeframe=str(kline["i"]),
        open_time_ms=int(kline["t"]),
        close_time_ms=int(kline["T"]),
        open=float(kline["o"]),
        high=float(kline["h"]),
        low=float(kline["l"]),
        close=float(kline["c"]),
        volume=float(kline["v"]),
        is_closed=bool(kline["x"]),
    )
    app_ms = (time.perf_counter() - t0) * 1000.0
    return MarketTick(
        candle=candle,
        event_time_ms=int(data["E"]),
        received_local_ms=received_local_ms,
        app_ms=app_ms,
    )


def _http_get_json_sync(url: str, params: dict[str, Any] | None = None) -> Any:
    full_url = url
    if params:
        full_url = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(full_url, headers={"User-Agent": "Trader/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return orjson.loads(response.read())
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 451):
            raise FeedError(f"HTTP {exc.code}: {_REGION_BLOCK_MESSAGE}") from exc
        raise FeedError(f"HTTP {exc.code} al consultar {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise FeedError(f"Error de red al consultar {url}: {exc.reason}") from exc


async def _default_http_get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    return await asyncio.to_thread(_http_get_json_sync, url, params)


def _default_ws_connect(url: str) -> Any:
    return connect(
        url,
        ping_interval=20,
        ping_timeout=20,
        open_timeout=10,
        close_timeout=2,
        max_queue=1024,
        compression=None,
    )


HttpGetJson = Callable[[str, dict[str, Any] | None], Awaitable[Any]]
WsConnect = Callable[[str], Any]
SleepFn = Callable[[float], Awaitable[None]]
StatusCallback = Callable[[FeedStatusChanged], None]


class BinanceFeed:
    """Implementación del puerto MarketFeed para datos públicos de Binance."""

    def __init__(
        self,
        rest_base_url: str = "https://api.binance.com",
        ws_base_url: str = "wss://stream.binance.com:9443",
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
        force_drop_after_s: float | None = None,
    ) -> None:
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
        self._force_drop_after_s = force_drop_after_s

        self._clock_offset_ms: float = 0.0
        self._closed: bool = False
        self._drop_forced: bool = False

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

    def current_clock_offset_ms(self) -> float:
        return self._clock_offset_ms

    async def sync_clock_offset_ms(self) -> float:
        url = f"{self._rest_base_url}/api/v3/time"
        local_send = self._clock_ms()
        payload = await self._http_get_json(url, None)
        local_recv = self._clock_ms()
        server_time_ms = int(payload["serverTime"])
        self._clock_offset_ms = estimate_clock_offset_ms(
            local_send_ms=local_send,
            server_time_ms=server_time_ms,
            local_recv_ms=local_recv,
        )
        return self._clock_offset_ms

    async def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[Candle]:
        if timeframe in _BINANCE_RESAMPLED:
            base_tf, factor, target_ms = _BINANCE_RESAMPLED[timeframe]
            base_candles = await self.fetch_historical(
                symbol,
                base_tf,
                min(max(1, limit) * factor, 1000),
            )
            resampled = resample_candles(base_candles, timeframe, target_ms)
            return resampled[-limit:] if limit > 0 else resampled
        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Timeframe no soportado por Binance: {timeframe}")
        upper_symbol = symbol.strip().upper()
        url = f"{self._rest_base_url}/api/v3/klines"
        params = {
            "symbol": upper_symbol,
            "interval": timeframe,
            "limit": min(max(1, limit), 1000),
        }
        rows = await self._http_get_json(url, params)
        server_now_ms = int(self._clock_ms() + self._clock_offset_ms)
        return [parse_rest_kline(row, upper_symbol, timeframe, server_now_ms) for row in rows]

    async def fetch_historical_range(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
        *,
        on_progress: Callable[[int], None] | None = None,
    ) -> list[Candle]:
        """Descarga paginada de velas cerradas en [start_ms, end_ms] (lotes de 1000)."""
        if timeframe not in TIMEFRAME_MS:
            raise ValueError(f"Timeframe no soportado por Binance: {timeframe}")
        if end_ms < start_ms:
            return []

        interval_ms = TIMEFRAME_MS[timeframe]
        upper_symbol = symbol.strip().upper()
        url = f"{self._rest_base_url}/api/v3/klines"

        collected: dict[int, Candle] = {}
        cursor = start_ms
        page = 0

        while cursor <= end_ms:
            params: dict[str, Any] = {
                "symbol": upper_symbol,
                "interval": timeframe,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            }
            rows = await self._http_get_json(url, params)
            if not rows:
                break

            server_now_ms = int(self._clock_ms() + self._clock_offset_ms)
            last_open_ms = cursor
            for row in rows:
                candle = parse_rest_kline(row, upper_symbol, timeframe, server_now_ms)
                last_open_ms = candle.open_time_ms
                if candle.is_closed and start_ms <= candle.open_time_ms <= end_ms:
                    collected[candle.open_time_ms] = candle

            page += 1
            if on_progress is not None:
                on_progress(len(collected))

            next_cursor = last_open_ms + interval_ms
            if next_cursor <= cursor or len(rows) < 1000:
                break
            cursor = next_cursor
            await self._sleep(0.05)

        return [collected[k] for k in sorted(collected)]

    async def stream(
        self,
        symbol: str,
        timeframes: Sequence[str],
    ) -> AsyncIterator[MarketTick]:
        native_tfs: list[str] = []
        requested_native: set[str] = set()
        resamplers_by_base: dict[str, list[CandleResampler]] = {}

        for tf in timeframes:
            if tf in _BINANCE_RESAMPLED:
                base_tf, _factor, target_ms = _BINANCE_RESAMPLED[tf]
                if base_tf not in native_tfs:
                    native_tfs.append(base_tf)
                resamplers_by_base.setdefault(base_tf, []).append(
                    CandleResampler(tf, target_ms)
                )
            else:
                requested_native.add(tf)
                if tf not in native_tfs:
                    native_tfs.append(tf)

        url = build_stream_url(self._ws_base_url, symbol, native_tfs)
        self._closed = False
        attempt = 0
        has_connected_once = False

        try:
            while not self._closed:
                if has_connected_once:
                    self._emit_status(FeedStatus.CONNECTING, f"Conectando a {symbol}", attempt=attempt)
                else:
                    self._emit_status(FeedStatus.CONNECTING, f"Conectando a {symbol}")

                try:
                    async with self._ws_connect(url) as ws:
                        connected_at = time.monotonic()
                        is_reconnect = has_connected_once
                        has_connected_once = True
                        attempt = 0
                        self._emit_status(FeedStatus.CONNECTED, f"{symbol} ({', '.join(timeframes)})")

                        if is_reconnect:
                            try:
                                await self.sync_clock_offset_ms()
                            except Exception:
                                pass

                        async for raw in ws:
                            if self._closed:
                                return
                            tick = parse_ws_kline_message(raw, self._clock_ms())
                            if tick is not None:
                                src_tf = tick.candle.timeframe
                                if src_tf in requested_native:
                                    yield tick
                                for resampler in resamplers_by_base.get(src_tf, ()):
                                    for agg_candle in resampler.on_candle(tick.candle):
                                        yield MarketTick(
                                            candle=agg_candle,
                                            event_time_ms=tick.event_time_ms,
                                            received_local_ms=tick.received_local_ms,
                                            app_ms=tick.app_ms,
                                            measured_network_ms=tick.measured_network_ms,
                                        )
                            if (
                                self._force_drop_after_s is not None
                                and not self._drop_forced
                                and (time.monotonic() - connected_at) >= self._force_drop_after_s
                            ):
                                self._drop_forced = True
                                raise ConnectionError("Caída simulada")

                    if self._closed:
                        return
                    raise ConnectionError("Stream cerrado por el servidor")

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
                            f"Se superó el máximo de reconexiones ({self._max_reconnect_attempts})."
                        ) from exc
                    delay = next_backoff_delay(
                        attempt=attempt,
                        base_s=self._backoff_base_s,
                        cap_s=self._backoff_cap_s,
                        jitter_ratio=self._backoff_jitter_ratio,
                    )
                    self._emit_status(
                        FeedStatus.RECONNECTING,
                        f"Reintentando tras: {exc}",
                        attempt=attempt,
                        retry_in_s=delay,
                    )
                    await self._sleep(delay)
        finally:
            self._emit_status(FeedStatus.STOPPED, "Feed detenido")

    async def close(self) -> None:
        self._closed = True
