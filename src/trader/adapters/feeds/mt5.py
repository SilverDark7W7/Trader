"""Adaptador opcional MetaTrader 5 para Forex (exclusivo Windows)."""

from __future__ import annotations

import asyncio
import importlib
import sys
from collections.abc import AsyncIterator, Sequence
from typing import Any

from trader.adapters.feeds.binance import FeedError, wall_clock_ms
from trader.domain.models import Candle, MarketTick, MarketType


class Mt5ForexFeed:
    """Adaptador opcional bajo MarketFeed que usa la librería MetaTrader5 en Windows."""

    def __init__(self, poll_interval_s: float = 0.5) -> None:
        self._poll_interval_s = poll_interval_s
        self._mt5: Any = None
        self._closed = False

    def _ensure_mt5(self) -> Any:
        if sys.platform != "win32":
            raise FeedError(
                "El adaptador MetaTrader5 solo está disponible en Windows. "
                "En Linux usa el proveedor multiplataforma 'twelvedata'."
            )
        if self._mt5 is None:
            try:
                mt5 = importlib.import_module("MetaTrader5")
            except ImportError as exc:
                raise FeedError(
                    "Paquete 'MetaTrader5' no instalado. En Windows ejecuta: uv pip install MetaTrader5"
                ) from exc
            if not mt5.initialize():
                raise FeedError(f"No se pudo inicializar MetaTrader5: {mt5.last_error()}")
            self._mt5 = mt5
        return self._mt5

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
        mt5 = self._ensure_mt5()
        tf_map = {
            "1m": mt5.TIMEFRAME_M1,
            "5m": mt5.TIMEFRAME_M5,
            "15m": mt5.TIMEFRAME_M15,
            "1h": mt5.TIMEFRAME_H1,
            "4h": mt5.TIMEFRAME_H4,
            "1d": mt5.TIMEFRAME_D1,
        }
        if timeframe not in tf_map:
            raise ValueError(f"Timeframe MT5 no soportado: {timeframe}")
        rates = await asyncio.to_thread(mt5.copy_rates_from_pos, symbol.upper(), tf_map[timeframe], 0, limit)
        if rates is None:
            return []
        out: list[Candle] = []
        for idx, r in enumerate(rates):
            open_ms = int(r["time"]) * 1000
            out.append(
                Candle(
                    market=MarketType.FOREX,
                    symbol=symbol.upper(),
                    timeframe=timeframe,
                    open_time_ms=open_ms,
                    close_time_ms=open_ms + 59_999,
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    volume=float(r["tick_volume"]),
                    is_closed=idx < len(rates) - 1,
                )
            )
        return out

    async def stream(
        self,
        symbol: str,
        timeframes: Sequence[str],
    ) -> AsyncIterator[MarketTick]:
        self._ensure_mt5()
        self._closed = False
        while not self._closed:
            for tf in timeframes:
                candles = await self.fetch_historical(symbol, tf, 2)
                if candles:
                    latest = candles[-1]
                    now_ms = wall_clock_ms()
                    yield MarketTick(
                        candle=latest,
                        event_time_ms=now_ms,
                        received_local_ms=now_ms,
                        app_ms=0.1,
                    )
            await asyncio.sleep(self._poll_interval_s)

    async def close(self) -> None:
        self._closed = True
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None
