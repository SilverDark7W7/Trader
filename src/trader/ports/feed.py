"""Puerto para proveedores de datos de mercado (Binance, Forex, Replay)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from trader.domain.models import Candle


class MarketFeed(Protocol):
    async def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[Candle]:
        """Descarga velas históricas para precalentar los buffers."""
        ...

    def stream_candles(
        self,
        symbol: str,
        timeframe: str,
    ) -> AsyncIterator[Candle]:
        """Emite actualizaciones de velas en tiempo real."""
        ...

    async def sync_clock_offset_ms(self) -> float:
        """Calcula el desfase de reloj (exchange - local) en milisegundos."""
        ...

    async def close(self) -> None:
        """Libera recursos y conexiones abiertas."""
        ...
