"""Puerto para proveedores de datos de mercado (Binance, Forex, Replay)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Protocol

from trader.domain.models import Candle, MarketTick


class MarketFeed(Protocol):
    async def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[Candle]:
        """Descarga velas históricas para precalentar los buffers."""
        ...

    def stream(
        self,
        symbol: str,
        timeframes: Sequence[str],
    ) -> AsyncIterator[MarketTick]:
        """Emite ticks de velas en tiempo real para uno o varios timeframes."""
        ...

    async def sync_clock_offset_ms(self) -> float:
        """Calcula el desfase de reloj (exchange - local) en milisegundos."""
        ...

    def current_clock_offset_ms(self) -> float:
        """Retorna el último desfase de reloj calculado en milisegundos."""
        ...

    async def close(self) -> None:
        """Libera recursos y conexiones abiertas."""
        ...
