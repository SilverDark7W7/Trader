"""Puerto abstracto de lectura sin bloqueo para contexto de Futuros de Cripto."""

from __future__ import annotations

from typing import Protocol

from trader.domain.models import FuturesContextSnapshot


class FuturesContextPort(Protocol):
    """Lectura O(1) en memoria de Funding Rate, Open Interest y Taker Flow (0 red en hot path)."""

    def get_cached_context(self, symbol: str) -> FuturesContextSnapshot | None:
        """Devuelve la última lectura cacheada para `symbol`, o None si no aplica/no disponible."""
        ...

    def track_symbol(self, symbol: str) -> None:
        """Registra el símbolo para refresco periódico en segundo plano."""
        ...
