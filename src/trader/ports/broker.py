"""Puerto de dominio para consultar especificaciones de instrumentos del broker (sin I/O)."""

from __future__ import annotations

from typing import Protocol

from trader.domain.models import MarketType
from trader.domain.trading.broker_rules import InstrumentSpec


class InstrumentSpecProvider(Protocol):
    """Provee tick_size, step_size, min_qty y min_notional en O(1) desde caché en memoria."""

    def get_spec(
        self,
        symbol: str,
        market: MarketType,
        *,
        profile: str = "crypto_futures",
        reference_price: float = 0.0,
        min_notional_override: float | None = None,
    ) -> InstrumentSpec: ...
