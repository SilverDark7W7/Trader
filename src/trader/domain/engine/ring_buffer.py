"""Buffer circular de velas en memoria con protección contra duplicados/desorden."""

from __future__ import annotations

from collections import deque
from enum import StrEnum

from trader.domain.models import Candle


class UpdateKind(StrEnum):
    INTRABAR = "intrabar"
    CLOSED = "closed"
    IGNORED = "ignored"


class CandleSeries:
    """Almacena velas cerradas en deque acotado y la vela intravela activa."""

    def __init__(self, symbol: str, timeframe: str, capacity: int = 500) -> None:
        if capacity < 1:
            raise ValueError("capacity debe ser >= 1.")
        self.symbol = symbol.upper()
        self.timeframe = timeframe
        self.closed: deque[Candle] = deque(maxlen=capacity)
        self.current: Candle | None = None

    @property
    def last_closed(self) -> Candle | None:
        return self.closed[-1] if self.closed else None

    def __len__(self) -> int:
        return len(self.closed)

    def update(self, candle: Candle) -> UpdateKind:
        """Inserta o ignora una vela manteniendo orden cronológico estricto."""
        if candle.symbol.upper() != self.symbol or candle.timeframe != self.timeframe:
            raise ValueError(
                f"Vela incompatible ({candle.symbol} {candle.timeframe}) "
                f"para serie ({self.symbol} {self.timeframe})."
            )

        last = self.last_closed
        if last is not None and candle.open_time_ms <= last.open_time_ms:
            return UpdateKind.IGNORED

        if candle.is_closed:
            self.closed.append(candle)
            if self.current is not None and self.current.open_time_ms <= candle.open_time_ms:
                self.current = None
            return UpdateKind.CLOSED

        if self.current is not None and candle.open_time_ms < self.current.open_time_ms:
            return UpdateKind.IGNORED

        self.current = candle
        return UpdateKind.INTRABAR
