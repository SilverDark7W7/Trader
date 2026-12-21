"""Puerto de persistencia para histórico de velas, trades y revisiones diarias."""

from __future__ import annotations

from datetime import date
from typing import Protocol

from trader.domain.models import Candle, DailyReview, TradeRecord


class StorageRepository(Protocol):
    def save_candles(self, candles: list[Candle]) -> None:
        """Guarda o actualiza un lote de velas."""
        ...

    def load_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[Candle]:
        """Carga las últimas velas almacenadas para un par y temporalidad."""
        ...

    def save_trade(self, trade: TradeRecord) -> None:
        """Inserta o actualiza una operación en el diario."""
        ...

    def list_trades_by_day(self, day: date) -> list[TradeRecord]:
        """Lista las operaciones correspondientes a una fecha dada."""
        ...

    def save_daily_review(self, review: DailyReview) -> None:
        """Guarda o actualiza la evaluación diaria."""
        ...

    def get_daily_review(self, day: date) -> DailyReview | None:
        """Obtiene la evaluación de una fecha si existe."""
        ...
