"""Puerto de persistencia para histórico de velas, trades, etiquetas y revisiones diarias."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Protocol

from trader.domain.journal.context import LearnedInsight
from trader.domain.models import Candle, DailyReview, TradeRecord


class CandleCache(Protocol):
    def save_candles(self, candles: Sequence[Candle]) -> int:
        """Guarda o actualiza un lote de velas y devuelve cuántas se escribieron."""
        ...

    def load_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 0,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> list[Candle]:
        """Carga velas almacenadas en orden cronológico ascendente."""
        ...

    def candle_bounds(self, symbol: str, timeframe: str) -> tuple[int, int, int] | None:
        """Retorna (min_open_ms, max_open_ms, count) o None si no hay velas."""
        ...


class StorageRepository(CandleCache, Protocol):
    def ensure_error_tags(self, tags: Sequence[str]) -> None:
        """Asegura que las etiquetas de error base existan en el catálogo."""
        ...

    def list_error_tags(self) -> list[str]:
        """Lista todas las etiquetas de error disponibles."""
        ...

    def save_trade(self, trade: TradeRecord) -> None:
        """Inserta o actualiza una operación en el diario junto a sus etiquetas."""
        ...

    def get_trade(self, trade_id: str) -> TradeRecord | None:
        """Recupera una operación por su identificador."""
        ...

    def list_trades_by_day(self, day: date) -> list[TradeRecord]:
        """Lista las operaciones correspondientes a una fecha dada."""
        ...

    def list_trades_range(self, start_day: date, end_day: date) -> list[TradeRecord]:
        """Lista las operaciones dentro del rango inclusivo [start_day, end_day]."""
        ...

    def save_daily_review(self, review: DailyReview) -> None:
        """Guarda o actualiza la evaluación diaria."""
        ...

    def get_daily_review(self, day: date) -> DailyReview | None:
        """Obtiene la evaluación de una fecha si existe."""
        ...

    def save_favorites(self, items: Sequence[tuple[str, str]]) -> None:
        """Persiste la lista ordenada de pares favoritos (symbol, market)."""
        ...

    def load_favorites(self) -> list[tuple[str, str]]:
        """Carga los pares favoritos guardados (symbol, market)."""
        ...

    def save_learned_insights(self, insights: Sequence[LearnedInsight]) -> None:
        """Guarda o actualiza fichas validadas por el Auto-Estudio."""
        ...

    def list_learned_insights(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        strategy_group_id: str | None = None,
        verdict: str | None = None,
    ) -> list[LearnedInsight]:
        """Consulta fichas aprendidas filtradas opcionalmente por activo/temporalidad/grupo."""
        ...

    def list_closed_trades_for_stats(
        self,
        *,
        symbol: str,
        timeframe: str,
        strategy_group_id: str | None = None,
        origins: Sequence[str] = ("manual", "paper"),
    ) -> list[TradeRecord]:
        """Lista operaciones cerradas con MAE/MFE para respaldo estadístico de solo lectura."""
        ...

    def delete_trades_by_origin(self, origin: str) -> int:
        """Elimina únicamente operaciones de un carril específico (ej. 'gym') sin tocar otros."""
        ...
