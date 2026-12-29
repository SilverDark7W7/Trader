"""Casos de uso de backtesting: sincronización de caché histórica y comparación."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from trader.domain.backtest.models import BacktestConfig, BacktestResult
from trader.domain.backtest.simulator import run_backtest, run_group_backtest
from trader.domain.engine.rules import EngineParams
from trader.domain.models import Candle
from trader.ports.storage import CandleCache


class HistoricalRangeFetcher(Protocol):
    async def fetch_historical_range(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
        *,
        on_progress: Callable[[int], None] | None = None,
    ) -> list[Candle]:
        """Descarga velas cerradas paginadas en el rango [start_ms, end_ms]."""
        ...


async def sync_historical_cache(
    cache: CandleCache,
    fetcher: HistoricalRangeFetcher,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
    interval_ms: int,
    *,
    on_progress: Callable[[int], None] | None = None,
) -> tuple[int, int]:
    """Rellena en SQLite los tramos faltantes de [start_ms, end_ms] y devuelve (bajadas, total)."""
    sym = symbol.upper()
    bounds = cache.candle_bounds(sym, timeframe)
    downloaded = 0

    ranges_to_fetch: list[tuple[int, int]] = []
    if bounds is None:
        ranges_to_fetch.append((start_ms, end_ms))
    else:
        min_cached, max_cached, _ = bounds
        # Si hay hueco al principio (> 2 velas)
        if start_ms + interval_ms * 2 < min_cached:
            ranges_to_fetch.append((start_ms, min_cached - interval_ms))
        # Si hay hueco al final (> 2 velas)
        if max_cached + interval_ms * 2 < end_ms:
            ranges_to_fetch.append((max_cached + interval_ms, end_ms))

    for seg_start, seg_end in ranges_to_fetch:
        if seg_end < seg_start:
            continue
        candles = await fetcher.fetch_historical_range(
            sym,
            timeframe,
            seg_start,
            seg_end,
            on_progress=on_progress,
        )
        if candles:
            downloaded += cache.save_candles(candles)

    total_in_range = len(cache.load_candles(sym, timeframe, start_ms=start_ms, end_ms=end_ms))
    return downloaded, total_in_range


def compare_variants(
    candles: Sequence[Candle],
    variants: Sequence[tuple[str, EngineParams]],
    config: BacktestConfig,
) -> list[tuple[str, BacktestResult]]:
    """Ejecuta el mismo simulador sobre múltiples variantes de parámetros."""
    return [(name, run_backtest(candles, params, config)) for name, params in variants]


def compare_groups(
    candles: Sequence[Candle],
    group_ids: Sequence[str],
    engine_params: EngineParams,
    config: BacktestConfig,
) -> list[tuple[str, BacktestResult]]:
    """Compara múltiples grupos/playbooks usando IndicatorHub + StrategyComposer sin look-ahead."""
    return [
        (gid, run_group_backtest(candles, gid, engine_params, config))
        for gid in group_ids
    ]
