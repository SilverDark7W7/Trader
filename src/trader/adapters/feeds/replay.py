"""Adaptador MarketFeed de Replay histórico sobre velas cacheadas."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from trader.domain.models import Candle, MarketTick


class ReplayFeed:
    """Reproduce velas históricas cumpliendo el puerto MarketFeed."""

    def __init__(self, candles: Sequence[Candle]) -> None:
        self._candles = list(candles)
        self._warmup_used: dict[tuple[str, str], int] = {}
        self._closed = False

    def _filtered(self, symbol: str, timeframe: str) -> list[Candle]:
        sym = symbol.upper()
        return [
            c
            for c in self._candles
            if c.symbol.upper() == sym and c.timeframe == timeframe
        ]

    async def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[Candle]:
        rows = self._filtered(symbol, timeframe)
        count = min(max(0, limit), len(rows))
        self._warmup_used[(symbol.upper(), timeframe)] = count
        return rows[:count]

    async def stream(
        self,
        symbol: str,
        timeframes: Sequence[str],
    ) -> AsyncIterator[MarketTick]:
        self._closed = False
        sym = symbol.upper()
        tf_set = set(timeframes)

        remaining: list[Candle] = []
        for tf in tf_set:
            rows = self._filtered(sym, tf)
            start_idx = self._warmup_used.get((sym, tf), 0)
            remaining.extend(rows[start_idx:])

        remaining.sort(key=lambda c: (c.close_time_ms, c.open_time_ms))
        for candle in remaining:
            if self._closed:
                return
            yield MarketTick(
                candle=candle,
                event_time_ms=candle.close_time_ms,
                received_local_ms=candle.close_time_ms,
                app_ms=0.0,
            )

    async def sync_clock_offset_ms(self) -> float:
        return 0.0

    def current_clock_offset_ms(self) -> float:
        return 0.0

    async def close(self) -> None:
        self._closed = True
