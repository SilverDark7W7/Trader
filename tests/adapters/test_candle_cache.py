"""Pruebas del adaptador SqliteCandleCache (modo WAL, deduplicación y rangos)."""

from __future__ import annotations

from pathlib import Path

from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.domain.models import Candle, MarketType


def _candle(open_ms: int, close: float, symbol: str = "BTCUSDT", tf: str = "15m") -> Candle:
    return Candle(
        market=MarketType.CRYPTO,
        symbol=symbol,
        timeframe=tf,
        open_time_ms=open_ms,
        close_time_ms=open_ms + 899_999,
        open=close - 1.0,
        high=close + 2.0,
        low=close - 2.0,
        close=close,
        volume=15.0,
        is_closed=True,
    )


def test_sqlite_candle_cache_wal_dedup_ranges_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "trader.db"

    with SqliteCandleCache(db_path) as cache:
        assert cache.journal_mode() == "wal"
        assert cache.candle_bounds("BTCUSDT", "15m") is None

        batch = [_candle(1_000 + i * 900_000, 100.0 + i) for i in range(5)]
        assert cache.save_candles(batch) == 5
        # Duplicado con precio actualizado debe reemplazar sin duplicar filas
        assert cache.save_candles([_candle(1_000 + 2 * 900_000, 999.0)]) == 1

        bounds = cache.candle_bounds("BTCUSDT", "15m")
        assert bounds == (1_000, 1_000 + 4 * 900_000, 5)

        loaded = cache.load_candles("btcusdt", "15m")
        assert len(loaded) == 5
        assert [c.open_time_ms for c in loaded] == sorted(c.open_time_ms for c in loaded)
        assert loaded[2].close == 999.0

        # Últimas 2 en orden ascendente
        latest = cache.load_candles("BTCUSDT", "15m", limit=2)
        assert [c.open_time_ms for c in latest] == [
            1_000 + 3 * 900_000,
            1_000 + 4 * 900_000,
        ]

        # Rango acotado
        ranged = cache.load_candles(
            "BTCUSDT",
            "15m",
            start_ms=1_000 + 1 * 900_000,
            end_ms=1_000 + 3 * 900_000,
        )
        assert len(ranged) == 3

    # Reabrir confirma persistencia en disco
    with SqliteCandleCache(db_path) as reopened:
        assert reopened.candle_bounds("BTCUSDT", "15m") == (1_000, 1_000 + 4 * 900_000, 5)
