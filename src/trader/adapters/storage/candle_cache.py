"""Adaptador de caché histórica de velas en SQLite WAL con escritor único en cola."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path

from trader.adapters.storage.writer import SqliteWriter
from trader.domain.models import Candle, MarketType

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS candles (
    market TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    open_time_ms INTEGER NOT NULL,
    close_time_ms INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    is_closed INTEGER NOT NULL,
    PRIMARY KEY (market, symbol, timeframe, open_time_ms)
);
CREATE INDEX IF NOT EXISTS idx_candles_lookup
    ON candles (symbol, timeframe, open_time_ms);
"""


class SqliteCandleCache:
    """Implementa CandleCache sobre SQLite WAL: escritor único en cola + lecturas WAL."""

    def __init__(
        self,
        db_path: Path,
        extra_init_scripts: tuple[str, ...] = (),
    ) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = SqliteWriter(db_path, init_scripts=(_SCHEMA_SQL, *extra_init_scripts))
        self._read_lock = threading.RLock()
        self._read_conn = sqlite3.connect(
            f"file:{self._db_path}?mode=ro",
            uri=True,
            check_same_thread=False,
            timeout=5.0,
        )
        self._read_conn.execute("PRAGMA query_only=ON;")
        self._read_conn.execute("PRAGMA busy_timeout=5000;")

    def flush(self) -> None:
        """Garantiza que todas las escrituras encoladas ya fueron confirmadas en disco."""
        self._writer.flush()

    def _sync_for_read(self) -> None:
        if self._writer.pending_writes > 0:
            self._writer.flush()

    def journal_mode(self) -> str:
        with self._read_lock:
            row = self._read_conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def save_candles(self, candles: Sequence[Candle]) -> int:
        if not candles:
            return 0
        rows = [
            (
                c.market.value,
                c.symbol.upper(),
                c.timeframe,
                c.open_time_ms,
                c.close_time_ms,
                c.open,
                c.high,
                c.low,
                c.close,
                c.volume,
                1 if c.is_closed else 0,
            )
            for c in candles
        ]

        def _write(conn: sqlite3.Connection) -> None:
            conn.executemany(
                """
                INSERT OR REPLACE INTO candles (
                    market, symbol, timeframe, open_time_ms, close_time_ms,
                    open, high, low, close, volume, is_closed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        self._writer.submit(_write)
        return len(rows)

    def load_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 0,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> list[Candle]:
        self._sync_for_read()
        sym = symbol.upper()
        clauses = ["symbol = ?", "timeframe = ?"]
        params: list[object] = [sym, timeframe]
        if start_ms is not None:
            clauses.append("open_time_ms >= ?")
            params.append(start_ms)
        if end_ms is not None:
            clauses.append("open_time_ms <= ?")
            params.append(end_ms)
        where_sql = " AND ".join(clauses)

        with self._read_lock:
            if limit > 0 and start_ms is None and end_ms is None:
                sql = (
                    "SELECT market, symbol, timeframe, open_time_ms, close_time_ms, "
                    "open, high, low, close, volume, is_closed "
                    f"FROM candles WHERE {where_sql} "
                    "ORDER BY open_time_ms DESC LIMIT ?"
                )
                params.append(limit)
                raw_rows = list(reversed(self._read_conn.execute(sql, params).fetchall()))
            else:
                sql = (
                    "SELECT market, symbol, timeframe, open_time_ms, close_time_ms, "
                    "open, high, low, close, volume, is_closed "
                    f"FROM candles WHERE {where_sql} "
                    "ORDER BY open_time_ms ASC"
                )
                if limit > 0:
                    sql += " LIMIT ?"
                    params.append(limit)
                raw_rows = self._read_conn.execute(sql, params).fetchall()

        return [
            Candle(
                market=MarketType(row[0]),
                symbol=str(row[1]),
                timeframe=str(row[2]),
                open_time_ms=int(row[3]),
                close_time_ms=int(row[4]),
                open=float(row[5]),
                high=float(row[6]),
                low=float(row[7]),
                close=float(row[8]),
                volume=float(row[9]),
                is_closed=bool(row[10]),
            )
            for row in raw_rows
        ]

    def candle_bounds(self, symbol: str, timeframe: str) -> tuple[int, int, int] | None:
        self._sync_for_read()
        with self._read_lock:
            row = self._read_conn.execute(
                """
                SELECT MIN(open_time_ms), MAX(open_time_ms), COUNT(*)
                FROM candles
                WHERE symbol = ? AND timeframe = ?
                """,
                (symbol.upper(), timeframe),
            ).fetchone()
        if not row or int(row[2]) == 0:
            return None
        return int(row[0]), int(row[1]), int(row[2])

    def close(self) -> None:
        try:
            self._writer.close()
        finally:
            with self._read_lock:
                self._read_conn.close()

    def __enter__(self) -> SqliteCandleCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
