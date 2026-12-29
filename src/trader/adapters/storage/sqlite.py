"""Adaptador SQLite completo en modo WAL con escritor único en cola (cero locks Qt/asyncio)."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

import orjson

from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.domain.models import DailyReview, DayVerdict, MarketType, Side, TradeRecord

_JOURNAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS error_tags (
    name TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    market TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    side TEXT NOT NULL,
    origin TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    entry_price REAL NOT NULL,
    stop_loss REAL NOT NULL,
    take_profit REAL NOT NULL,
    exit_price REAL,
    pnl REAL,
    r_multiple REAL,
    execution_score INTEGER,
    notes TEXT NOT NULL DEFAULT '',
    before_screenshot TEXT,
    after_screenshot TEXT,
    indicators_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_trades_opened_at ON trades (opened_at);

CREATE TABLE IF NOT EXISTS trade_error_tags (
    trade_id TEXT NOT NULL,
    tag_name TEXT NOT NULL,
    PRIMARY KEY (trade_id, tag_name),
    FOREIGN KEY (trade_id) REFERENCES trades(trade_id) ON DELETE CASCADE,
    FOREIGN KEY (tag_name) REFERENCES error_tags(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS daily_reviews (
    review_date TEXT PRIMARY KEY,
    total_trades INTEGER NOT NULL,
    win_rate REAL NOT NULL,
    net_pnl REAL NOT NULL,
    avg_r REAL NOT NULL,
    plan_adherence_pct REAL NOT NULL,
    verdict TEXT NOT NULL,
    top_errors_json TEXT NOT NULL DEFAULT '[]',
    reflection TEXT NOT NULL DEFAULT '',
    improvement_action TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS favorites (
    symbol TEXT PRIMARY KEY,
    market TEXT NOT NULL,
    position INTEGER NOT NULL
);
"""


class SqliteStorageRepository(SqliteCandleCache):
    """Implementa StorageRepository completo sobre SQLite WAL con SqliteWriter único."""

    def __init__(self, db_path: Path) -> None:
        super().__init__(db_path, extra_init_scripts=(_JOURNAL_SCHEMA_SQL,))

    def ensure_error_tags(self, tags: Sequence[str]) -> None:
        cleaned = [(t.strip(),) for t in tags if t.strip()]
        if not cleaned:
            return

        def _write(conn: sqlite3.Connection) -> None:
            conn.executemany(
                "INSERT OR IGNORE INTO error_tags (name) VALUES (?)",
                cleaned,
            )

        self._writer.submit(_write)

    def list_error_tags(self) -> list[str]:
        self._sync_for_read()
        with self._read_lock:
            rows = self._read_conn.execute(
                "SELECT name FROM error_tags ORDER BY name ASC"
            ).fetchall()
        return [str(r[0]) for r in rows]

    def save_trade(self, trade: TradeRecord) -> None:
        indicators_json = orjson.dumps(trade.indicators_snapshot).decode("utf-8")
        cleaned_tags = [t.strip() for t in trade.error_tags if t.strip()]
        params = (
            trade.trade_id,
            trade.market.value,
            trade.symbol.upper(),
            trade.timeframe,
            trade.side.value,
            trade.origin,
            trade.opened_at.isoformat(),
            trade.closed_at.isoformat() if trade.closed_at is not None else None,
            trade.entry_price,
            trade.stop_loss,
            trade.take_profit,
            trade.exit_price,
            trade.pnl,
            trade.r_multiple,
            trade.execution_score,
            trade.notes,
            str(trade.before_screenshot) if trade.before_screenshot is not None else None,
            str(trade.after_screenshot) if trade.after_screenshot is not None else None,
            indicators_json,
        )

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO trades (
                    trade_id, market, symbol, timeframe, side, origin,
                    opened_at, closed_at, entry_price, stop_loss, take_profit,
                    exit_price, pnl, r_multiple, execution_score, notes,
                    before_screenshot, after_screenshot, indicators_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
            conn.execute(
                "DELETE FROM trade_error_tags WHERE trade_id = ?",
                (trade.trade_id,),
            )
            if cleaned_tags:
                conn.executemany(
                    "INSERT OR IGNORE INTO error_tags (name) VALUES (?)",
                    [(t,) for t in cleaned_tags],
                )
                conn.executemany(
                    "INSERT OR IGNORE INTO trade_error_tags (trade_id, tag_name) VALUES (?, ?)",
                    [(trade.trade_id, t) for t in cleaned_tags],
                )

        self._writer.submit(_write)

    def _tags_for_trade_locked(self, trade_id: str) -> tuple[str, ...]:
        rows = self._read_conn.execute(
            "SELECT tag_name FROM trade_error_tags WHERE trade_id = ? ORDER BY tag_name ASC",
            (trade_id,),
        ).fetchall()
        return tuple(str(r[0]) for r in rows)

    def _row_to_trade_locked(self, row: tuple[object, ...]) -> TradeRecord:
        trade_id = str(row[0])
        raw_ind = orjson.loads(str(row[18])) if row[18] else {}
        indicators = {str(k): float(v) for k, v in raw_ind.items()} if isinstance(raw_ind, dict) else {}
        return TradeRecord(
            trade_id=trade_id,
            market=MarketType(str(row[1])),
            symbol=str(row[2]),
            timeframe=str(row[3]),
            side=Side(str(row[4])),
            origin=str(row[5]),
            opened_at=datetime.fromisoformat(str(row[6])),
            closed_at=datetime.fromisoformat(str(row[7])) if row[7] else None,
            entry_price=float(row[8]),
            stop_loss=float(row[9]),
            take_profit=float(row[10]),
            exit_price=float(row[11]) if row[11] is not None else None,
            pnl=float(row[12]) if row[12] is not None else None,
            r_multiple=float(row[13]) if row[13] is not None else None,
            execution_score=int(row[14]) if row[14] is not None else None,
            notes=str(row[15] or ""),
            before_screenshot=Path(str(row[16])) if row[16] else None,
            after_screenshot=Path(str(row[17])) if row[17] else None,
            error_tags=self._tags_for_trade_locked(trade_id),
            indicators_snapshot=indicators,
        )

    def get_trade(self, trade_id: str) -> TradeRecord | None:
        self._sync_for_read()
        with self._read_lock:
            row = self._read_conn.execute(
                """
                SELECT trade_id, market, symbol, timeframe, side, origin,
                       opened_at, closed_at, entry_price, stop_loss, take_profit,
                       exit_price, pnl, r_multiple, execution_score, notes,
                       before_screenshot, after_screenshot, indicators_json
                FROM trades
                WHERE trade_id = ?
                """,
                (trade_id,),
            ).fetchone()
            return self._row_to_trade_locked(row) if row is not None else None

    def list_trades_by_day(self, day: date) -> list[TradeRecord]:
        return self.list_trades_range(day, day)

    def list_trades_range(self, start_day: date, end_day: date) -> list[TradeRecord]:
        self._sync_for_read()
        start_prefix = start_day.isoformat()
        end_prefix = f"{end_day.isoformat()}T99:99:99"
        with self._read_lock:
            rows = self._read_conn.execute(
                """
                SELECT trade_id, market, symbol, timeframe, side, origin,
                       opened_at, closed_at, entry_price, stop_loss, take_profit,
                       exit_price, pnl, r_multiple, execution_score, notes,
                       before_screenshot, after_screenshot, indicators_json
                FROM trades
                WHERE opened_at >= ? AND opened_at <= ?
                ORDER BY opened_at ASC
                """,
                (start_prefix, end_prefix),
            ).fetchall()
            return [self._row_to_trade_locked(r) for r in rows]

    def save_daily_review(self, review: DailyReview) -> None:
        top_errors_json = orjson.dumps([[k, v] for k, v in review.top_errors]).decode("utf-8")
        params = (
            review.review_date.isoformat(),
            review.total_trades,
            review.win_rate,
            review.net_pnl,
            review.avg_r,
            review.plan_adherence_pct,
            review.verdict.value,
            top_errors_json,
            review.reflection,
            review.improvement_action,
        )

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO daily_reviews (
                    review_date, total_trades, win_rate, net_pnl, avg_r,
                    plan_adherence_pct, verdict, top_errors_json,
                    reflection, improvement_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )

        self._writer.submit(_write)

    def get_daily_review(self, day: date) -> DailyReview | None:
        self._sync_for_read()
        with self._read_lock:
            row = self._read_conn.execute(
                """
                SELECT review_date, total_trades, win_rate, net_pnl, avg_r,
                       plan_adherence_pct, verdict, top_errors_json,
                       reflection, improvement_action
                FROM daily_reviews
                WHERE review_date = ?
                """,
                (day.isoformat(),),
            ).fetchone()
        if row is None:
            return None
        raw_errors = orjson.loads(str(row[7])) if row[7] else []
        top_errors = tuple((str(pair[0]), int(pair[1])) for pair in raw_errors)
        return DailyReview(
            review_date=date.fromisoformat(str(row[0])),
            total_trades=int(row[1]),
            win_rate=float(row[2]),
            net_pnl=float(row[3]),
            avg_r=float(row[4]),
            plan_adherence_pct=float(row[5]),
            verdict=DayVerdict(str(row[6])),
            top_errors=top_errors,
            reflection=str(row[8] or ""),
            improvement_action=str(row[9] or ""),
        )

    def save_favorites(self, items: Sequence[tuple[str, str]]) -> None:
        rows = [(sym.upper(), mkt.lower(), idx) for idx, (sym, mkt) in enumerate(items)]

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM favorites")
            if rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO favorites (symbol, market, position) VALUES (?, ?, ?)",
                    rows,
                )

        self._writer.submit(_write)

    def load_favorites(self) -> list[tuple[str, str]]:
        self._sync_for_read()
        with self._read_lock:
            rows = self._read_conn.execute(
                "SELECT symbol, market FROM favorites ORDER BY position ASC"
            ).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]
