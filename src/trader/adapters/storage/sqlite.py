"""Adaptador SQLite completo en modo WAL con escritor único en cola (cero locks Qt/asyncio)."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

import orjson

from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.domain.journal.context import LearnedInsight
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

CREATE TABLE IF NOT EXISTS learned_insights (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    strategy_group_id TEXT NOT NULL,
    session TEXT NOT NULL DEFAULT 'ALL',
    regime TEXT NOT NULL DEFAULT 'ALL',
    verdict TEXT NOT NULL,
    study_trades INTEGER NOT NULL DEFAULT 0,
    oos_trades INTEGER NOT NULL DEFAULT 0,
    win_rate_oos REAL NOT NULL DEFAULT 0.0,
    profit_factor_oos REAL NOT NULL DEFAULT 0.0,
    expectancy_r_oos REAL NOT NULL DEFAULT 0.0,
    bayesian_r REAL NOT NULL DEFAULT 0.0,
    max_dd_oos REAL NOT NULL DEFAULT 0.0,
    mae_p75_atr REAL NOT NULL DEFAULT 0.0,
    mfe_p65_atr REAL NOT NULL DEFAULT 0.0,
    recommended_sl_atr REAL NOT NULL DEFAULT 1.5,
    recommended_rr REAL NOT NULL DEFAULT 2.0,
    updated_at TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (symbol, timeframe, strategy_group_id, session, regime)
);

CREATE INDEX IF NOT EXISTS idx_learned_insights_lookup
    ON learned_insights (symbol, timeframe, verdict);
"""

_TRADE_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("strategy_group_id", "TEXT NOT NULL DEFAULT ''"),
    ("regime", "TEXT NOT NULL DEFAULT ''"),
    ("adx", "REAL"),
    ("atr_pct", "REAL"),
    ("mtf_trend", "TEXT NOT NULL DEFAULT ''"),
    ("mtf_aligned", "INTEGER"),
    ("session", "TEXT NOT NULL DEFAULT ''"),
    ("hour_utc", "INTEGER"),
    ("has_real_volume", "INTEGER NOT NULL DEFAULT 1"),
    ("mae_atr", "REAL"),
    ("mfe_atr", "REAL"),
    ("mae_r", "REAL"),
    ("mfe_r", "REAL"),
)

_TRADE_SELECT_COLS = """
    trade_id, market, symbol, timeframe, side, origin,
    opened_at, closed_at, entry_price, stop_loss, take_profit,
    exit_price, pnl, r_multiple, execution_score, notes,
    before_screenshot, after_screenshot, indicators_json,
    strategy_group_id, regime, adx, atr_pct, mtf_trend,
    mtf_aligned, session, hour_utc, has_real_volume,
    mae_atr, mfe_atr, mae_r, mfe_r
"""


class SqliteStorageRepository(SqliteCandleCache):
    """Implementa StorageRepository completo sobre SQLite WAL con SqliteWriter único."""

    def __init__(self, db_path: Path) -> None:
        super().__init__(db_path, extra_init_scripts=(_JOURNAL_SCHEMA_SQL,))
        self._ensure_phase3_migrations()

    def _ensure_phase3_migrations(self) -> None:
        """Migración idempotente de columnas Fase 3 sin tocar ni perder datos previos."""

        def _migrate(conn: sqlite3.Connection) -> None:
            existing = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(trades)").fetchall()
            }
            for col_name, col_def in _TRADE_MIGRATION_COLUMNS:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE trades ADD COLUMN {col_name} {col_def}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_origin_sym "
                "ON trades (origin, symbol, timeframe)"
            )

        self._writer.execute_sync(_migrate)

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
            trade.strategy_group_id,
            trade.regime,
            trade.adx,
            trade.atr_pct,
            trade.mtf_trend,
            None if trade.mtf_aligned is None else (1 if trade.mtf_aligned else 0),
            trade.session,
            trade.hour_utc,
            1 if trade.has_real_volume else 0,
            trade.mae_atr,
            trade.mfe_atr,
            trade.mae_r,
            trade.mfe_r,
        )

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO trades (
                    trade_id, market, symbol, timeframe, side, origin,
                    opened_at, closed_at, entry_price, stop_loss, take_profit,
                    exit_price, pnl, r_multiple, execution_score, notes,
                    before_screenshot, after_screenshot, indicators_json,
                    strategy_group_id, regime, adx, atr_pct, mtf_trend,
                    mtf_aligned, session, hour_utc, has_real_volume,
                    mae_atr, mfe_atr, mae_r, mfe_r
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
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
            strategy_group_id=str(row[19] or ""),
            regime=str(row[20] or ""),
            adx=float(row[21]) if row[21] is not None else None,
            atr_pct=float(row[22]) if row[22] is not None else None,
            mtf_trend=str(row[23] or ""),
            mtf_aligned=None if row[24] is None else bool(int(row[24])),
            session=str(row[25] or ""),
            hour_utc=int(row[26]) if row[26] is not None else None,
            has_real_volume=bool(int(row[27])) if row[27] is not None else True,
            mae_atr=float(row[28]) if row[28] is not None else None,
            mfe_atr=float(row[29]) if row[29] is not None else None,
            mae_r=float(row[30]) if row[30] is not None else None,
            mfe_r=float(row[31]) if row[31] is not None else None,
        )

    def get_trade(self, trade_id: str) -> TradeRecord | None:
        self._sync_for_read()
        with self._read_lock:
            row = self._read_conn.execute(
                f"SELECT {_TRADE_SELECT_COLS} FROM trades WHERE trade_id = ?",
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
                f"SELECT {_TRADE_SELECT_COLS} FROM trades "
                "WHERE opened_at >= ? AND opened_at <= ? "
                "ORDER BY opened_at ASC",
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

    def save_learned_insights(self, insights: Sequence[LearnedInsight]) -> None:
        if not insights:
            return
        rows = [
            (
                ins.symbol.upper(),
                ins.timeframe,
                ins.strategy_group_id,
                ins.session,
                ins.regime,
                ins.verdict,
                int(ins.study_trades),
                int(ins.oos_trades),
                float(ins.win_rate_oos),
                float(ins.profit_factor_oos),
                float(ins.expectancy_r_oos),
                float(ins.bayesian_r),
                float(ins.max_dd_oos),
                float(ins.mae_p75_atr),
                float(ins.mfe_p65_atr),
                float(ins.recommended_sl_atr),
                float(ins.recommended_rr),
                ins.updated_at.isoformat(),
                ins.summary,
            )
            for ins in insights
        ]

        def _write(conn: sqlite3.Connection) -> None:
            conn.executemany(
                """
                INSERT OR REPLACE INTO learned_insights (
                    symbol, timeframe, strategy_group_id, session, regime,
                    verdict, study_trades, oos_trades, win_rate_oos,
                    profit_factor_oos, expectancy_r_oos, bayesian_r,
                    max_dd_oos, mae_p75_atr, mfe_p65_atr,
                    recommended_sl_atr, recommended_rr, updated_at, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        self._writer.submit(_write)

    def list_learned_insights(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        strategy_group_id: str | None = None,
        verdict: str | None = None,
    ) -> list[LearnedInsight]:
        self._sync_for_read()
        clauses: list[str] = []
        params: list[object] = []
        if symbol is not None:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe is not None:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        if strategy_group_id is not None:
            clauses.append("strategy_group_id = ?")
            params.append(strategy_group_id)
        if verdict is not None:
            clauses.append("verdict = ?")
            params.append(verdict)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._read_lock:
            rows = self._read_conn.execute(
                f"""
                SELECT symbol, timeframe, strategy_group_id, session, regime,
                       verdict, study_trades, oos_trades, win_rate_oos,
                       profit_factor_oos, expectancy_r_oos, bayesian_r,
                       max_dd_oos, mae_p75_atr, mfe_p65_atr,
                       recommended_sl_atr, recommended_rr, updated_at, summary
                FROM learned_insights
                {where_sql}
                ORDER BY bayesian_r DESC, oos_trades DESC
                """,
                params,
            ).fetchall()
        return [
            LearnedInsight(
                symbol=str(r[0]),
                timeframe=str(r[1]),
                strategy_group_id=str(r[2]),
                session=str(r[3]),
                regime=str(r[4]),
                verdict=str(r[5]),
                study_trades=int(r[6]),
                oos_trades=int(r[7]),
                win_rate_oos=float(r[8]),
                profit_factor_oos=float(r[9]),
                expectancy_r_oos=float(r[10]),
                bayesian_r=float(r[11]),
                max_dd_oos=float(r[12]),
                mae_p75_atr=float(r[13]),
                mfe_p65_atr=float(r[14]),
                recommended_sl_atr=float(r[15]),
                recommended_rr=float(r[16]),
                updated_at=datetime.fromisoformat(str(r[17])),
                summary=str(r[18] or ""),
            )
            for r in rows
        ]

    def list_closed_trades_for_stats(
        self,
        *,
        symbol: str,
        timeframe: str,
        strategy_group_id: str | None = None,
        origins: Sequence[str] = ("manual", "paper"),
    ) -> list[TradeRecord]:
        self._sync_for_read()
        clauses = ["symbol = ?", "timeframe = ?", "closed_at IS NOT NULL"]
        params: list[object] = [symbol.upper(), timeframe]
        if strategy_group_id:
            clauses.append("(strategy_group_id = ? OR strategy_group_id = '')")
            params.append(strategy_group_id)
        if origins:
            placeholders = ",".join("?" for _ in origins)
            clauses.append(f"origin IN ({placeholders})")
            params.extend(origins)
        where_sql = " AND ".join(clauses)
        with self._read_lock:
            rows = self._read_conn.execute(
                f"SELECT {_TRADE_SELECT_COLS} FROM trades WHERE {where_sql} ORDER BY opened_at ASC",
                params,
            ).fetchall()
            return [self._row_to_trade_locked(r) for r in rows]

    def delete_trades_by_origin(self, origin: str) -> int:
        """Borra únicamente operaciones del carril exacto indicado (ej. 'gym') vía SqliteWriter."""
        target = origin.strip().lower()
        if not target:
            return 0
        deleted_holder: list[int] = [0]

        def _write(conn: sqlite3.Connection) -> None:
            cur = conn.execute("DELETE FROM trades WHERE LOWER(origin) = ?", (target,))
            deleted_holder[0] = max(0, int(cur.rowcount or 0))

        self._writer.execute_sync(_write)
        return deleted_holder[0]
