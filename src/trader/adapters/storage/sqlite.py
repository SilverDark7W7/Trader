"""Adaptador SQLite completo en modo WAL con escritor único en cola (cero locks Qt/asyncio)."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

import orjson

from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.domain.journal.context import LearnedInsight
from trader.domain.learning.models import (
    BayesianBucket,
    ModelWeights,
    ShadowTrade,
    TradeAutopsy,
    TuningProposal,
)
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

CREATE TABLE IF NOT EXISTS trade_autopsies (
    trade_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    strategy_group_id TEXT NOT NULL DEFAULT '',
    origin TEXT NOT NULL DEFAULT '',
    cause_code TEXT NOT NULL,
    summary TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_autopsies_lookup
    ON trade_autopsies (symbol, timeframe, created_at);

CREATE TABLE IF NOT EXISTS shadow_trades (
    shadow_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    strategy_group_id TEXT NOT NULL DEFAULT '',
    side TEXT NOT NULL,
    entry_price REAL NOT NULL,
    stop_loss REAL NOT NULL,
    take_profit REAL NOT NULL,
    probability_tp REAL NOT NULL,
    rejection_reason TEXT NOT NULL DEFAULT '',
    opened_at TEXT NOT NULL,
    resolved_at TEXT,
    hit_level TEXT,
    r_multiple REAL,
    regime TEXT NOT NULL DEFAULT '',
    session TEXT NOT NULL DEFAULT '',
    mtf_aligned INTEGER,
    indicators_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_shadow_lookup
    ON shadow_trades (symbol, timeframe, opened_at);

CREATE TABLE IF NOT EXISTS scorer_weights (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    version INTEGER NOT NULL,
    feature_names_json TEXT NOT NULL,
    means_json TEXT NOT NULL,
    stds_json TEXT NOT NULL,
    weights_json TEXT NOT NULL,
    bias REAL NOT NULL,
    train_samples INTEGER NOT NULL,
    oos_samples INTEGER NOT NULL,
    brier_oos REAL NOT NULL,
    expectancy_r_oos REAL NOT NULL,
    trained_at TEXT NOT NULL,
    model_type TEXT NOT NULL DEFAULT 'logistic_l2',
    model_payload_json TEXT NOT NULL DEFAULT '',
    folds_evaluated INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (symbol, timeframe)
);

CREATE TABLE IF NOT EXISTS bayesian_stats (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    strategy_group_id TEXT NOT NULL,
    regime TEXT NOT NULL,
    mtf_aligned TEXT NOT NULL,
    session TEXT NOT NULL,
    wins REAL NOT NULL,
    losses REAL NOT NULL,
    total_r REAL NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, timeframe, strategy_group_id, regime, mtf_aligned, session)
);

CREATE TABLE IF NOT EXISTS tuning_proposals (
    proposal_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    strategy_group_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    rationale TEXT NOT NULL,
    evidence_count INTEGER NOT NULL DEFAULT 0,
    suggested_change_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TEXT NOT NULL,
    decided_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_proposals_lookup
    ON tuning_proposals (symbol, timeframe, status);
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
    ("estimated_fee_usd", "REAL NOT NULL DEFAULT 0.0"),
)

_TRADE_SELECT_COLS = """
    trade_id, market, symbol, timeframe, side, origin,
    opened_at, closed_at, entry_price, stop_loss, take_profit,
    exit_price, pnl, r_multiple, execution_score, notes,
    before_screenshot, after_screenshot, indicators_json,
    strategy_group_id, regime, adx, atr_pct, mtf_trend,
    mtf_aligned, session, hour_utc, has_real_volume,
    mae_atr, mfe_atr, mae_r, mfe_r, estimated_fee_usd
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
            sh_existing = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(shadow_trades)").fetchall()
            }
            if sh_existing and "indicators_json" not in sh_existing:
                conn.execute(
                    "ALTER TABLE shadow_trades ADD COLUMN indicators_json TEXT NOT NULL DEFAULT '{}'"
                )
            sw_existing = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(scorer_weights)").fetchall()
            }
            if sw_existing:
                for col_n, col_d in (
                    ("model_type", "TEXT NOT NULL DEFAULT 'logistic_l2'"),
                    ("model_payload_json", "TEXT NOT NULL DEFAULT ''"),
                    ("folds_evaluated", "INTEGER NOT NULL DEFAULT 1"),
                ):
                    if col_n not in sw_existing:
                        conn.execute(f"ALTER TABLE scorer_weights ADD COLUMN {col_n} {col_d}")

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
            float(trade.estimated_fee_usd),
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
                    mae_atr, mfe_atr, mae_r, mfe_r, estimated_fee_usd
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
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
            estimated_fee_usd=float(row[32]) if len(row) > 32 and row[32] is not None else 0.0,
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

    # --- Fase 4: Persistencia de Membrana Adaptativa (vía SqliteWriter WAL) ---

    def save_trade_autopsy(self, autopsy: TradeAutopsy) -> None:
        metrics_json = orjson.dumps(autopsy.metrics).decode("utf-8")
        params = (
            autopsy.trade_id,
            autopsy.symbol.upper(),
            autopsy.timeframe,
            autopsy.strategy_group_id,
            autopsy.origin,
            autopsy.cause_code,
            autopsy.summary,
            autopsy.severity,
            metrics_json,
            autopsy.created_at.isoformat(),
        )

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO trade_autopsies (
                    trade_id, symbol, timeframe, strategy_group_id, origin,
                    cause_code, summary, severity, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )

        self._writer.submit(_write)

    def list_trade_autopsies(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        limit: int = 200,
    ) -> list[TradeAutopsy]:
        self._sync_for_read()
        clauses: list[str] = []
        params: list[object] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._read_lock:
            rows = self._read_conn.execute(
                f"""
                SELECT trade_id, symbol, timeframe, strategy_group_id, origin,
                       cause_code, summary, severity, metrics_json, created_at
                FROM trade_autopsies
                {where_sql}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        out: list[TradeAutopsy] = []
        for r in rows:
            raw_m = orjson.loads(str(r[8])) if r[8] else {}
            metrics = {str(k): float(v) for k, v in raw_m.items()} if isinstance(raw_m, dict) else {}
            sev = str(r[7])
            out.append(
                TradeAutopsy(
                    trade_id=str(r[0]),
                    symbol=str(r[1]),
                    timeframe=str(r[2]),
                    strategy_group_id=str(r[3]),
                    origin=str(r[4]),
                    cause_code=str(r[5]),
                    summary=str(r[6]),
                    severity=sev if sev in ("info", "warn", "high") else "info",  # type: ignore[arg-type]
                    metrics=metrics,
                    created_at=datetime.fromisoformat(str(r[9])),
                )
            )
        return out

    def save_shadow_trade(self, shadow: ShadowTrade) -> None:
        params = (
            shadow.shadow_id,
            shadow.symbol.upper(),
            shadow.timeframe,
            shadow.strategy_group_id,
            shadow.side.value,
            shadow.entry_price,
            shadow.stop_loss,
            shadow.take_profit,
            shadow.probability_tp,
            shadow.rejection_reason,
            shadow.opened_at.isoformat(),
            shadow.resolved_at.isoformat() if shadow.resolved_at is not None else None,
            shadow.hit_level,
            shadow.r_multiple,
            shadow.regime,
            shadow.session,
            None if shadow.mtf_aligned is None else (1 if shadow.mtf_aligned else 0),
            orjson.dumps(shadow.indicators_snapshot or {}).decode("utf-8"),
        )

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO shadow_trades (
                    shadow_id, symbol, timeframe, strategy_group_id, side,
                    entry_price, stop_loss, take_profit, probability_tp,
                    rejection_reason, opened_at, resolved_at, hit_level,
                    r_multiple, regime, session, mtf_aligned, indicators_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )

        self._writer.submit(_write)

    def list_shadow_trades(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        resolved_only: bool = False,
        limit: int = 200,
    ) -> list[ShadowTrade]:
        self._sync_for_read()
        clauses: list[str] = []
        params: list[object] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        if resolved_only:
            clauses.append("resolved_at IS NOT NULL AND r_multiple IS NOT NULL")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._read_lock:
            rows = self._read_conn.execute(
                f"""
                SELECT shadow_id, symbol, timeframe, strategy_group_id, side,
                       entry_price, stop_loss, take_profit, probability_tp,
                       rejection_reason, opened_at, resolved_at, hit_level,
                       r_multiple, regime, session, mtf_aligned, indicators_json
                FROM shadow_trades
                {where_sql}
                ORDER BY opened_at ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            ShadowTrade(
                shadow_id=str(r[0]),
                symbol=str(r[1]),
                timeframe=str(r[2]),
                strategy_group_id=str(r[3]),
                side=Side(str(r[4])),
                entry_price=float(r[5]),
                stop_loss=float(r[6]),
                take_profit=float(r[7]),
                probability_tp=float(r[8]),
                rejection_reason=str(r[9] or ""),
                opened_at=datetime.fromisoformat(str(r[10])),
                resolved_at=datetime.fromisoformat(str(r[11])) if r[11] else None,
                hit_level=str(r[12]) if r[12] else None,
                r_multiple=float(r[13]) if r[13] is not None else None,
                regime=str(r[14] or ""),
                session=str(r[15] or ""),
                mtf_aligned=None if r[16] is None else bool(int(r[16])),
                indicators_snapshot=orjson.loads(str(r[17])) if r[17] else {},
            )
            for r in rows
        ]

    def save_scorer_weights(self, weights: ModelWeights) -> None:
        payload_json = (
            orjson.dumps(weights.model_payload).decode("utf-8")
            if weights.model_payload
            else ""
        )
        params = (
            weights.symbol.upper(),
            weights.timeframe,
            int(weights.version),
            orjson.dumps(list(weights.feature_names)).decode("utf-8"),
            orjson.dumps(list(weights.means)).decode("utf-8"),
            orjson.dumps(list(weights.stds)).decode("utf-8"),
            orjson.dumps(list(weights.weights)).decode("utf-8"),
            float(weights.bias),
            int(weights.train_samples),
            int(weights.oos_samples),
            float(weights.brier_oos),
            float(weights.expectancy_r_oos),
            weights.trained_at.isoformat(),
            str(weights.model_type or "logistic_l2"),
            payload_json,
            int(weights.folds_evaluated),
        )

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO scorer_weights (
                    symbol, timeframe, version, feature_names_json, means_json,
                    stds_json, weights_json, bias, train_samples, oos_samples,
                    brier_oos, expectancy_r_oos, trained_at,
                    model_type, model_payload_json, folds_evaluated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )

        self._writer.submit(_write)

    def load_scorer_weights(self, symbol: str, timeframe: str) -> ModelWeights | None:
        self._sync_for_read()
        with self._read_lock:
            row = self._read_conn.execute(
                """
                SELECT symbol, timeframe, version, feature_names_json, means_json,
                       stds_json, weights_json, bias, train_samples, oos_samples,
                       brier_oos, expectancy_r_oos, trained_at,
                       model_type, model_payload_json, folds_evaluated
                FROM scorer_weights
                WHERE symbol = ? AND timeframe = ?
                """,
                (symbol.upper(), timeframe),
            ).fetchone()
        if row is None:
            return None
        raw_payload = str(row[14]) if row[14] else ""
        parsed_payload = orjson.loads(raw_payload) if raw_payload else None
        return ModelWeights(
            symbol=str(row[0]),
            timeframe=str(row[1]),
            version=int(row[2]),
            feature_names=tuple(str(x) for x in orjson.loads(str(row[3]))),
            means=tuple(float(x) for x in orjson.loads(str(row[4]))),
            stds=tuple(float(x) for x in orjson.loads(str(row[5]))),
            weights=tuple(float(x) for x in orjson.loads(str(row[6]))),
            bias=float(row[7]),
            train_samples=int(row[8]),
            oos_samples=int(row[9]),
            brier_oos=float(row[10]),
            expectancy_r_oos=float(row[11]),
            trained_at=datetime.fromisoformat(str(row[12])),
            model_type=str(row[13] or "logistic_l2"),
            model_payload=parsed_payload if isinstance(parsed_payload, dict) else None,
            folds_evaluated=int(row[15]) if row[15] is not None else 1,
        )

    def save_bayesian_bucket(self, bucket: BayesianBucket) -> None:
        params = (
            bucket.symbol.upper(),
            bucket.timeframe,
            bucket.strategy_group_id,
            bucket.regime.lower(),
            bucket.mtf_aligned.lower(),
            bucket.session.upper(),
            float(bucket.wins),
            float(bucket.losses),
            float(bucket.total_r),
            bucket.updated_at.isoformat(),
        )

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO bayesian_stats (
                    symbol, timeframe, strategy_group_id, regime, mtf_aligned,
                    session, wins, losses, total_r, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )

        self._writer.submit(_write)

    def clear_bayesian_buckets(self) -> None:
        """Limpia todos los buckets Bayesianos antes de una reconstrucción exacta e idempotente."""

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM bayesian_stats")

        self._writer.submit(_write)

    def list_bayesian_buckets(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> list[BayesianBucket]:
        self._sync_for_read()
        clauses: list[str] = []
        params: list[object] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._read_lock:
            rows = self._read_conn.execute(
                f"""
                SELECT symbol, timeframe, strategy_group_id, regime, mtf_aligned,
                       session, wins, losses, total_r, updated_at
                FROM bayesian_stats
                {where_sql}
                """,
                params,
            ).fetchall()
        return [
            BayesianBucket(
                symbol=str(r[0]),
                timeframe=str(r[1]),
                strategy_group_id=str(r[2]),
                regime=str(r[3]),
                mtf_aligned=str(r[4]),
                session=str(r[5]),
                wins=float(r[6]),
                losses=float(r[7]),
                total_r=float(r[8]),
                updated_at=datetime.fromisoformat(str(r[9])),
            )
            for r in rows
        ]

    def save_tuning_proposal(self, proposal: TuningProposal) -> None:
        change_json = orjson.dumps(proposal.suggested_change).decode("utf-8")
        params = (
            proposal.proposal_id,
            proposal.symbol.upper(),
            proposal.timeframe,
            proposal.strategy_group_id,
            proposal.title,
            proposal.rationale,
            int(proposal.evidence_count),
            change_json,
            proposal.status,
            proposal.created_at.isoformat(),
            proposal.decided_at.isoformat() if proposal.decided_at is not None else None,
        )

        def _write(conn: sqlite3.Connection) -> None:
            # Preservar estado si el usuario ya aprobó o descartó esta propuesta previamente
            existing = conn.execute(
                "SELECT status FROM tuning_proposals WHERE proposal_id = ?",
                (proposal.proposal_id,),
            ).fetchone()
            if existing is not None and str(existing[0]) in ("APPROVED", "DISMISSED") and proposal.status == "PENDING":
                return
            conn.execute(
                """
                INSERT OR REPLACE INTO tuning_proposals (
                    proposal_id, symbol, timeframe, strategy_group_id, title,
                    rationale, evidence_count, suggested_change_json, status,
                    created_at, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )

        self._writer.submit(_write)

    def list_tuning_proposals(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        status: str | None = None,
    ) -> list[TuningProposal]:
        self._sync_for_read()
        clauses: list[str] = []
        params: list[object] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        if status:
            clauses.append("status = ?")
            params.append(status.upper())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._read_lock:
            rows = self._read_conn.execute(
                f"""
                SELECT proposal_id, symbol, timeframe, strategy_group_id, title,
                       rationale, evidence_count, suggested_change_json, status,
                       created_at, decided_at
                FROM tuning_proposals
                {where_sql}
                ORDER BY created_at DESC
                """,
                params,
            ).fetchall()
        out: list[TuningProposal] = []
        for r in rows:
            raw_c = orjson.loads(str(r[7])) if r[7] else {}
            change = dict(raw_c) if isinstance(raw_c, dict) else {}
            st = str(r[8])
            out.append(
                TuningProposal(
                    proposal_id=str(r[0]),
                    symbol=str(r[1]),
                    timeframe=str(r[2]),
                    strategy_group_id=str(r[3]),
                    title=str(r[4]),
                    rationale=str(r[5]),
                    evidence_count=int(r[6]),
                    suggested_change=change,
                    status=st if st in ("PENDING", "APPROVED", "DISMISSED") else "PENDING",  # type: ignore[arg-type]
                    created_at=datetime.fromisoformat(str(r[9])),
                    decided_at=datetime.fromisoformat(str(r[10])) if r[10] else None,
                )
            )
        return out

    def update_tuning_proposal_status(self, proposal_id: str, status: str) -> None:
        from datetime import UTC

        now_iso = datetime.now(tz=UTC).isoformat()

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE tuning_proposals SET status = ?, decided_at = ? WHERE proposal_id = ?",
                (status.upper(), now_iso, proposal_id),
            )

        self._writer.submit(_write)

    def reset_learning_for_pair(self, symbol: str, timeframe: str) -> int:
        """Reinicia pesos, stats Bayesianos y propuestas pendientes del par sin borrar el Diario."""
        sym = symbol.upper()
        count_holder: list[int] = [0]

        def _write(conn: sqlite3.Connection) -> None:
            total = 0
            for sql, args in (
                ("DELETE FROM scorer_weights WHERE symbol = ? AND timeframe = ?", (sym, timeframe)),
                ("DELETE FROM bayesian_stats WHERE symbol = ? AND timeframe = ?", (sym, timeframe)),
                ("DELETE FROM tuning_proposals WHERE symbol = ? AND timeframe = ? AND status = 'PENDING'", (sym, timeframe)),
            ):
                cur = conn.execute(sql, args)
                total += max(0, int(cur.rowcount or 0))
            count_holder[0] = total

        self._writer.execute_sync(_write)
        return count_holder[0]
