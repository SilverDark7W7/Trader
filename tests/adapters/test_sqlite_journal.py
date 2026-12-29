"""Pruebas de persistencia SQLite WAL del Diario de Trading (reinicio incluido)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.domain.models import DailyReview, DayVerdict, MarketType, Side, TradeRecord


def test_sqlite_journal_persists_trades_tags_screenshots_and_reviews(tmp_path: Path) -> None:
    db_path = tmp_path / "trader.db"
    day1 = date(2026, 12, 20)
    day2 = date(2026, 12, 21)

    t1 = TradeRecord(
        trade_id="trd_001",
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="5m",
        side=Side.BUY,
        origin="signal",
        opened_at=datetime(2026, 12, 21, 14, 0, tzinfo=UTC),
        closed_at=datetime(2026, 12, 21, 14, 20, tzinfo=UTC),
        entry_price=45_000.0,
        stop_loss=44_900.0,
        take_profit=45_200.0,
        exit_price=45_150.0,
        pnl=150.0,
        r_multiple=1.5,
        execution_score=4,
        error_tags=("Entrada tardía",),
        notes="Esperar cierre completo.",
        before_screenshot=tmp_path / "before.png",
        after_screenshot=tmp_path / "after.png",
        indicators_snapshot={"rsi": 58.2, "ema_fast": 44_980.0},
    )
    t_prev = TradeRecord(
        trade_id="trd_000",
        market=MarketType.FOREX,
        symbol="EURUSD",
        timeframe="15m",
        side=Side.SELL,
        origin="manual",
        opened_at=datetime(2026, 12, 20, 10, 0, tzinfo=UTC),
        entry_price=1.0850,
        stop_loss=1.0870,
        take_profit=1.0810,
        error_tags=("FOMO", "Entrada tardía"),
    )
    review = DailyReview(
        review_date=day2,
        total_trades=1,
        win_rate=100.0,
        net_pnl=150.0,
        avg_r=1.5,
        plan_adherence_pct=0.0,
        verdict=DayVerdict.FAIR,
        top_errors=(("Entrada tardía", 1),),
        reflection="Buena salida, entrada algo tarde.",
        improvement_action="Usar alerta PREPARANDO antes del cierre.",
    )

    with SqliteStorageRepository(db_path) as repo:
        assert repo.journal_mode() == "wal"
        repo.ensure_error_tags(["FOMO", "Entrada tardía", "Moví el SL"])
        repo.save_trade(t_prev)
        repo.save_trade(t1)
        repo.save_daily_review(review)

    # Simular reinicio completo de la app reabriendo la base SQLite
    with SqliteStorageRepository(db_path) as reopened:
        assert "FOMO" in reopened.list_error_tags()
        loaded = reopened.get_trade("trd_001")
        assert loaded is not None
        assert loaded.symbol == "BTCUSDT"
        assert loaded.r_multiple == 1.5
        assert loaded.error_tags == ("Entrada tardía",)
        assert loaded.before_screenshot == tmp_path / "before.png"
        assert loaded.after_screenshot == tmp_path / "after.png"
        assert loaded.indicators_snapshot["rsi"] == 58.2

        day_trades = reopened.list_trades_by_day(day2)
        assert [t.trade_id for t in day_trades] == ["trd_001"]

        week_trades = reopened.list_trades_range(day1, day2)
        assert [t.trade_id for t in week_trades] == ["trd_000", "trd_001"]

        saved_review = reopened.get_daily_review(day2)
        assert saved_review == review


def test_sqlite_storage_allows_safe_cross_thread_writes(tmp_path: Path) -> None:
    import threading
    from datetime import UTC, datetime

    from trader.adapters.storage.sqlite import SqliteStorageRepository
    from trader.domain.models import MarketType, Side, TradeRecord

    db_path = tmp_path / "cross_thread.db"
    errors: list[Exception] = []

    with SqliteStorageRepository(db_path) as repo:
        def worker() -> None:
            try:
                repo.save_trade(
                    TradeRecord(
                        trade_id="thr_001",
                        market=MarketType.FOREX,
                        symbol="EURUSD",
                        timeframe="1m",
                        side=Side.SELL,
                        origin="paper",
                        opened_at=datetime.now(UTC),
                        entry_price=1.0666,
                        stop_loss=1.0672,
                        take_profit=1.0654,
                    )
                )
            except Exception as exc:
                errors.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=3.0)
        assert not errors, f"Error de hilo en SQLite: {errors}"
        assert repo.get_trade("thr_001") is not None
