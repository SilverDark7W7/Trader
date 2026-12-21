"""Pruebas de flujo completo de JournalService (registrar -> cerrar -> auditar -> evaluar -> Anti-Tilt)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.journal_service import JournalService
from trader.domain.events import AntiTiltAlert, TradeClosed, TradeRecorded
from trader.domain.models import DayVerdict, MarketType, Side


def test_journal_service_full_flow_and_anti_tilt(tmp_path: Path) -> None:
    events: list[object] = []
    db_path = tmp_path / "journal.db"

    with SqliteStorageRepository(db_path) as repo:
        service = JournalService(
            repo=repo,
            publish=events.append,
            default_error_tags=["FOMO", "Entrada tardía", "Moví el SL"],
            anti_tilt_consecutive_losses=2,
        )
        day_dt = datetime(2026, 12, 21, 15, 0, tzinfo=UTC)

        t1 = service.open_trade(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="5m",
            side=Side.BUY,
            entry_price=45_000.0,
            stop_loss=44_900.0,
            take_profit=45_200.0,
            opened_at=day_dt,
            before_screenshot=tmp_path / "b1.png",
        )
        closed1 = service.close_trade(
            t1.trade_id,
            exit_price=44_900.0,
            risk_amount=100.0,
            after_screenshot=tmp_path / "a1.png",
        )
        assert closed1.r_multiple == -1.0
        service.audit_trade(
            t1.trade_id,
            execution_score=3,
            error_tags=["FOMO"],
            notes="Entré sin esperar cierre.",
        )

        # Segunda pérdida seguida -> dispara AntiTiltAlert (limit=2)
        t2 = service.open_trade(
            market=MarketType.CRYPTO,
            symbol="ETHUSDT",
            timeframe="5m",
            side=Side.SELL,
            entry_price=3_000.0,
            stop_loss=3_020.0,
            take_profit=2_960.0,
            opened_at=datetime(2026, 12, 21, 16, 0, tzinfo=UTC),
        )
        service.close_trade(t2.trade_id, exit_price=3_020.0, risk_amount=100.0)

        review = service.evaluate_day(
            day_dt.date(),
            reflection="Día con FOMO en primera entrada.",
            improvement_action="Respetar cierre de vela.",
        )
        assert review.total_trades == 2
        assert review.verdict in {DayVerdict.FAIR, DayVerdict.BAD}
        assert service.weekly_error_ranking(day_dt.date()) == (("FOMO", 1),)

    assert len([e for e in events if isinstance(e, TradeRecorded)]) == 2
    assert len([e for e in events if isinstance(e, TradeClosed)]) == 2
    assert len([e for e in events if isinstance(e, AntiTiltAlert)]) >= 1
