"""Pruebas de concurrencia: SqliteWriter en cola + PaperTrader fuera de Qt."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

from trader.adapters.bus.memory import InMemoryEventBus
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.journal_service import JournalService
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.domain.events import (
    CandleUpdated,
    PaperPositionUpdated,
    PaperTradeClosed,
    SignalConfirmed,
)
from trader.domain.models import (
    Candle,
    MarketType,
    Side,
    SignalSnapshot,
    SignalStage,
    TradeRecord,
)


def test_sqlite_writer_queue_handles_concurrent_threads_and_flushes_cleanly(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_writer.db"
    errors: list[BaseException] = []

    with SqliteStorageRepository(db_path) as repo:
        def writer_worker(worker_id: int) -> None:
            try:
                for i in range(15):
                    repo.save_trade(
                        TradeRecord(
                            trade_id=f"w{worker_id}_{i}",
                            market=MarketType.CRYPTO,
                            symbol="BTCUSDT",
                            timeframe="5m",
                            side=Side.BUY,
                            origin="paper",
                            opened_at=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
                            entry_price=50_000.0 + i,
                            stop_loss=49_800.0,
                            take_profit=50_400.0,
                        )
                    )
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=writer_worker, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert not errors, f"Errores concurrentes en SqliteWriter: {errors}"
        repo.flush()
        saved = repo.list_trades_by_day(datetime(2026, 12, 28, tzinfo=UTC).date())
        assert len(saved) == 60

    # Reabrir y verificar persistencia completa tras close()
    with SqliteStorageRepository(db_path) as reopened:
        persisted = reopened.list_trades_by_day(datetime(2026, 12, 28, tzinfo=UTC).date())
        assert len(persisted) == 60


def test_paper_trader_runs_on_bus_thread_and_emits_domain_events(tmp_path: Path) -> None:
    db_path = tmp_path / "paper_bus.db"
    bus = InMemoryEventBus()
    paper_events: list[object] = []
    bus.subscribe(PaperPositionUpdated, paper_events.append)
    bus.subscribe(PaperTradeClosed, paper_events.append)

    with SqliteStorageRepository(db_path) as repo:
        journal = JournalService(repo=repo, publish=bus.publish)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=10_000.0, risk_per_trade_pct=1.0),
            market=MarketType.FOREX,
            publish=bus.publish,
        )
        bus.subscribe(object, paper.handle)

        # Publicar señal confirmada y vela de Take Profit desde un hilo de datos separado
        def data_thread_sim() -> None:
            sig = SignalSnapshot(
                symbol="EURUSD",
                timeframe="5m",
                stage=SignalStage.CONFIRMED,
                side=Side.BUY,
                confluences=4,
                max_confluences=4,
                price=1.0800,
                timestamp_ms=1_700_000_300_000,
                indicators={"stop_suggest": 1.0790, "target_suggest": 1.0820},
            )
            bus.publish(SignalConfirmed(signal=sig))
            tp_candle = Candle(
                market=MarketType.FOREX,
                symbol="EURUSD",
                timeframe="5m",
                open_time_ms=1_700_000_300_000,
                close_time_ms=1_700_000_599_999,
                open=1.0800,
                high=1.0825,
                low=1.0798,
                close=1.0822,
                volume=1.0,
                is_closed=True,
            )
            bus.publish(CandleUpdated(candle=tp_candle, received_at_ms=1_700_000_600_000))

        t = threading.Thread(target=data_thread_sim)
        t.start()
        t.join(timeout=5.0)

        assert any(isinstance(e, PaperPositionUpdated) for e in paper_events)
        assert any(isinstance(e, PaperTradeClosed) for e in paper_events)
        assert paper.balance > 10_000.0
