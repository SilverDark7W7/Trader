"""Pruebas de PaperTrader alternando Cripto (BTCUSDT) y Forex (EURUSD) en el mismo diario."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.journal_service import JournalService
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.domain.events import CandleUpdated, SignalConfirmed
from trader.domain.models import (
    Candle,
    MarketType,
    Side,
    SignalSnapshot,
    SignalStage,
)


def _signal(symbol: str, price: float, sl: float, tp: float, side: Side) -> SignalConfirmed:
    return SignalConfirmed(
        signal=SignalSnapshot(
            symbol=symbol,
            timeframe="5m",
            stage=SignalStage.CONFIRMED,
            side=side,
            confluences=4,
            max_confluences=4,
            price=price,
            timestamp_ms=1_700_000_000_000,
            indicators={"stop_suggest": sl, "target_suggest": tp, "rsi": 58.0},
            reason="4/4 confluencias",
        )
    )


def _candle(market: MarketType, symbol: str, high: float, low: float, close: float) -> CandleUpdated:
    return CandleUpdated(
        candle=Candle(
            market=market,
            symbol=symbol,
            timeframe="5m",
            open_time_ms=1_700_000_300_000,
            close_time_ms=1_700_000_599_999,
            open=close,
            high=high,
            low=low,
            close=close,
            volume=10.0,
            is_closed=True,
        ),
        received_at_ms=1_700_000_600_000,
    )


def test_paper_trader_alternates_crypto_and_forex_in_same_journal(tmp_path: Path) -> None:
    db_path = tmp_path / "paper.db"
    with SqliteStorageRepository(db_path) as repo:
        journal = JournalService(repo=repo, default_error_tags=["FOMO"])
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=10_000.0, risk_per_trade_pct=1.0),
            market=MarketType.CRYPTO,
        )

        # 1. Operación Cripto BTCUSDT ganadora (+2R -> +$200)
        paper.handle(_signal("BTCUSDT", price=45_000.0, sl=44_900.0, tp=45_200.0, side=Side.BUY))
        assert "BTCUSDT" in paper.open_positions
        paper.handle(_candle(MarketType.CRYPTO, "BTCUSDT", high=45_250.0, low=44_980.0, close=45_210.0))
        assert "BTCUSDT" not in paper.open_positions
        assert paper.balance == pytest.approx(10_200.0)

        # 2. Alternar a Forex EURUSD sin cambiar dominio ni diario (-1R -> -$102)
        paper.market = MarketType.FOREX
        paper.handle(_signal("EURUSD", price=1.0850, sl=1.0870, tp=1.0810, side=Side.SELL))
        assert "EURUSD" in paper.open_positions
        paper.handle(_candle(MarketType.FOREX, "EURUSD", high=1.0875, low=1.0840, close=1.0872))
        assert "EURUSD" not in paper.open_positions
        assert paper.balance == pytest.approx(10_200.0 - 102.0)

        today = datetime.now(tz=UTC).date()
        trades = journal.list_day_trades(today)
        assert len(trades) == 2
        assert {(t.market, t.symbol) for t in trades} == {
            (MarketType.CRYPTO, "BTCUSDT"),
            (MarketType.FOREX, "EURUSD"),
        }
