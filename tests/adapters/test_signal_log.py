"""Pruebas del adaptador JsonlSignalLogger usando tmp_path."""

from __future__ import annotations

from pathlib import Path

import orjson

from trader.adapters.storage.signal_log import JsonlSignalLogger
from trader.domain.events import (
    SignalCleared,
    SignalConfirmed,
    SignalEvaluated,
    SignalPreparing,
)
from trader.domain.models import Side, SignalSnapshot, SignalStage


def _snap(stage: SignalStage) -> SignalSnapshot:
    return SignalSnapshot(
        symbol="BTCUSDT",
        timeframe="1m",
        stage=stage,
        side=Side.BUY,
        confluences=3 if stage is SignalStage.PREPARING else 4,
        max_confluences=4,
        price=45_000.0,
        timestamp_ms=1_700_000_000_000,
        indicators={"rsi": 58.0},
        reason="EMA20>EMA50",
        app_ms=0.05,
    )


def test_jsonl_signal_logger_writes_events_and_ignores_others(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "logs" / "signals.jsonl"
    logger = JsonlSignalLogger(log_path, clock_ms=lambda: 1_700_000_000_500)

    logger(SignalPreparing(signal=_snap(SignalStage.PREPARING)))
    logger(SignalConfirmed(signal=_snap(SignalStage.CONFIRMED)))
    logger(SignalCleared("BTCUSDT", "1m", 1_700_000_060_000, "confluencias insuficientes"))
    # Estos deben ignorarse
    logger(SignalEvaluated(signal=_snap(SignalStage.CONFIRMED)))
    logger("other")

    assert log_path.exists()
    lines = log_path.read_bytes().strip().splitlines()
    assert len(lines) == 3

    parsed = [orjson.loads(line) for line in lines]
    assert [p["type"] for p in parsed] == ["SignalPreparing", "SignalConfirmed", "SignalCleared"]
    expected_keys = {
        "type",
        "symbol",
        "timeframe",
        "stage",
        "side",
        "confluences",
        "price",
        "timestamp_ms",
        "indicators",
        "reason",
        "app_ms",
        "logged_at_ms",
    }
    for row in parsed:
        assert expected_keys.issubset(row.keys())
        assert row["logged_at_ms"] == 1_700_000_000_500
