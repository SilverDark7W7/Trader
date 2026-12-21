"""Pruebas unitarias de la base hexagonal: config, runtime, dominio y blindaje AST."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from trader.config import load_settings
from trader.domain.events import SignalConfirmed
from trader.domain.models import (
    Candle,
    LatencySnapshot,
    LatencyStatus,
    MarketType,
    Side,
    SignalSnapshot,
    SignalStage,
    classify_latency,
)
from trader.main import main
from trader.runtime import detect_event_loop_name, run_async, select_event_loop_name

FORBIDDEN_CORE_IMPORTS = {
    "PySide6",
    "pyqtgraph",
    "websockets",
    "sqlite3",
    "mss",
    "trader.adapters",
}


def test_load_settings_uses_portable_paths() -> None:
    settings = load_settings()

    assert settings.app.name == "Trader"
    assert settings.markets.default_symbol == "BTCUSDT"
    assert "1m" in settings.markets.timeframes
    assert isinstance(settings.storage.db_path, Path)
    assert isinstance(settings.storage.screenshots_dir, Path)
    assert settings.storage.db_path.name == "trader.db"
    assert settings.latency.ok_ms == 150.0
    assert settings.latency.warn_ms == 400.0
    assert settings.latency.stale_seconds == 3.0
    assert settings.feeds.binance.rest_base_url.startswith("https://")
    assert settings.feeds.binance.ws_base_url.startswith("wss://")
    assert settings.backtest.initial_capital == 10_000.0
    assert settings.backtest.commission_bps == 10.0
    assert settings.backtest.default_days == 90
    assert settings.feeds.forex.provider == "twelvedata"
    assert settings.feeds.forex.default_symbol == "EURUSD"
    assert settings.paper_trading.initial_balance == 10_000.0


def test_runtime_event_loop_selection_and_run_async() -> None:
    assert select_event_loop_name("linux") == "uvloop"
    assert select_event_loop_name("win32") == "winloop"
    detected = detect_event_loop_name()
    assert detected in {"uvloop", "winloop", "asyncio"}

    async def sample() -> int:
        return 42

    assert run_async(sample()) == 42


def test_domain_models_and_events_are_immutable() -> None:
    candle = Candle(
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="5m",
        open_time_ms=1_700_000_000_000,
        close_time_ms=1_700_000_299_999,
        open=94_000.0,
        high=94_300.0,
        low=93_950.0,
        close=94_200.5,
        volume=123.4,
        is_closed=True,
    )
    latency = LatencySnapshot(symbol="BTCUSDT", network_ms=38.0, app_ms=2.0)
    signal = SignalSnapshot(
        symbol="BTCUSDT",
        timeframe="5m",
        stage=SignalStage.CONFIRMED,
        side=Side.BUY,
        confluences=4,
        max_confluences=4,
        price=94_200.5,
        timestamp_ms=1_700_000_299_999,
        indicators={"ema_fast": 94_100.0, "rsi": 58.0},
    )
    event = SignalConfirmed(signal=signal)

    assert latency.total_ms == 40.0
    assert event.signal.side is Side.BUY

    with pytest.raises(FrozenInstanceError):
        candle.close = 95_000.0  # type: ignore[misc]

    with pytest.raises(FrozenInstanceError):
        event.signal = signal  # type: ignore[misc]


@pytest.mark.parametrize(
    ("network_ms", "app_ms", "stale_seconds", "expected"),
    [
        (40.0, 2.0, 0.0, LatencyStatus.OK),
        (147.0, 2.9, 0.0, LatencyStatus.OK),
        (148.0, 2.0, 0.0, LatencyStatus.WARN),
        (395.0, 5.0, 0.0, LatencyStatus.WARN),
        (398.0, 3.0, 0.0, LatencyStatus.CRITICAL),
        (25.0, 1.0, 3.1, LatencyStatus.CRITICAL),
    ],
)
def test_classify_latency_thresholds(
    network_ms: float,
    app_ms: float,
    stale_seconds: float,
    expected: LatencyStatus,
) -> None:
    status = classify_latency(network_ms=network_ms, app_ms=app_ms, stale_seconds=stale_seconds)
    assert status is expected


@pytest.mark.parametrize("layer", ["domain", "application"])
def test_core_layers_have_no_forbidden_imports(layer: str) -> None:
    layer_dir = Path(__file__).resolve().parents[2] / "src" / "trader" / layer
    python_files = sorted(layer_dir.rglob("*.py"))
    assert python_files, f"No se encontraron archivos en src/trader/{layer}/"

    violations: list[str] = []
    for file_path in python_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in FORBIDDEN_CORE_IMPORTS:
                        if alias.name == forbidden or alias.name.startswith(f"{forbidden}."):
                            violations.append(f"{file_path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                for forbidden in FORBIDDEN_CORE_IMPORTS:
                    if node.module == forbidden or node.module.startswith(f"{forbidden}."):
                        violations.append(f"{file_path.name}: from {node.module} import ...")

    assert not violations, f"Imports prohibidos en {layer}/: {violations}"


def test_main_entrypoint_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([])
    output = capsys.readouterr().out

    assert code == 0
    assert "Trader v0.1.0" in output
    assert "BTCUSDT" in output
    assert "Fase 6" in output
