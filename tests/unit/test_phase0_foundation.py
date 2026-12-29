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
    "qtawesome",
    "websockets",
    "sqlite3",
    "mss",
    "pynput",
    "orjson",
    "yaml",
    "dotenv",
    "sklearn",
    "lightgbm",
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


def test_centralized_config_only_ast_guard() -> None:
    """Blindaje AST: prohíbe os.environ, os.getenv, dotenv y yaml fuera del cargador central."""
    src_root = Path(__file__).resolve().parents[2] / "src" / "trader"
    allowed_config_paths = {
        (src_root / "config.py").resolve(),
    }
    allowed_config_dir = (src_root / "config").resolve()

    violations: list[str] = []
    for file_path in sorted(src_root.rglob("*.py")):
        resolved = file_path.resolve()
        if resolved in allowed_config_paths or allowed_config_dir in resolved.parents:
            continue
        rel = file_path.relative_to(src_root)
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in {"yaml", "dotenv"} or alias.name.startswith(("yaml.", "dotenv.")):
                        violations.append(f"{rel}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module in {"yaml", "dotenv"} or node.module.startswith(("yaml.", "dotenv.")):
                    violations.append(f"{rel}: from {node.module} import ...")
                for alias in node.names:
                    if alias.name in {"environ", "getenv", "load_dotenv"}:
                        violations.append(f"{rel}: from {node.module} import {alias.name}")
            elif isinstance(node, ast.Attribute):
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id == "os"
                    and node.attr in {"environ", "getenv"}
                ):
                    violations.append(f"{rel}: os.{node.attr}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in {"getenv", "load_dotenv"}:
                    violations.append(f"{rel}: {node.func.id}()")

    assert not violations, f"Configuración dispersa prohibida detectada: {violations}"


def test_load_settings_reads_env_file_and_hides_api_key_in_repr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TWELVEDATA_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('TWELVEDATA_API_KEY="secret-demo-token"\n', encoding="utf-8")

    settings = load_settings(env_path=env_file)
    assert settings.feeds.forex.api_key == "secret-demo-token"
    assert "secret-demo-token" not in repr(settings)

    # La variable de entorno del proceso tiene prioridad sobre .env
    monkeypatch.setenv("TWELVEDATA_API_KEY", "override-env-token")
    settings_override = load_settings(env_path=env_file)
    assert settings_override.feeds.forex.api_key == "override-env-token"
    assert "override-env-token" not in repr(settings_override)


def test_main_entrypoint_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([])
    output = capsys.readouterr().out

    assert code == 0
    assert "Trader v0.1.0" in output
    assert "BTCUSDT" in output
    assert "Fase 7" in output
