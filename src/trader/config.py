"""Carga de configuración portable (Linux y Windows) usando pathlib.Path."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def default_project_root() -> Path:
    """Retorna la raíz del proyecto partiendo de src/trader/config.py."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class AppConfig:
    name: str
    mode: str


@dataclass(frozen=True, slots=True)
class MarketsConfig:
    default_market: str
    default_symbol: str
    watchlist: tuple[str, ...]
    timeframes: tuple[str, ...]
    history_candles: int


@dataclass(frozen=True, slots=True)
class LatencyConfig:
    ok_ms: float
    warn_ms: float
    stale_seconds: float


@dataclass(frozen=True, slots=True)
class EngineConfig:
    ema_fast: int
    ema_slow: int
    rsi_period: int
    atr_period: int
    volume_period: int
    volume_multiplier: float
    rsi_buy_min: float
    rsi_buy_max: float
    rsi_sell_min: float
    rsi_sell_max: float
    cooldown_candles: int
    min_confluences_preparing: int
    min_confluences_confirmed: int
    atr_stop_multiplier: float
    atr_target_multiplier: float


@dataclass(frozen=True, slots=True)
class JournalConfig:
    default_error_tags: tuple[str, ...]
    anti_tilt_consecutive_losses: int


@dataclass(frozen=True, slots=True)
class StorageConfig:
    data_dir: Path
    db_path: Path
    screenshots_dir: Path
    logs_dir: Path
    signals_log_path: Path


@dataclass(frozen=True, slots=True)
class BinanceFeedConfig:
    rest_base_url: str
    ws_base_url: str
    backoff_base_seconds: float
    backoff_max_seconds: float


@dataclass(frozen=True, slots=True)
class ForexFeedConfig:
    provider: str
    default_symbol: str
    watchlist: tuple[str, ...]
    rest_base_url: str
    ws_base_url: str
    api_key: str = field(default="", repr=False)


@dataclass(frozen=True, slots=True)
class FeedsConfig:
    stale_check_interval_seconds: float
    binance: BinanceFeedConfig
    forex: ForexFeedConfig


@dataclass(frozen=True, slots=True)
class PaperTradingConfig:
    initial_balance: float
    risk_per_trade_pct: float
    auto_execute_signals: bool


@dataclass(frozen=True, slots=True)
class BacktestSettings:
    initial_capital: float
    risk_per_trade_pct: float
    commission_bps: float
    spread_bps: float
    max_hold_candles: int
    close_on_opposite_signal: bool
    warmup_candles: int
    default_days: int


@dataclass(frozen=True, slots=True)
class Settings:
    project_root: Path
    config_path: Path
    app: AppConfig
    markets: MarketsConfig
    latency: LatencyConfig
    engine: EngineConfig
    journal: JournalConfig
    storage: StorageConfig
    feeds: FeedsConfig
    backtest: BacktestSettings
    paper_trading: PaperTradingConfig


def _require_section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    section = raw.get(key)
    if not isinstance(section, dict):
        raise ValueError(f"Falta la sección obligatoria '{key}' en la configuración.")
    return section


def _parse_env_file(env_path: Path) -> dict[str, str]:
    """Lee pares CLAVE=VALOR desde un archivo .env local sin dependencias externas."""
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def _resolve_env_value(key: str, env_file_values: dict[str, str]) -> str:
    """Prioriza variable de entorno del proceso y cae al archivo .env cargado."""
    from_os = os.environ.get(key, "").strip()
    if from_os:
        return from_os
    return env_file_values.get(key, "").strip()


def load_settings(
    config_path: Path | None = None,
    *,
    env_path: Path | None = None,
) -> Settings:
    """Única fuente de verdad: carga .env y config/settings.yaml con rutas portables."""
    root = default_project_root()
    resolved_config = (config_path or root / "config" / "settings.yaml").resolve()
    resolved_env = (env_path or root / ".env").resolve()
    env_values = _parse_env_file(resolved_env)

    raw = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Formato YAML inválido en {resolved_config}")

    app_raw = _require_section(raw, "app")
    markets_raw = _require_section(raw, "markets")
    latency_raw = _require_section(raw, "latency")
    engine_raw = _require_section(raw, "engine")
    journal_raw = _require_section(raw, "journal")
    storage_raw = _require_section(raw, "storage")
    feeds_raw = _require_section(raw, "feeds")
    binance_raw = _require_section(feeds_raw, "binance")
    forex_raw = _require_section(feeds_raw, "forex")
    backtest_raw = _require_section(raw, "backtest")
    paper_raw = _require_section(raw, "paper_trading")

    data_dir_value = Path(str(storage_raw["data_dir"]))
    data_dir = data_dir_value if data_dir_value.is_absolute() else root / data_dir_value
    db_path = data_dir / str(storage_raw["db_filename"])
    screenshots_dir = data_dir / str(storage_raw["screenshots_dirname"])
    logs_dir = data_dir / str(storage_raw["logs_dirname"])
    signals_log_path = logs_dir / str(storage_raw["signals_log_filename"])

    return Settings(
        project_root=root,
        config_path=resolved_config,
        app=AppConfig(
            name=str(app_raw["name"]),
            mode=str(app_raw["mode"]),
        ),
        markets=MarketsConfig(
            default_market=str(markets_raw["default_market"]),
            default_symbol=str(markets_raw["default_symbol"]),
            watchlist=tuple(str(item) for item in markets_raw["watchlist"]),
            timeframes=tuple(str(item) for item in markets_raw["timeframes"]),
            history_candles=int(markets_raw["history_candles"]),
        ),
        latency=LatencyConfig(
            ok_ms=float(latency_raw["ok_ms"]),
            warn_ms=float(latency_raw["warn_ms"]),
            stale_seconds=float(latency_raw["stale_seconds"]),
        ),
        engine=EngineConfig(
            ema_fast=int(engine_raw["ema_fast"]),
            ema_slow=int(engine_raw["ema_slow"]),
            rsi_period=int(engine_raw["rsi_period"]),
            atr_period=int(engine_raw["atr_period"]),
            volume_period=int(engine_raw["volume_period"]),
            volume_multiplier=float(engine_raw["volume_multiplier"]),
            rsi_buy_min=float(engine_raw["rsi_buy_min"]),
            rsi_buy_max=float(engine_raw["rsi_buy_max"]),
            rsi_sell_min=float(engine_raw["rsi_sell_min"]),
            rsi_sell_max=float(engine_raw["rsi_sell_max"]),
            cooldown_candles=int(engine_raw["cooldown_candles"]),
            min_confluences_preparing=int(engine_raw["min_confluences_preparing"]),
            min_confluences_confirmed=int(engine_raw["min_confluences_confirmed"]),
            atr_stop_multiplier=float(engine_raw["atr_stop_multiplier"]),
            atr_target_multiplier=float(engine_raw["atr_target_multiplier"]),
        ),
        journal=JournalConfig(
            default_error_tags=tuple(str(item) for item in journal_raw["default_error_tags"]),
            anti_tilt_consecutive_losses=int(journal_raw["anti_tilt_consecutive_losses"]),
        ),
        storage=StorageConfig(
            data_dir=data_dir,
            db_path=db_path,
            screenshots_dir=screenshots_dir,
            logs_dir=logs_dir,
            signals_log_path=signals_log_path,
        ),
        feeds=FeedsConfig(
            stale_check_interval_seconds=float(feeds_raw["stale_check_interval_seconds"]),
            binance=BinanceFeedConfig(
                rest_base_url=str(binance_raw["rest_base_url"]),
                ws_base_url=str(binance_raw["ws_base_url"]),
                backoff_base_seconds=float(binance_raw["backoff_base_seconds"]),
                backoff_max_seconds=float(binance_raw["backoff_max_seconds"]),
            ),
            forex=ForexFeedConfig(
                provider=str(forex_raw["provider"]),
                default_symbol=str(forex_raw["default_symbol"]),
                watchlist=tuple(str(item) for item in forex_raw["watchlist"]),
                rest_base_url=str(forex_raw["rest_base_url"]),
                ws_base_url=str(forex_raw["ws_base_url"]),
                api_key=_resolve_env_value("TWELVEDATA_API_KEY", env_values),
            ),
        ),
        backtest=BacktestSettings(
            initial_capital=float(backtest_raw["initial_capital"]),
            risk_per_trade_pct=float(backtest_raw["risk_per_trade_pct"]),
            commission_bps=float(backtest_raw["commission_bps"]),
            spread_bps=float(backtest_raw["spread_bps"]),
            max_hold_candles=int(backtest_raw["max_hold_candles"]),
            close_on_opposite_signal=bool(backtest_raw["close_on_opposite_signal"]),
            warmup_candles=int(backtest_raw["warmup_candles"]),
            default_days=int(backtest_raw["default_days"]),
        ),
        paper_trading=PaperTradingConfig(
            initial_balance=float(paper_raw["initial_balance"]),
            risk_per_trade_pct=float(paper_raw["risk_per_trade_pct"]),
            auto_execute_signals=bool(paper_raw["auto_execute_signals"]),
        ),
    )
