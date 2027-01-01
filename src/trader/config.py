"""Carga de configuración portable (Linux y Windows) usando pathlib.Path."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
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
    ui_preferences_path: Path


@dataclass(frozen=True, slots=True)
class StrategyGuideConfig:
    filter_step: str
    zone_step: str
    trigger_step: str
    where_to_use: str
    where_to_avoid: str
    risk_management: str
    reading_tip: str


@dataclass(frozen=True, slots=True)
class StrategyMemberConfig:
    id: str
    role: str


@dataclass(frozen=True, slots=True)
class StrategyGroupConfig:
    id: str
    name: str
    tier: str
    mode: str
    target_regimes: tuple[str, ...]
    ideal_markets: tuple[str, ...]
    min_timeframe: str
    ideal_timeframes: tuple[str, ...]
    requires_real_volume: bool
    volume_fallback_for_forex: bool
    required_indicators: tuple[str, ...]
    overlays: tuple[str, ...]
    members: tuple[StrategyMemberConfig, ...]
    guide: StrategyGuideConfig


@dataclass(frozen=True, slots=True)
class StrategiesCatalog:
    version: int
    default_group: str
    groups: tuple[StrategyGroupConfig, ...]

    def get(self, group_id: str) -> StrategyGroupConfig | None:
        for g in self.groups:
            if g.id == group_id:
                return g
        return None

    def core_groups(self) -> tuple[StrategyGroupConfig, ...]:
        return tuple(g for g in self.groups if g.tier == "core")


@dataclass(frozen=True, slots=True)
class UiPreferences:
    """Preferencias visuales y de interfaz persistidas localmente sin tocar settings.yaml."""

    font_size: int = 14
    icon_size: int = 18
    sidebar_visible: bool = True
    visible_bars: int = 90
    show_grid: bool = True
    show_levels: bool = True
    default_timeframe: str = "5m"
    show_overlay_on_start: bool = True
    overlay_opacity: float = 0.96
    ghost_opacity: float = 0.68
    sound_enabled: bool = True
    active_group_crypto: str = "impulso_rapido"
    active_group_forex: str = "impulso_rapido"
    suggest_regime_switch: bool = True
    show_experimental_groups: bool = False
    default_rr_risk: float = 1.0
    default_rr_reward: float = 2.0
    default_sl_atr_mult: float = 1.5
    auto_close_manual_sl_tp: bool = True
    lock_sl_widening: bool = False
    auto_min_probability: float = 0.40
    auto_max_consecutive_losses: int = 3
    auto_allow_playbook_switch: bool = True
    auto_playbook_confirm_candles: int = 2
    auto_allow_asset_rotation: bool = True
    auto_asset_idle_candles: int = 4
    auto_asset_pool: str = "all"
    max_auto_open_positions: int = 2
    auto_max_same_side_positions: int = 2
    auto_sl_cooldown_candles: int = 3
    auto_max_friction_r: float = 0.35
    auto_block_counter_mtf_trending: bool = True
    auto_futures_context_enabled: bool = True
    auto_block_extreme_funding_crowding: bool = True
    auto_dynamic_risk_enabled: bool = True
    auto_min_dynamic_risk_pct: float = 1.0
    auto_max_dynamic_risk_pct: float = 2.5
    auto_max_total_open_risk_pct: float = 4.0
    learning_time_decay_enabled: bool = True
    learning_half_life_days: float = 45.0
    learning_min_sample_weight: float = 0.15
    learning_gbdt_min_samples: int = 200
    recalibrate_every_n_trades: int = 25
    paper_initial_balance: float = 10_000.0
    paper_current_balance: float | None = None
    paper_risk_per_trade_pct: float = 2.0
    paper_broker_profile: str = "crypto_futures"
    paper_max_leverage: float = 5.0
    paper_allow_short: bool = True
    paper_min_notional_usd: float = 5.0
    paper_min_sl_pct: float = 0.15
    paper_fee_bps_per_side: float = 5.0
    paper_spread_bps: float = 2.0
    paper_auto_breakeven_enabled: bool = True
    paper_auto_breakeven_trigger_r: float = 1.2
    paper_auto_trailing_enabled: bool = False
    paper_auto_trailing_trigger_r: float = 1.5
    paper_auto_trailing_atr_mult: float = 1.0
    chartist_assistant_enabled: bool = True
    chartist_assistant_allow_execution: bool = True
    run_in_background_on_close: bool = True

    def effective_paper_balance(self) -> float:
        """Balance Paper real a restaurar al abrir la app (conserva ganancias/pérdidas acumuladas)."""
        if self.paper_current_balance is not None:
            return max(0.0, float(self.paper_current_balance))
        return max(10.0, float(self.paper_initial_balance))

    def active_group_for(self, market_value: str) -> str:
        return (
            self.active_group_forex
            if market_value.lower() == "forex"
            else self.active_group_crypto
        )

    def with_group_for(self, market_value: str, group_id: str) -> UiPreferences:
        from dataclasses import replace

        if market_value.lower() == "forex":
            return replace(self, active_group_forex=group_id)
        return replace(self, active_group_crypto=group_id)

    def with_sl_tp_prefs(
        self,
        *,
        rr_risk: float,
        rr_reward: float,
        sl_atr_mult: float,
        auto_close_manual_sl_tp: bool,
        lock_sl_widening: bool | None = None,
    ) -> UiPreferences:
        from dataclasses import replace

        return replace(
            self,
            default_rr_risk=rr_risk,
            default_rr_reward=rr_reward,
            default_sl_atr_mult=sl_atr_mult,
            auto_close_manual_sl_tp=auto_close_manual_sl_tp,
            lock_sl_widening=(
                self.lock_sl_widening if lock_sl_widening is None else bool(lock_sl_widening)
            ),
        ).normalized()

    def normalized(self) -> UiPreferences:
        return UiPreferences(
            font_size=max(11, min(22, int(self.font_size))),
            icon_size=max(14, min(26, int(self.icon_size))),
            sidebar_visible=bool(self.sidebar_visible),
            visible_bars=max(30, min(200, int(self.visible_bars))),
            show_grid=bool(self.show_grid),
            show_levels=bool(self.show_levels),
            default_timeframe=str(self.default_timeframe or "5m"),
            show_overlay_on_start=bool(self.show_overlay_on_start),
            overlay_opacity=max(0.70, min(1.0, float(self.overlay_opacity))),
            ghost_opacity=max(0.35, min(0.85, float(self.ghost_opacity))),
            sound_enabled=bool(self.sound_enabled),
            active_group_crypto=str(self.active_group_crypto or "impulso_rapido"),
            active_group_forex=str(self.active_group_forex or "impulso_rapido"),
            suggest_regime_switch=bool(self.suggest_regime_switch),
            show_experimental_groups=bool(self.show_experimental_groups),
            default_rr_risk=max(0.1, min(10.0, float(self.default_rr_risk))),
            default_rr_reward=max(0.1, min(20.0, float(self.default_rr_reward))),
            default_sl_atr_mult=max(0.2, min(10.0, float(self.default_sl_atr_mult))),
            auto_close_manual_sl_tp=bool(self.auto_close_manual_sl_tp),
            lock_sl_widening=bool(self.lock_sl_widening),
            auto_min_probability=max(0.35, min(0.85, float(self.auto_min_probability))),
            auto_max_consecutive_losses=max(1, min(10, int(self.auto_max_consecutive_losses))),
            auto_allow_playbook_switch=bool(self.auto_allow_playbook_switch),
            auto_playbook_confirm_candles=max(1, min(5, int(self.auto_playbook_confirm_candles))),
            auto_allow_asset_rotation=bool(self.auto_allow_asset_rotation),
            auto_asset_idle_candles=max(2, min(20, int(self.auto_asset_idle_candles))),
            auto_asset_pool=(
                self.auto_asset_pool
                if self.auto_asset_pool in ("all", "group_a", "group_b")
                else "all"
            ),
            max_auto_open_positions=max(1, min(10, int(self.max_auto_open_positions))),
            auto_max_same_side_positions=max(1, min(10, int(self.auto_max_same_side_positions))),
            auto_sl_cooldown_candles=max(0, min(20, int(self.auto_sl_cooldown_candles))),
            auto_max_friction_r=max(0.05, min(1.0, float(self.auto_max_friction_r))),
            auto_block_counter_mtf_trending=bool(self.auto_block_counter_mtf_trending),
            auto_futures_context_enabled=bool(self.auto_futures_context_enabled),
            auto_block_extreme_funding_crowding=bool(self.auto_block_extreme_funding_crowding),
            auto_dynamic_risk_enabled=bool(self.auto_dynamic_risk_enabled),
            auto_min_dynamic_risk_pct=max(0.25, min(2.0, float(self.auto_min_dynamic_risk_pct))),
            auto_max_dynamic_risk_pct=max(1.0, min(3.5, float(self.auto_max_dynamic_risk_pct))),
            auto_max_total_open_risk_pct=max(1.0, min(6.0, float(self.auto_max_total_open_risk_pct))),
            learning_time_decay_enabled=bool(self.learning_time_decay_enabled),
            learning_half_life_days=max(7.0, min(180.0, float(self.learning_half_life_days))),
            learning_min_sample_weight=max(0.05, min(0.50, float(self.learning_min_sample_weight))),
            learning_gbdt_min_samples=max(100, min(500, int(self.learning_gbdt_min_samples))),
            recalibrate_every_n_trades=max(5, min(200, int(self.recalibrate_every_n_trades))),
            paper_initial_balance=max(10.0, min(10_000_000.0, float(self.paper_initial_balance))),
            paper_current_balance=(
                None
                if self.paper_current_balance is None
                else round(max(0.0, min(10_000_000.0, float(self.paper_current_balance))), 4)
            ),
            paper_risk_per_trade_pct=max(0.1, min(25.0, float(self.paper_risk_per_trade_pct))),
            paper_broker_profile=(
                self.paper_broker_profile
                if self.paper_broker_profile in ("crypto_futures_1x", "crypto_futures", "crypto_spot", "forex_cfd", "custom")
                else "custom"
            ),
            paper_max_leverage=max(1.0, min(100.0, float(self.paper_max_leverage))),
            paper_allow_short=bool(self.paper_allow_short),
            paper_min_notional_usd=max(1.0, min(1_000.0, float(self.paper_min_notional_usd))),
            paper_min_sl_pct=max(0.02, min(5.0, float(self.paper_min_sl_pct))),
            paper_fee_bps_per_side=max(0.0, min(50.0, float(self.paper_fee_bps_per_side))),
            paper_spread_bps=max(0.0, min(30.0, float(self.paper_spread_bps))),
            paper_auto_breakeven_enabled=bool(self.paper_auto_breakeven_enabled),
            paper_auto_breakeven_trigger_r=max(0.75, min(2.0, float(self.paper_auto_breakeven_trigger_r))),
            paper_auto_trailing_enabled=bool(self.paper_auto_trailing_enabled),
            paper_auto_trailing_trigger_r=max(1.0, min(3.0, float(self.paper_auto_trailing_trigger_r))),
            paper_auto_trailing_atr_mult=max(0.5, min(2.5, float(self.paper_auto_trailing_atr_mult))),
            chartist_assistant_enabled=bool(self.chartist_assistant_enabled),
            chartist_assistant_allow_execution=bool(self.chartist_assistant_allow_execution),
            run_in_background_on_close=bool(self.run_in_background_on_close),
        )


def mask_secret(secret: str) -> str:
    """Enmascara una clave API para mostrar diagnóstico sin exponerla completa."""
    clean = secret.strip()
    if not clean:
        return "No configurada (modo gratuito Yahoo)"
    if len(clean) <= 8:
        return "••••" + clean[-2:]
    return f"{clean[:4]}••••{clean[-4:]}"


def load_ui_preferences(path: Path) -> UiPreferences:
    """Carga preferencias de UI desde JSON; devuelve valores por defecto si no existe."""
    if not path.exists():
        return UiPreferences()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return UiPreferences()
        defaults = UiPreferences()
        return UiPreferences(
            font_size=int(raw.get("font_size", defaults.font_size)),
            icon_size=int(raw.get("icon_size", defaults.icon_size)),
            sidebar_visible=bool(raw.get("sidebar_visible", defaults.sidebar_visible)),
            visible_bars=int(raw.get("visible_bars", defaults.visible_bars)),
            show_grid=bool(raw.get("show_grid", defaults.show_grid)),
            show_levels=bool(raw.get("show_levels", defaults.show_levels)),
            default_timeframe=str(raw.get("default_timeframe", defaults.default_timeframe)),
            show_overlay_on_start=bool(
                raw.get("show_overlay_on_start", defaults.show_overlay_on_start)
            ),
            overlay_opacity=float(raw.get("overlay_opacity", defaults.overlay_opacity)),
            ghost_opacity=float(raw.get("ghost_opacity", defaults.ghost_opacity)),
            sound_enabled=bool(raw.get("sound_enabled", defaults.sound_enabled)),
            active_group_crypto=str(
                raw.get("active_group_crypto", defaults.active_group_crypto)
            ),
            active_group_forex=str(
                raw.get("active_group_forex", defaults.active_group_forex)
            ),
            suggest_regime_switch=bool(
                raw.get("suggest_regime_switch", defaults.suggest_regime_switch)
            ),
            show_experimental_groups=bool(
                raw.get("show_experimental_groups", defaults.show_experimental_groups)
            ),
            default_rr_risk=float(raw.get("default_rr_risk", defaults.default_rr_risk)),
            default_rr_reward=float(raw.get("default_rr_reward", defaults.default_rr_reward)),
            default_sl_atr_mult=float(
                raw.get("default_sl_atr_mult", defaults.default_sl_atr_mult)
            ),
            auto_close_manual_sl_tp=bool(
                raw.get("auto_close_manual_sl_tp", defaults.auto_close_manual_sl_tp)
            ),
            lock_sl_widening=bool(
                raw.get("lock_sl_widening", defaults.lock_sl_widening)
            ),
            auto_min_probability=float(
                raw.get("auto_min_probability", defaults.auto_min_probability)
            ),
            auto_max_consecutive_losses=int(
                raw.get(
                    "auto_max_consecutive_losses",
                    defaults.auto_max_consecutive_losses,
                )
            ),
            auto_allow_playbook_switch=bool(
                raw.get(
                    "auto_allow_playbook_switch",
                    defaults.auto_allow_playbook_switch,
                )
            ),
            auto_playbook_confirm_candles=int(
                raw.get(
                    "auto_playbook_confirm_candles",
                    defaults.auto_playbook_confirm_candles,
                )
            ),
            auto_allow_asset_rotation=bool(
                raw.get(
                    "auto_allow_asset_rotation",
                    defaults.auto_allow_asset_rotation,
                )
            ),
            auto_asset_idle_candles=int(
                raw.get(
                    "auto_asset_idle_candles",
                    defaults.auto_asset_idle_candles,
                )
            ),
            auto_asset_pool=str(raw.get("auto_asset_pool", defaults.auto_asset_pool)),
            max_auto_open_positions=int(
                raw.get(
                    "max_auto_open_positions",
                    defaults.max_auto_open_positions,
                )
            ),
            auto_max_same_side_positions=int(
                raw.get(
                    "auto_max_same_side_positions",
                    defaults.auto_max_same_side_positions,
                )
            ),
            auto_sl_cooldown_candles=int(
                raw.get(
                    "auto_sl_cooldown_candles",
                    defaults.auto_sl_cooldown_candles,
                )
            ),
            auto_max_friction_r=float(
                raw.get(
                    "auto_max_friction_r",
                    defaults.auto_max_friction_r,
                )
            ),
            auto_block_counter_mtf_trending=bool(
                raw.get(
                    "auto_block_counter_mtf_trending",
                    defaults.auto_block_counter_mtf_trending,
                )
            ),
            auto_futures_context_enabled=bool(
                raw.get(
                    "auto_futures_context_enabled",
                    defaults.auto_futures_context_enabled,
                )
            ),
            auto_block_extreme_funding_crowding=bool(
                raw.get(
                    "auto_block_extreme_funding_crowding",
                    defaults.auto_block_extreme_funding_crowding,
                )
            ),
            auto_dynamic_risk_enabled=bool(
                raw.get("auto_dynamic_risk_enabled", defaults.auto_dynamic_risk_enabled)
            ),
            auto_min_dynamic_risk_pct=float(
                raw.get("auto_min_dynamic_risk_pct", defaults.auto_min_dynamic_risk_pct)
            ),
            auto_max_dynamic_risk_pct=float(
                raw.get("auto_max_dynamic_risk_pct", defaults.auto_max_dynamic_risk_pct)
            ),
            auto_max_total_open_risk_pct=float(
                raw.get("auto_max_total_open_risk_pct", defaults.auto_max_total_open_risk_pct)
            ),
            learning_time_decay_enabled=bool(
                raw.get("learning_time_decay_enabled", defaults.learning_time_decay_enabled)
            ),
            learning_half_life_days=float(
                raw.get("learning_half_life_days", defaults.learning_half_life_days)
            ),
            learning_min_sample_weight=float(
                raw.get("learning_min_sample_weight", defaults.learning_min_sample_weight)
            ),
            learning_gbdt_min_samples=int(
                raw.get("learning_gbdt_min_samples", defaults.learning_gbdt_min_samples)
            ),
            recalibrate_every_n_trades=int(
                raw.get(
                    "recalibrate_every_n_trades",
                    defaults.recalibrate_every_n_trades,
                )
            ),
            paper_initial_balance=float(
                raw.get("paper_initial_balance", defaults.paper_initial_balance)
            ),
            paper_current_balance=(
                None
                if raw.get("paper_current_balance") is None
                else float(raw["paper_current_balance"])
            ),
            paper_risk_per_trade_pct=float(
                raw.get("paper_risk_per_trade_pct", defaults.paper_risk_per_trade_pct)
            ),
            paper_broker_profile=str(
                raw.get("paper_broker_profile", defaults.paper_broker_profile)
            ),
            paper_max_leverage=float(
                raw.get("paper_max_leverage", defaults.paper_max_leverage)
            ),
            paper_allow_short=bool(
                raw.get("paper_allow_short", defaults.paper_allow_short)
            ),
            paper_min_notional_usd=float(
                raw.get("paper_min_notional_usd", defaults.paper_min_notional_usd)
            ),
            paper_min_sl_pct=float(
                raw.get("paper_min_sl_pct", defaults.paper_min_sl_pct)
            ),
            paper_fee_bps_per_side=float(
                raw.get("paper_fee_bps_per_side", defaults.paper_fee_bps_per_side)
            ),
            paper_spread_bps=float(
                raw.get("paper_spread_bps", defaults.paper_spread_bps)
            ),
            paper_auto_breakeven_enabled=bool(
                raw.get("paper_auto_breakeven_enabled", defaults.paper_auto_breakeven_enabled)
            ),
            paper_auto_breakeven_trigger_r=float(
                raw.get("paper_auto_breakeven_trigger_r", defaults.paper_auto_breakeven_trigger_r)
            ),
            paper_auto_trailing_enabled=bool(
                raw.get("paper_auto_trailing_enabled", defaults.paper_auto_trailing_enabled)
            ),
            paper_auto_trailing_trigger_r=float(
                raw.get("paper_auto_trailing_trigger_r", defaults.paper_auto_trailing_trigger_r)
            ),
            paper_auto_trailing_atr_mult=float(
                raw.get("paper_auto_trailing_atr_mult", defaults.paper_auto_trailing_atr_mult)
            ),
            chartist_assistant_enabled=bool(
                raw.get("chartist_assistant_enabled", defaults.chartist_assistant_enabled)
            ),
            chartist_assistant_allow_execution=bool(
                raw.get(
                    "chartist_assistant_allow_execution",
                    defaults.chartist_assistant_allow_execution,
                )
            ),
            run_in_background_on_close=bool(
                raw.get("run_in_background_on_close", defaults.run_in_background_on_close)
            ),
        ).normalized()
    except (OSError, ValueError, TypeError):
        return UiPreferences()


def save_ui_preferences(prefs: UiPreferences, path: Path) -> Path:
    """Guarda preferencias de UI en JSON local (sin modificar config/settings.yaml)."""
    clean = prefs.normalized()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(clean), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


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
    strategies: StrategiesCatalog = field(
        default_factory=lambda: StrategiesCatalog(version=1, default_group="impulso_rapido", groups=())
    )


def load_strategies_catalog(strategies_path: Path | None = None) -> StrategiesCatalog:
    """Único cargador tipado de config/strategies.yaml (inmutable)."""
    root = default_project_root()
    resolved = (strategies_path or root / "config" / "strategies.yaml").resolve()
    if not resolved.exists():
        return StrategiesCatalog(version=1, default_group="impulso_rapido", groups=())
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Formato YAML inválido en {resolved}")
    groups_raw = raw.get("groups", [])
    groups: list[StrategyGroupConfig] = []
    for item in groups_raw:
        if not isinstance(item, dict):
            continue
        guide_raw = item.get("guide", {}) or {}
        members_raw = item.get("members", []) or []
        groups.append(
            StrategyGroupConfig(
                id=str(item["id"]),
                name=str(item["name"]),
                tier=str(item.get("tier", "core")),
                mode=str(item.get("mode", "pipeline")),
                target_regimes=tuple(str(r) for r in item.get("target_regimes", ())),
                ideal_markets=tuple(str(m) for m in item.get("ideal_markets", ())),
                min_timeframe=str(item.get("min_timeframe", "1m")),
                ideal_timeframes=tuple(str(tf) for tf in item.get("ideal_timeframes", ())),
                requires_real_volume=bool(item.get("requires_real_volume", False)),
                volume_fallback_for_forex=bool(item.get("volume_fallback_for_forex", True)),
                required_indicators=tuple(str(k) for k in item.get("required_indicators", ())),
                overlays=tuple(str(o) for o in item.get("overlays", ())),
                members=tuple(
                    StrategyMemberConfig(id=str(m["id"]), role=str(m.get("role", "FULL")))
                    for m in members_raw
                    if isinstance(m, dict)
                ),
                guide=StrategyGuideConfig(
                    filter_step=str(guide_raw.get("filter_step", "")),
                    zone_step=str(guide_raw.get("zone_step", "")),
                    trigger_step=str(guide_raw.get("trigger_step", "")),
                    where_to_use=str(guide_raw.get("where_to_use", "")),
                    where_to_avoid=str(guide_raw.get("where_to_avoid", "")),
                    risk_management=str(guide_raw.get("risk_management", "")),
                    reading_tip=str(guide_raw.get("reading_tip", "")),
                ),
            )
        )
    return StrategiesCatalog(
        version=int(raw.get("version", 1)),
        default_group=str(raw.get("default_group", "impulso_rapido")),
        groups=tuple(groups),
    )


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
    strategies_path: Path | None = None,
) -> Settings:
    """Única fuente de verdad: carga .env, settings.yaml y strategies.yaml."""
    root = default_project_root()
    resolved_config = (config_path or root / "config" / "settings.yaml").resolve()
    resolved_env = (env_path or root / ".env").resolve()
    env_values = _parse_env_file(resolved_env)
    strategies = load_strategies_catalog(strategies_path)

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
    ui_preferences_path = data_dir / "ui_preferences.json"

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
            ui_preferences_path=ui_preferences_path,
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
        strategies=strategies,
    )
