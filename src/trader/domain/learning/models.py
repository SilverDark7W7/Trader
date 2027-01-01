"""Modelos inmutables de dominio para la Membrana Adaptativa Explicable (Fase 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from trader.domain.models import MarketType, Side

ScoreDirection = Literal["+", "-", "neutral"]
ScoreAction = Literal["OPERAR", "CAUTELA", "SALTAR", "WARMUP"]
DriftState = Literal["WARMUP", "HEALTHY", "WARNING", "DRIFT_DETECTED"]
ProposalStatus = Literal["PENDING", "APPROVED", "DISMISSED"]
AutopsySeverity = Literal["info", "warn", "high"]


@dataclass(frozen=True, slots=True)
class SignalFeatures:
    """Vector numérico y contextual de una señal 4/4 cerrada para evaluación explicable."""

    symbol: str
    timeframe: str
    market: MarketType
    strategy_group_id: str
    side: Side
    entry_price: float
    stop_loss: float
    take_profit: float
    regime: str = "unknown"
    adx: float = 20.0
    atr: float = 0.0
    atr_pct: float = 0.0
    mtf_aligned: bool | None = None
    session: str = "FUERA_SESION"
    relative_volume: float = 1.0
    has_real_volume: bool = True
    rr_ratio: float = 2.0
    historical_win_rate: float = 0.50
    # Percepción Avanzada: Futuros de Cripto (Mejora 1) + Acción del Precio (Mejora 2)
    funding_rate_bps: float = 0.0
    oi_change_pct: float = 0.0
    taker_imbalance: float = 0.0
    ema_extension_atr: float = 0.0
    wick_rejection_ratio: float = 0.0
    sr_clearance_atr: float = 0.0


@dataclass(frozen=True, slots=True)
class ScoreReason:
    """Contribución aditiva individual en log-odds traducida a impacto porcentual legible."""

    label: str
    impact_pct: float
    direction: ScoreDirection


@dataclass(frozen=True, slots=True)
class SignalScore:
    """Resultado explicable devuelto por SignalScorer al confirmarse una señal 4/4."""

    probability_tp: float
    expected_r: float
    confidence: str  # "Warmup" | "Calibrado" | "Drift"
    reasons: tuple[ScoreReason, ...]
    suggested_action: ScoreAction
    risk_multiplier: float  # 0.5 (conservador) | 1.0 (normal) | 1.25 (alto)
    source: str  # "warmup" | "bayesian" | "hybrid_logistic"
    sample_size: int
    calibration_origin: str = ""  # ej. "pool Cripto 15m: 24" | "par: 18"


@dataclass(frozen=True, slots=True)
class BayesianBucket:
    """Contadores suavizados por contexto (actualizados en O(1) al cierre de cada trade)."""

    symbol: str
    timeframe: str
    strategy_group_id: str
    regime: str
    mtf_aligned: str  # "true" | "false" | "unknown"
    session: str
    wins: float
    losses: float
    total_r: float
    updated_at: datetime

    @property
    def total(self) -> float:
        return self.wins + self.losses

    @property
    def smoothed_win_rate(self) -> float:
        # Prior Beta(4, 4) centrado en 50% para evitar conclusiones falsas con pocas muestras
        return (self.wins + 4.0) / (self.wins + self.losses + 8.0)

    @property
    def smoothed_avg_r(self) -> float:
        return self.total_r / (self.wins + self.losses + 6.0)


@dataclass(frozen=True, slots=True)
class ModelWeights:
    """Pesos serializables de la Regresión Logística L2 en Python puro por (símbolo, temporalidad)."""

    symbol: str
    timeframe: str
    version: int
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    train_samples: int
    oos_samples: int
    brier_oos: float
    expectancy_r_oos: float
    trained_at: datetime
    model_type: str = "logistic_l2"  # "logistic_l2" | "gbdt_d2_v1"
    model_payload: dict[str, object] | None = None
    folds_evaluated: int = 1


@dataclass(frozen=True, slots=True)
class TradeAutopsy:
    """Diagnóstico estructurado al cierre de una operación."""

    trade_id: str
    symbol: str
    timeframe: str
    strategy_group_id: str
    origin: str
    cause_code: str
    summary: str
    severity: AutopsySeverity
    metrics: dict[str, float]
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ShadowTrade:
    """Señal rechazada por el filtro adaptativo seguida virtualmente hasta SL o TP."""

    shadow_id: str
    symbol: str
    timeframe: str
    strategy_group_id: str
    side: Side
    entry_price: float
    stop_loss: float
    take_profit: float
    probability_tp: float
    rejection_reason: str
    opened_at: datetime
    resolved_at: datetime | None = None
    hit_level: str | None = None  # "TP" | "SL" | None
    r_multiple: float | None = None
    regime: str = ""
    session: str = ""
    mtf_aligned: bool | None = None
    indicators_snapshot: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DriftStatus:
    """Monitoreo rodante del desempeño adaptativo frente al motor base (incluyendo Sombra)."""

    state: DriftState
    baseline_expectancy_r: float
    adaptive_expectancy_r: float
    window_size: int
    reason: str
    adaptive_trades: int = 0
    shadow_trades: int = 0


@dataclass(frozen=True, slots=True)
class TuningProposal:
    """Propuesta supervisada generada desde evidencia real (nunca muta YAML automáticamente)."""

    proposal_id: str
    symbol: str
    timeframe: str
    strategy_group_id: str
    title: str
    rationale: str
    evidence_count: int
    suggested_change: dict[str, object]
    status: ProposalStatus
    created_at: datetime
    decided_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class AutoPilotConfig:
    """Parámetros del botón Auto (Solo Paper), siempre con temporalidad fija."""

    min_probability: float = 0.40
    max_consecutive_losses: int = 3
    allow_playbook_switch: bool = True
    hysteresis_candles: int = 2
    max_open_positions: int = 2
    allow_asset_rotation: bool = True
    asset_idle_candles: int = 4
    max_same_side_positions: int = 2
    sl_cooldown_candles: int = 3
    max_friction_r: float = 0.35
    fee_bps_per_side: float = 5.0
    spread_bps: float = 2.0
    block_counter_mtf_trending: bool = True
    futures_context_enabled: bool = True
    block_extreme_funding_crowding: bool = True
    extreme_funding_bps_threshold: float = 8.0
    dynamic_risk_enabled: bool = True
    min_dynamic_risk_pct: float = 1.0
    max_dynamic_risk_pct: float = 2.5
    max_total_open_risk_pct: float = 4.0


@dataclass(frozen=True, slots=True)
class AutoPilotDecision:
    """Decisión auditable del modo Auto (Solo Paper) ante una señal 4/4."""

    allow_entry: bool
    action: Literal["EXECUTE_PAPER", "SEND_TO_SHADOW", "BRAKED"]
    reason: str
    stop_loss: float
    take_profit: float
    risk_multiplier: float = 1.0
    skip_category: str = ""  # "" | "cap" | "friction" | "correlation" | "cooldown" | "score"


@dataclass(frozen=True, slots=True)
class TrainingSample:
    """Ejemplo etiquetado cronológicamente para entrenamiento Walk-Forward en CPU."""

    timestamp_iso: str
    features: SignalFeatures
    won_tp: int  # 1 si cerró en positivo / TP, 0 si pérdida / SL
    r_multiple: float
    resolved_at_iso: str = ""
    sample_id: str = ""
    is_shadow: bool = False


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    """Resultado de una recalibración Walk-Forward en subproceso spawn."""

    symbol: str
    timeframe: str
    accepted: bool
    reason: str
    weights: ModelWeights | None
    previous_brier_oos: float | None = None
    previous_expectancy_r_oos: float | None = None
    winner_kind: str = "BAYESIAN_ONLY"  # "BAYESIAN_ONLY" | "LOGISTIC_L2" | "GBDT_D2"
    folds_evaluated: int = 0
    candidate_metrics: dict[str, dict[str, float]] | None = None
