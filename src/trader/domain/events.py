"""Eventos inmutables publicados en memoria dentro del proceso único."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from trader.domain.models import (
    Candle,
    FeedStatus,
    LatencySnapshot,
    SignalSnapshot,
    TradeRecord,
)


@dataclass(frozen=True, slots=True)
class FeedStatusChanged:
    status: FeedStatus
    detail: str = ""
    attempt: int = 0
    retry_in_s: float = 0.0


@dataclass(frozen=True, slots=True)
class CandleUpdated:
    candle: Candle
    received_at_ms: int


@dataclass(frozen=True, slots=True)
class PositionPriceTick:
    """Precio ligero para vigilar SL/TP y PnL de posiciones abiertas en pares no visibles."""

    symbol: str
    price: float
    high: float
    low: float
    timestamp_ms: int


@dataclass(frozen=True, slots=True)
class LatencyUpdated:
    snapshot: LatencySnapshot


@dataclass(frozen=True, slots=True)
class SignalPreparing:
    signal: SignalSnapshot


@dataclass(frozen=True, slots=True)
class SignalConfirmed:
    signal: SignalSnapshot


@dataclass(frozen=True, slots=True)
class SignalCleared:
    symbol: str
    timeframe: str
    timestamp_ms: int
    reason: str


@dataclass(frozen=True, slots=True)
class SignalEvaluated:
    signal: SignalSnapshot


@dataclass(frozen=True, slots=True)
class TradeRecorded:
    trade: TradeRecord


@dataclass(frozen=True, slots=True)
class TradeClosed:
    trade: TradeRecord


@dataclass(frozen=True, slots=True)
class TradeLevelsUpdated:
    trade: TradeRecord
    audit_kind: str
    audit_note: str = ""


@dataclass(frozen=True, slots=True)
class TradeSlTpHit:
    trade: TradeRecord
    hit_level: str  # "SL" | "TP"
    hit_price: float
    auto_closed: bool


@dataclass(frozen=True, slots=True)
class AntiTiltAlert:
    triggered_at: datetime
    reason: str
    consecutive_losses: int
    session_flags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PaperPositionUpdated:
    trade: TradeRecord
    balance: float
    open_count: int


@dataclass(frozen=True, slots=True)
class PaperTradeClosed:
    trade: TradeRecord
    balance: float
    open_count: int


@dataclass(frozen=True, slots=True)
class StrategyContextUpdated:
    """Instantánea inmutable del régimen, MTF, grupo activo y overlays para la UI."""

    symbol: str
    timeframe: str
    group_id: str
    regime: str
    regime_reason: str
    mtf_timeframe: str
    mtf_direction: str
    mtf_aligned: bool | None
    recommendation_status: str
    recommendation_reason: str
    recommended_group_id: str
    mentor_message: str
    volume_mode_note: str = ""
    overlays: tuple[object, ...] = ()
    votes: tuple[object, ...] = ()
    is_candle_closed: bool = False


@dataclass(frozen=True, slots=True)
class SignalScoredEvent:
    """Publicado solo al cierre real de una señal 4/4 con la puntuación explicable de Fase 4."""

    symbol: str
    timeframe: str
    strategy_group_id: str
    side: str
    score: object  # SignalScore (evita ciclos de import manteniendo dominio puro)


@dataclass(frozen=True, slots=True)
class TradeAutopsyRecorded:
    """Diagnóstico guardado al cerrar una operación."""

    autopsy: object  # TradeAutopsy


@dataclass(frozen=True, slots=True)
class ShadowTradeResolved:
    """Señal rechazada en Modo Sombra que alcanzó SL o TP virtual."""

    shadow_trade: object  # ShadowTrade


@dataclass(frozen=True, slots=True)
class DriftStatusUpdated:
    """Actualización del estado de Drift (WARMUP / HEALTHY / WARNING / DRIFT_DETECTED)."""

    symbol: str
    timeframe: str
    drift: object  # DriftStatus


@dataclass(frozen=True, slots=True)
class AutoPilotStateChanged:
    """Cambio de estado del botón Auto (Solo Paper): activo, apagado o frenado."""

    enabled: bool
    braked: bool
    reason: str = ""
    consecutive_losses: int = 0


@dataclass(frozen=True, slots=True)
class AutoPilotGroupSwitched:
    """Cambio automático de Playbook en Auto (Solo Paper) tras histéresis de N velas."""

    symbol: str
    timeframe: str
    previous_group_id: str
    new_group_id: str
    reason: str
    new_group_name: str = ""


@dataclass(frozen=True, slots=True)
class AutoPilotSwitchProgress:
    """Estado de progreso de rotación automática de Playbook (velas X/Y o espera de cierre)."""

    symbol: str
    timeframe: str
    target_group_id: str
    target_group_name: str
    regime: str
    streak: int
    required_candles: int
    blocked_by_open_position: bool = False


@dataclass(frozen=True, slots=True)
class AutoPilotAssetSwitched:
    """Rotación automática de activo en Auto (Solo Paper) hacia un par más operable."""

    previous_symbol: str
    new_symbol: str
    timeframe: str
    reason: str
    previous_score: float = 0.0
    new_score: float = 0.0


@dataclass(frozen=True, slots=True)
class AutoPilotSignalSkipped:
    """Señal 4/4 omitida por Auto (cupo, fricción, correlación o cooldown) y enviada a Modo Sombra."""

    symbol: str
    timeframe: str
    reason: str
    open_count: int = 0
    max_open: int = 3
    category: str = "cap"  # "cap" | "friction" | "correlation" | "cooldown"


@dataclass(frozen=True, slots=True)
class TuningProposalCreated:
    """Nueva propuesta supervisada lista para aprobación humana (nunca muta YAML)."""

    proposal: object  # TuningProposal


@dataclass(frozen=True, slots=True)
class ChartistNotice:
    """Aviso del Auxiliar Chartista para la pestaña Alertas (sombra, aviso, ascenso, bloqueo o descenso)."""

    symbol: str
    timeframe: str
    pattern_id: str
    kind: str  # "shadow" | "advisory" | "promoted" | "demoted" | "blocked" | "executed"
    message: str
    side: Side | None = None


@dataclass(frozen=True, slots=True)
class ChartistThoughtUpdated:
    """Resumen compacto del pensamiento actual del Auxiliar Chartista (solo al cierre de vela)."""

    symbol: str
    timeframe: str
    enabled: bool
    allow_execution: bool
    status_badge: str  # "SOMBRA" | "PAPER" | "AVISO" | "OFF"
    validated_patterns: tuple[str, ...]
    thought: str
    last_kind: str = "idle"  # "idle" | "shadow" | "advisory" | "executed" | "blocked" | "promoted" | "demoted"
    candles_seen: int = 0
    shadow_count: int = 0
