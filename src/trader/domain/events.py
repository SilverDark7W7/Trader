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
