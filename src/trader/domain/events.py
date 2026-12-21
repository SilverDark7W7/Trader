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
class AntiTiltAlert:
    triggered_at: datetime
    reason: str
    consecutive_losses: int
    session_flags: tuple[str, ...] = ()
