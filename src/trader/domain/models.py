"""Entidades inmutables y reglas puras de clasificación del dominio."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path


class MarketType(StrEnum):
    CRYPTO = "crypto"
    FOREX = "forex"


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


class SignalStage(StrEnum):
    NEUTRAL = "neutral"
    PREPARING = "preparing"
    CONFIRMED = "confirmed"


class LatencyStatus(StrEnum):
    OK = "ok"
    WARN = "warn"
    CRITICAL = "critical"


class DayVerdict(StrEnum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    BAD = "bad"


class FeedStatus(StrEnum):
    CONNECTING = "connecting"
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    RECONNECTING = "reconnecting"
    STOPPED = "stopped"


def classify_latency(
    network_ms: float,
    app_ms: float,
    stale_seconds: float = 0.0,
    ok_ms: float = 150.0,
    warn_ms: float = 400.0,
    stale_limit_s: float = 3.0,
) -> LatencyStatus:
    """Clasifica el retraso total (Red + App) y feed congelado en un semáforo."""
    if stale_seconds > stale_limit_s:
        return LatencyStatus.CRITICAL
    total_ms = network_ms + app_ms
    if total_ms > warn_ms:
        return LatencyStatus.CRITICAL
    if total_ms >= ok_ms:
        return LatencyStatus.WARN
    return LatencyStatus.OK


@dataclass(frozen=True, slots=True)
class Candle:
    market: MarketType
    symbol: str
    timeframe: str
    open_time_ms: int
    close_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool


@dataclass(frozen=True, slots=True)
class MarketTick:
    candle: Candle
    event_time_ms: int
    received_local_ms: int
    app_ms: float
    measured_network_ms: float | None = None


@dataclass(frozen=True, slots=True)
class LatencySnapshot:
    symbol: str
    network_ms: float
    app_ms: float
    clock_offset_ms: float = 0.0
    stale_seconds: float = 0.0
    status: LatencyStatus = LatencyStatus.OK
    candle_age_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.network_ms + self.app_ms


@dataclass(frozen=True, slots=True)
class SignalSnapshot:
    symbol: str
    timeframe: str
    stage: SignalStage
    side: Side | None
    confluences: int
    max_confluences: int
    price: float
    timestamp_ms: int
    indicators: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    app_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class TradeRecord:
    trade_id: str
    market: MarketType
    symbol: str
    timeframe: str
    side: Side
    origin: str
    opened_at: datetime
    entry_price: float
    stop_loss: float
    take_profit: float
    closed_at: datetime | None = None
    exit_price: float | None = None
    pnl: float | None = None
    r_multiple: float | None = None
    execution_score: int | None = None
    error_tags: tuple[str, ...] = ()
    notes: str = ""
    before_screenshot: Path | None = None
    after_screenshot: Path | None = None
    indicators_snapshot: dict[str, float] = field(default_factory=dict)
    # Fase 3: Snapshot de contexto al abrir y excursiones MAE/MFE al cerrar
    strategy_group_id: str = ""
    regime: str = ""
    adx: float | None = None
    atr_pct: float | None = None
    mtf_trend: str = ""
    mtf_aligned: bool | None = None
    session: str = ""
    hour_utc: int | None = None
    has_real_volume: bool = True
    mae_atr: float | None = None
    mfe_atr: float | None = None
    mae_r: float | None = None
    mfe_r: float | None = None
    estimated_fee_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class DailyReview:
    review_date: date
    total_trades: int
    win_rate: float
    net_pnl: float
    avg_r: float
    plan_adherence_pct: float
    verdict: DayVerdict
    top_errors: tuple[tuple[str, int], ...] = ()
    reflection: str = ""
    improvement_action: str = ""


@dataclass(frozen=True, slots=True)
class FuturesContextSnapshot:
    """Instantánea de liquidez real en Futuros de Cripto (Funding, Open Interest y Taker Flow)."""

    symbol: str
    funding_rate: float | None = None
    open_interest: float | None = None
    oi_change_pct: float | None = None
    taker_buy_ratio: float | None = None
    updated_at: datetime | None = None

    @property
    def funding_rate_bps(self) -> float:
        """Tasa de funding en puntos básicos (ej. 0.0001 => +1.0 bps)."""
        return float(self.funding_rate) * 10_000.0 if self.funding_rate is not None else 0.0

    def funding_crowding_bps_for(self, side: Side) -> float:
        """Funding orientado al sentido de entrada: positivo = mercado crowded en tu mismo lado (riesgo)."""
        bps = self.funding_rate_bps
        return bps if side is Side.BUY else -bps

    def is_extreme_crowding_against(self, side: Side, *, threshold_bps: float = 8.0) -> bool:
        """True únicamente en extremos severos de crowding en el mismo sentido (>= 8 bps BUY / <= -8 bps SELL)."""
        if self.funding_rate is None:
            return False
        bps = self.funding_rate_bps
        thr = max(1.0, float(threshold_bps))
        return (bps >= thr) if side is Side.BUY else (bps <= -thr)

    def taker_imbalance_for(self, side: Side) -> float:
        """Flujo agresivo en [-1, +1] alineado con la señal: positivo si los takers apoyan la entrada."""
        if self.taker_buy_ratio is None:
            return 0.0
        raw = max(-1.0, min(1.0, (float(self.taker_buy_ratio) - 0.5) * 2.0))
        return raw if side is Side.BUY else -raw
