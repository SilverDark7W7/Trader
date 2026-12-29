"""Contexto de mercado, sesiones UTC, excursiones MAE/MFE y fichas aprendidas (100% puro)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from trader.domain.journal.risk_advisor import HistoricalRiskHint
from trader.domain.models import Side

VALID_ORIGINS: frozenset[str] = frozenset({"manual", "paper", "gym", "backtest", "self_study"})


def normalize_origin(origin: str) -> str:
    """Normaliza orígenes legacy (signal/hotkey/manual -> manual; paper* -> paper)."""
    low = (origin or "").strip().lower()
    if low.startswith("paper"):
        return "paper"
    if low == "gym":
        return "gym"
    if low == "self_study":
        return "self_study"
    if low == "backtest":
        return "backtest"
    return "manual"


def classify_market_session(dt_utc: datetime) -> str:
    """Clasifica hora UTC en sesión estándar: ASIA | LONDRES | NY | FUERA_SESION."""
    h = dt_utc.astimezone(UTC).hour if dt_utc.tzinfo is not None else dt_utc.hour
    if 0 <= h < 7:
        return "ASIA"
    if 7 <= h < 13:
        return "LONDRES"
    if 13 <= h < 21:
        return "NY"
    return "FUERA_SESION"


def session_from_ms(timestamp_ms: int) -> tuple[str, int]:
    """Devuelve (session, hour_utc) desde timestamp epoch en milisegundos."""
    dt = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC)
    return classify_market_session(dt), dt.hour


@dataclass(frozen=True, slots=True)
class ExcursionMetrics:
    mae_atr: float
    mfe_atr: float
    mae_r: float
    mfe_r: float


def compute_excursions(
    *,
    side: Side,
    entry_price: float,
    stop_loss: float,
    worst_price: float,
    best_price: float,
    atr: float,
) -> ExcursionMetrics:
    """Calcula MAE y MFE en múltiplos de ATR y de riesgo R (siempre >= 0)."""
    risk_dist = abs(entry_price - stop_loss)
    if side is Side.BUY:
        adverse = max(0.0, entry_price - worst_price)
        favorable = max(0.0, best_price - entry_price)
    else:
        adverse = max(0.0, worst_price - entry_price)
        favorable = max(0.0, entry_price - best_price)

    mae_atr = (adverse / atr) if atr > 0.0 else 0.0
    mfe_atr = (favorable / atr) if atr > 0.0 else 0.0
    mae_r = (adverse / risk_dist) if risk_dist > 0.0 else 0.0
    mfe_r = (favorable / risk_dist) if risk_dist > 0.0 else 0.0
    return ExcursionMetrics(
        mae_atr=mae_atr,
        mfe_atr=mfe_atr,
        mae_r=mae_r,
        mfe_r=mfe_r,
    )


def percentile(values: Sequence[float], p: float) -> float:
    """Percentil lineal puro (p en [0, 100]), 0.0 si la secuencia está vacía."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    q = max(0.0, min(100.0, float(p))) / 100.0
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


@dataclass(frozen=True, slots=True)
class LearnedInsight:
    """Ficha de conocimiento validada por el Motor de Auto-Estudio."""

    symbol: str
    timeframe: str
    strategy_group_id: str
    session: str  # "ALL" | "ASIA" | "LONDRES" | "NY" | "FUERA_SESION"
    regime: str   # "ALL" | "trending" | "ranging" | "squeeze" | "volatile"
    verdict: str  # "VALIDADO" | "SOBREAJUSTADO" | "MUESTRA_INSUFICIENTE"
    study_trades: int
    oos_trades: int
    win_rate_oos: float
    profit_factor_oos: float
    expectancy_r_oos: float
    bayesian_r: float
    max_dd_oos: float
    mae_p75_atr: float
    mfe_p65_atr: float
    recommended_sl_atr: float
    recommended_rr: float
    updated_at: datetime
    summary: str = ""


def build_historical_risk_hint(
    *,
    winner_mae_atrs: Sequence[float],
    winner_mfe_atrs: Sequence[float],
    total_samples: int,
    min_samples: int = 20,
    source_label: str = "historial",
) -> HistoricalRiskHint | None:
    """Construye `HistoricalRiskHint` a partir de percentiles reales MAE (p75) y MFE (p65)."""
    if total_samples < min_samples or not winner_mae_atrs or not winner_mfe_atrs:
        return None
    mae_p75 = percentile(winner_mae_atrs, 75.0)
    mfe_p65 = percentile(winner_mfe_atrs, 65.0)
    if mae_p75 <= 0.05:
        mae_p75 = 1.0
    sl_mult = round(max(0.75, min(2.5, mae_p75 * 1.10)), 2)
    raw_rr = (mfe_p65 / sl_mult) if sl_mult > 0.0 else 1.5
    rr_reward = round(max(1.0, min(3.5, raw_rr)), 2)
    note = (
        f"Respaldado por {total_samples} trades ({source_label}): "
        f"el 75% de tus ganadoras retrocedió hasta {mae_p75:.2f}× ATR y alcanzó {mfe_p65:.2f}× ATR."
    )
    return HistoricalRiskHint(
        sl_atr_mult=sl_mult,
        rr_reward=rr_reward,
        sample_size=total_samples,
        note=note,
    )
