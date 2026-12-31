"""Ponderación exponencial de olvido gradual (Time-Decay) 100% Python puro en domain/."""

from __future__ import annotations

from datetime import UTC, datetime


def _as_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def compute_time_decay_weight(
    sample_ts: datetime,
    ref_ts: datetime,
    *,
    half_life_days: float = 45.0,
    min_weight: float = 0.15,
) -> float:
    """Devuelve el peso temporal en `[min_weight, 1.0]` con vida media exponencial en días.

    - Si `age_days <= 0`: devuelve `1.0`.
    - Si `age_days > 0`: devuelve `max(min_weight, 0.5 ** (age_days / half_life_days))`.
    """
    hl = max(1.0, float(half_life_days))
    floor_w = max(0.01, min(1.0, float(min_weight)))
    age_s = (_as_utc(ref_ts) - _as_utc(sample_ts)).total_seconds()
    age_days = age_s / 86_400.0
    if age_days <= 0.0:
        return 1.0
    return max(floor_w, 0.5 ** (age_days / hl))
