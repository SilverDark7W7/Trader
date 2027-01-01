"""Colapso determinístico de eventos solapados para evitar inflación estadística en Sombra y Membrana.

Reglas de pureza:
- 100% Python puro en domain/ (cero dependencias externas, cero I/O).
- O(N log N) fuera del hot path (solo en sincronización, recalibración Walk-Forward, Drift y cierre de Sombra).
- Dos señales pertenecen al mismo evento físico si comparten clave de agrupación (ej. símbolo + temporalidad
  + dirección) y la segunda abre antes o en el instante de cierre de la ventana activa (opened_at_b <= max_resolved_at).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypeVar

from trader.domain.learning.models import ShadowTrade

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class ShadowEventSummary:
    """Resumen comparativo de señales Sombra colapsadas por evento físico (1 posición por símbolo/lado)."""

    raw_count: int
    event_count: int
    wins: int
    win_rate_pct: float
    expectancy_r: float
    total_r: float


def _to_utc_ts(dt: datetime) -> float:
    return (
        dt.astimezone(UTC).timestamp()
        if dt.tzinfo is not None
        else dt.replace(tzinfo=UTC).timestamp()
    )


def collapse_overlapping_events(
    items: Sequence[T],
    *,
    key_fn: Callable[[T], tuple[object, ...]],
    opened_at_fn: Callable[[T], datetime],
    resolved_at_fn: Callable[[T], datetime | None],
    priority_fn: Callable[[T], int] | None = None,
    id_fn: Callable[[T], str] | None = None,
) -> list[T]:
    """Colapsa bloques temporales solapados en 1 solo evento representativo por clave de agrupación.

    Por cada grupo `key_fn(item)`:
    - Ordena por `(opened_at, priority, id)` para determinismo total (permitiendo priorizar trades reales/Paper
      sobre sombras si abren en el mismo instante).
    - Mantiene la ventana encadenada `[cluster_open, cluster_max_end]`.
    - Cualquier señal posterior con `opened_at <= cluster_max_end` se considera parte del mismo movimiento físico
      y no duplica el conteo (extendiendo `cluster_max_end` si cierra más tarde).
    - Devuelve los eventos seleccionados preservando orden cronológico por `opened_at`.
    """
    if len(items) <= 1:
        return list(items)

    grouped: dict[tuple[object, ...], list[T]] = defaultdict(list)
    for item in items:
        grouped[key_fn(item)].append(item)

    selected: list[tuple[float, int, str, T]] = []
    for bucket in grouped.values():
        ordered = sorted(
            bucket,
            key=lambda it: (
                _to_utc_ts(opened_at_fn(it)),
                priority_fn(it) if priority_fn is not None else 0,
                id_fn(it) if id_fn is not None else "",
            ),
        )
        cluster_max_end: float | None = None
        for it in ordered:
            o_ts = _to_utc_ts(opened_at_fn(it))
            res_dt = resolved_at_fn(it)
            e_ts = max(o_ts, _to_utc_ts(res_dt)) if res_dt is not None else o_ts
            if cluster_max_end is None or o_ts > cluster_max_end:
                selected.append(
                    (
                        o_ts,
                        priority_fn(it) if priority_fn is not None else 0,
                        id_fn(it) if id_fn is not None else "",
                        it,
                    )
                )
                cluster_max_end = e_ts
            elif e_ts > cluster_max_end:
                cluster_max_end = e_ts

    selected.sort(key=lambda row: (row[0], row[1], row[2]))
    return [row[3] for row in selected]


def shadow_qualifies_for_market_pool(rejection_reason: str | None) -> bool:
    """Determina si una Sombra aporta evidencia limpia al pool compartido del mercado.

    Las sombras en cuarentena (`SHADOW_ONLY`) o bloqueadas explícitamente por ir contra
    tendencia mayor (`CONTRA MTF`) siguen actualizando las métricas de su propio patrón
    individual, pero NO deben contaminar `__POOL_<MARKET>__` ni hundir la probabilidad
    de estrategias ya validadas.
    """
    txt = (rejection_reason or "").upper()
    if "SHADOW_ONLY" in txt:
        return False
    if "CONTRA MTF" in txt or "CONTRA_MTF" in txt:
        return False
    return True


def collapse_shadow_trades(
    shadows: Sequence[ShadowTrade],
    *,
    by_pattern: bool = False,
) -> list[ShadowTrade]:
    """Colapsa ShadowTrades solapados por evento físico `(symbol, timeframe, side)` o por patrón."""
    if by_pattern:
        key_fn = lambda s: (s.symbol.upper(), s.timeframe, s.side.value, s.strategy_group_id)
    else:
        key_fn = lambda s: (s.symbol.upper(), s.timeframe, s.side.value)
    return collapse_overlapping_events(
        shadows,
        key_fn=key_fn,
        opened_at_fn=lambda s: s.opened_at,
        resolved_at_fn=lambda s: s.resolved_at,
        id_fn=lambda s: s.shadow_id,
    )


def intervals_overlap(
    opened_a: datetime,
    resolved_a: datetime | None,
    opened_b: datetime,
    resolved_b: datetime | None,
) -> bool:
    """True si dos intervalos cerrados `[opened, resolved]` se tocan o solapan."""
    a0 = _to_utc_ts(opened_a)
    a1 = max(a0, _to_utc_ts(resolved_a)) if resolved_a is not None else a0
    b0 = _to_utc_ts(opened_b)
    b1 = max(b0, _to_utc_ts(resolved_b)) if resolved_b is not None else b0
    return a0 <= b1 and b0 <= a1


def summarize_shadow_events(shadows: Sequence[ShadowTrade]) -> ShadowEventSummary:
    """Calcula métricas honestas (colapsadas por evento físico) sobre ShadowTrades resueltos."""
    resolved = [s for s in shadows if s.resolved_at is not None and s.r_multiple is not None]
    events = collapse_shadow_trades(resolved, by_pattern=False)
    n = len(events)
    if n == 0:
        return ShadowEventSummary(
            raw_count=len(resolved),
            event_count=0,
            wins=0,
            win_rate_pct=0.0,
            expectancy_r=0.0,
            total_r=0.0,
        )
    wins = sum(1 for s in events if float(s.r_multiple or 0.0) > 0.0)
    total_r = sum(float(s.r_multiple or 0.0) for s in events)
    return ShadowEventSummary(
        raw_count=len(resolved),
        event_count=n,
        wins=wins,
        win_rate_pct=round((wins / n) * 100.0, 2),
        expectancy_r=round(total_r / n, 4),
        total_r=round(total_r, 4),
    )
