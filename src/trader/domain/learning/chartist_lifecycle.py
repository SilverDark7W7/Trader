"""Ciclo de vida puro del Auxiliar Chartista: Cuarentena (SHADOW_ONLY), Ascenso y Descenso."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from trader.domain.models import MarketType

ChartistLifecycleState = Literal["SHADOW_ONLY", "VALIDADO_ACTIVO"]


@dataclass(frozen=True, slots=True)
class ChartistLifecycleConfig:
    """Umbrales conservadores de ascenso y degradación automática del Auxiliar Chartista."""

    min_samples_promote: int = 20
    min_net_expectancy_r: float = 0.05
    min_probability_tp: float = 0.52
    rolling_demote_window: int = 10
    min_recent_for_demote: int = 5


@dataclass(frozen=True, slots=True)
class ChartistPatternStatus:
    """Estado actual y explicación auditable de un patrón en (market, timeframe, pattern_id)."""

    market: MarketType
    timeframe: str
    pattern_id: str
    state: ChartistLifecycleState
    sample_size: int
    net_expectancy_r: float
    probability_tp: float
    drift_state: str
    reason: str
    changed_from: ChartistLifecycleState | None = None


def evaluate_chartist_lifecycle(
    *,
    market: MarketType,
    timeframe: str,
    pattern_id: str,
    previous_state: ChartistLifecycleState = "SHADOW_ONLY",
    sample_size: int = 0,
    net_expectancy_r: float = 0.0,
    probability_tp: float = 0.50,
    drift_state: str = "WARMUP",
    recent_net_rs: tuple[float, ...] = (),
    config: ChartistLifecycleConfig | None = None,
) -> ChartistPatternStatus:
    """Evalúa de forma pura si un patrón permanece en Cuarentena, asciende o se degrada por Drift."""
    cfg = config or ChartistLifecycleConfig()
    drift_u = (drift_state or "WARMUP").upper()

    # 1) Regla de Descenso automático: si estaba VALIDADO_ACTIVO y cae en Drift o E[R] rodante <= 0
    if previous_state == "VALIDADO_ACTIVO":
        if drift_u == "DRIFT_DETECTED":
            return ChartistPatternStatus(
                market=market,
                timeframe=timeframe,
                pattern_id=pattern_id,
                state="SHADOW_ONLY",
                sample_size=sample_size,
                net_expectancy_r=net_expectancy_r,
                probability_tp=probability_tp,
                drift_state=drift_u,
                reason=f"[Auxiliar Chartista] {pattern_id} degradado a Modo Sombra por Drift.",
                changed_from="VALIDADO_ACTIVO",
            )
        win = recent_net_rs[-cfg.rolling_demote_window :] if recent_net_rs else ()
        if len(win) >= cfg.min_recent_for_demote:
            rolling_r = sum(win) / len(win)
            if rolling_r <= 0.0:
                return ChartistPatternStatus(
                    market=market,
                    timeframe=timeframe,
                    pattern_id=pattern_id,
                    state="SHADOW_ONLY",
                    sample_size=sample_size,
                    net_expectancy_r=rolling_r,
                    probability_tp=probability_tp,
                    drift_state=drift_u,
                    reason=(
                        f"[Auxiliar Chartista] {pattern_id} degradado a Modo Sombra "
                        f"(E[R] neto rodante {rolling_r:+.2f}R <= 0 en últimos {len(win)} cierres)."
                    ),
                    changed_from="VALIDADO_ACTIVO",
                )
        if net_expectancy_r <= 0.0:
            return ChartistPatternStatus(
                market=market,
                timeframe=timeframe,
                pattern_id=pattern_id,
                state="SHADOW_ONLY",
                sample_size=sample_size,
                net_expectancy_r=net_expectancy_r,
                probability_tp=probability_tp,
                drift_state=drift_u,
                reason=(
                    f"[Auxiliar Chartista] {pattern_id} degradado a Modo Sombra "
                    f"(E[R] neto {net_expectancy_r:+.2f}R <= 0)."
                ),
                changed_from="VALIDADO_ACTIVO",
            )
        return ChartistPatternStatus(
            market=market,
            timeframe=timeframe,
            pattern_id=pattern_id,
            state="VALIDADO_ACTIVO",
            sample_size=sample_size,
            net_expectancy_r=net_expectancy_r,
            probability_tp=probability_tp,
            drift_state=drift_u,
            reason=f"{pattern_id} activo (E[R] {net_expectancy_r:+.2f}R, P(TP) {probability_tp*100:.0f}%, n={sample_size}).",
            changed_from=None,
        )

    # 2) Regla de Ascenso desde Cuarentena (SHADOW_ONLY -> VALIDADO_ACTIVO)
    if (
        sample_size >= cfg.min_samples_promote
        and net_expectancy_r > cfg.min_net_expectancy_r
        and probability_tp >= cfg.min_probability_tp
        and drift_u != "DRIFT_DETECTED"
    ):
        return ChartistPatternStatus(
            market=market,
            timeframe=timeframe,
            pattern_id=pattern_id,
            state="VALIDADO_ACTIVO",
            sample_size=sample_size,
            net_expectancy_r=net_expectancy_r,
            probability_tp=probability_tp,
            drift_state=drift_u,
            reason=(
                f"[Auxiliar Chartista] {pattern_id} ascendido a VALIDADO_ACTIVO "
                f"(n={sample_size}, E[R] neto {net_expectancy_r:+.2f}R, P(TP) {probability_tp*100:.0f}%)."
            ),
            changed_from="SHADOW_ONLY",
        )

    # Permanece en Cuarentena (SHADOW_ONLY)
    missing: list[str] = []
    if sample_size < cfg.min_samples_promote:
        missing.append(f"muestra {sample_size}/{cfg.min_samples_promote}")
    if net_expectancy_r <= cfg.min_net_expectancy_r:
        missing.append(f"E[R] neto {net_expectancy_r:+.2f}R <= +{cfg.min_net_expectancy_r:.2f}R")
    if probability_tp < cfg.min_probability_tp:
        missing.append(f"P(TP) {probability_tp*100:.0f}% < {cfg.min_probability_tp*100:.0f}%")
    if drift_u == "DRIFT_DETECTED":
        missing.append("Drift detectado")
    return ChartistPatternStatus(
        market=market,
        timeframe=timeframe,
        pattern_id=pattern_id,
        state="SHADOW_ONLY",
        sample_size=sample_size,
        net_expectancy_r=net_expectancy_r,
        probability_tp=probability_tp,
        drift_state=drift_u,
        reason=f"Cuarentena Sombra ({', '.join(missing) or 'calibrando'}).",
        changed_from=None,
    )
