"""Ciclo de vida puro del Auxiliar Chartista: Cuarentena (SHADOW_ONLY), Ascenso y Descenso."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from trader.domain.models import MarketType, Side

ChartistLifecycleState = Literal["SHADOW_ONLY", "VALIDADO_ACTIVO"]


@dataclass(frozen=True, slots=True)
class DirectionalPatternEdge:
    """Desempeño direccional separado (COMPRA vs VENTA) de un patrón chartista."""

    side: Side
    sample_size: int
    win_rate: float
    net_expectancy_r: float
    edge_ok: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ChartistAdvisory:
    """Aviso claro del Auxiliar Chartista hacia el sistema principal (solo influye si high_confidence=True)."""

    symbol: str
    timeframe: str
    pattern_id: str
    pattern_name: str
    direction: Side
    probability_tp: float
    net_expectancy_r: float
    sample_size: int
    lifecycle_state: ChartistLifecycleState
    side_edge_ok: bool
    market_aligned: bool | None
    high_confidence: bool
    candle_seq: int
    summary: str


@dataclass(frozen=True, slots=True)
class ChartistLifecycleConfig:
    """Umbrales conservadores de ascenso y degradación automática del Auxiliar Chartista."""

    min_samples_promote: int = 20
    min_net_expectancy_r: float = 0.05
    min_probability_tp: float = 0.52
    rolling_demote_window: int = 10
    min_recent_for_demote: int = 5
    min_directional_samples: int = 8
    high_confidence_prob_floor: float = 0.60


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
    rr_reward: float = 2.0,
    config: ChartistLifecycleConfig | None = None,
) -> ChartistPatternStatus:
    """Evalúa de forma pura si un patrón permanece en Cuarentena, asciende o se degrada por Drift."""
    cfg = config or ChartistLifecycleConfig()
    drift_u = (drift_state or "WARMUP").upper()
    # En R:R 1:2 el punto de equilibrio es 33.3%: exigir 52% fijo bloqueaba patrones rentables (+0.30R con 43.6% WR).
    breakeven_prob = 1.0 / (1.0 + max(1.0, float(rr_reward)))
    eff_min_prob = min(cfg.min_probability_tp, breakeven_prob + 0.03)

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
        and probability_tp >= eff_min_prob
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
    if probability_tp < eff_min_prob:
        missing.append(f"P(TP) {probability_tp*100:.0f}% < {eff_min_prob*100:.0f}%")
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


def evaluate_directional_edge(
    *,
    side: Side,
    side_net_rs: tuple[float, ...],
    config: ChartistLifecycleConfig | None = None,
) -> DirectionalPatternEdge:
    """Evalúa si un patrón tiene ventaja neta real específicamente en COMPRA o en VENTA."""
    cfg = config or ChartistLifecycleConfig()
    n = len(side_net_rs)
    dir_lbl = "COMPRA" if side is Side.BUY else "VENTA"
    if n == 0:
        return DirectionalPatternEdge(
            side=side,
            sample_size=0,
            win_rate=0.50,
            net_expectancy_r=0.0,
            edge_ok=True,
            reason=f"Sin muestra separada para {dir_lbl} aún.",
        )
    wins = sum(1 for r in side_net_rs if r > 0.0)
    wr = wins / n
    mean_r = sum(side_net_rs) / n
    if n < cfg.min_directional_samples:
        return DirectionalPatternEdge(
            side=side,
            sample_size=n,
            win_rate=wr,
            net_expectancy_r=mean_r,
            edge_ok=True,
            reason=f"Muestra {dir_lbl} en calibración ({n}/{cfg.min_directional_samples}).",
        )
    if mean_r <= 0.0:
        return DirectionalPatternEdge(
            side=side,
            sample_size=n,
            win_rate=wr,
            net_expectancy_r=mean_r,
            edge_ok=False,
            reason=(
                f"Lado {dir_lbl} con E[R] neto negativo ({mean_r:+.2f}R, WR {wr * 100:.0f}% en n={n})."
            ),
        )
    return DirectionalPatternEdge(
        side=side,
        sample_size=n,
        win_rate=wr,
        net_expectancy_r=mean_r,
        edge_ok=True,
        reason=f"Lado {dir_lbl} favorable ({mean_r:+.2f}R, WR {wr * 100:.0f}% en n={n}).",
    )


def evaluate_chartist_advisory(
    *,
    symbol: str,
    timeframe: str,
    pattern_id: str,
    pattern_name: str,
    direction: Side,
    status: ChartistPatternStatus,
    side_edge: DirectionalPatternEdge,
    score_probability_tp: float,
    score_expected_r: float,
    market_aligned: bool | None,
    candle_seq: int,
    regime: str = "",
    config: ChartistLifecycleConfig | None = None,
) -> ChartistAdvisory:
    """Decide si el Auxiliar tiene porcentaje alto suficiente para avisar claramente al sistema principal."""
    cfg = config or ChartistLifecycleConfig()
    dir_lbl = "COMPRA" if direction is Side.BUY else "VENTA"

    # Combinar probabilidad histórica del lado (si hay muestra) con el score actual en contexto
    if side_edge.sample_size >= cfg.min_directional_samples:
        eff_prob = 0.55 * side_edge.win_rate + 0.45 * float(score_probability_tp)
        eff_net_r = 0.60 * side_edge.net_expectancy_r + 0.40 * float(score_expected_r)
        eff_n = max(status.sample_size, side_edge.sample_size)
    else:
        eff_prob = 0.50 * status.probability_tp + 0.50 * float(score_probability_tp)
        eff_net_r = (
            0.55 * status.net_expectancy_r + 0.45 * float(score_expected_r)
            if status.sample_size > 0
            else float(score_expected_r)
        )
        eff_n = status.sample_size

    prob_threshold = max(cfg.high_confidence_prob_floor, cfg.min_probability_tp + 0.05)
    has_evidence = status.state == "VALIDADO_ACTIVO" or eff_n >= 15
    # Alta confianza: P(TP) >= 60% con E[R] > +0.05R, O patrón 1:2 validado con ventaja neta fuerte (>= +0.15R y WR >= 42%)
    strong_rr_edge = (
        status.state == "VALIDADO_ACTIVO"
        and eff_prob >= 0.42
        and eff_net_r >= 0.15
    )
    counter_trend_block = (regime or "").strip().lower() == "trending" and market_aligned is False
    high_conf = (
        has_evidence
        and side_edge.edge_ok
        and not counter_trend_block
        and status.drift_state != "DRIFT_DETECTED"
        and ((eff_prob >= prob_threshold and eff_net_r > cfg.min_net_expectancy_r) or strong_rr_edge)
    )

    if market_aligned is True:
        mkt_txt = "a favor del mercado"
    elif market_aligned is False:
        mkt_txt = "contra el sesgo del mercado"
    else:
        mkt_txt = "mercado neutral"

    if high_conf:
        summary = (
            f"AVISO ALTA CONFIANZA · {pattern_name} ({dir_lbl} · {eff_prob * 100:.0f}% · "
            f"{eff_net_r:+.2f}R, n={eff_n}) — {mkt_txt}."
        )
    elif not side_edge.edge_ok:
        summary = (
            f"{pattern_name} ({dir_lbl}) descartado por lado débil: {side_edge.reason}"
        )
    else:
        summary = (
            f"{pattern_name} ({dir_lbl} · {eff_prob * 100:.0f}%) en observación ({mkt_txt})."
        )

    return ChartistAdvisory(
        symbol=symbol.upper(),
        timeframe=timeframe,
        pattern_id=pattern_id,
        pattern_name=pattern_name,
        direction=direction,
        probability_tp=round(max(0.0, min(1.0, eff_prob)), 4),
        net_expectancy_r=round(eff_net_r, 4),
        sample_size=eff_n,
        lifecycle_state=status.state,
        side_edge_ok=side_edge.edge_ok,
        market_aligned=market_aligned,
        high_confidence=high_conf,
        candle_seq=candle_seq,
        summary=summary,
    )
