"""Lógica pura de decisión, histéresis de régimen y freno automático para Auto (Solo Paper)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from trader.domain.learning.models import (
    AutoPilotConfig,
    AutoPilotDecision,
    DriftStatus,
    SignalScore,
)
from trader.domain.models import MarketType
from trader.domain.regime.classifier import MarketRegime
from trader.domain.strategies.recommender import GroupMetadata, StrategyRecommender


@dataclass(slots=True)
class AutoPilotState:
    """Estado interno acotado del piloto automático (solo en memoria del hilo de datos)."""

    enabled: bool = False
    braked: bool = False
    brake_reason: str = ""
    consecutive_losses: int = 0
    pending_regime: str = ""
    pending_regime_streak: int = 0
    last_switch_reason: str = ""
    idle_symbol: str = ""
    idle_closed_candles: int = 0
    sync_playbook_on_symbol: str = ""


def evaluate_safety_brake(
    *,
    consecutive_losses: int,
    drift: DriftStatus | None,
    config: AutoPilotConfig,
) -> tuple[bool, str]:
    """Determina si debe activarse el freno de emergencia automático."""
    if consecutive_losses >= max(1, config.max_consecutive_losses):
        return (
            True,
            f"Freno automático: {consecutive_losses} pérdidas seguidas en Paper "
            f"(límite configurado: {config.max_consecutive_losses}).",
        )
    if drift is not None and drift.state == "DRIFT_DETECTED":
        return (
            True,
            f"Freno automático por Drift: {drift.reason}",
        )
    return False, ""


def evaluate_autopilot_entry(
    *,
    score: SignalScore,
    stop_loss: float,
    take_profit: float,
    config: AutoPilotConfig,
    drift: DriftStatus | None = None,
    consecutive_losses: int = 0,
    open_positions_count: int = 0,
) -> AutoPilotDecision:
    """Decide si una señal 4/4 se ejecuta en PaperTrader o se envía a Modo Sombra."""
    braked, brake_reason = evaluate_safety_brake(
        consecutive_losses=consecutive_losses,
        drift=drift,
        config=config,
    )
    if braked:
        return AutoPilotDecision(
            allow_entry=False,
            action="BRAKED",
            reason=brake_reason,
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=0.0,
        )

    # Tope global O(1) de posiciones abiertas simultáneas en Auto
    max_open = max(1, int(config.max_open_positions))
    if open_positions_count >= max_open:
        return AutoPilotDecision(
            allow_entry=False,
            action="SEND_TO_SHADOW",
            reason=f"cupo global {open_positions_count}/{max_open} posiciones abiertas",
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=0.0,
        )

    # En Warmup permitimos operar en Paper con tamaño conservador para recopilar muestra real
    if score.source == "warmup":
        return AutoPilotDecision(
            allow_entry=True,
            action="EXECUTE_PAPER",
            reason=(
                f"Modo Warmup ({score.sample_size} muestras): ejecutando en Paper con riesgo "
                f"conservador ({score.risk_multiplier:.2f}×) para calibrar la membrana."
            ),
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=min(0.75, score.risk_multiplier),
        )

    if score.probability_tp >= config.min_probability and score.expected_r > 0.0:
        return AutoPilotDecision(
            allow_entry=True,
            action="EXECUTE_PAPER",
            reason=(
                f"Aprobada por Criterio IA: P(TP) {score.probability_tp * 100:.0f}% "
                f"(≥ {config.min_probability * 100:.0f}%), E[R] {score.expected_r:+.2f}R."
            ),
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=score.risk_multiplier,
        )

    return AutoPilotDecision(
        allow_entry=False,
        action="SEND_TO_SHADOW",
        reason=(
            f"Enviada a Modo Sombra: P(TP) {score.probability_tp * 100:.0f}% "
            f"(umbral {config.min_probability * 100:.0f}%) · E[R] {score.expected_r:+.2f}R."
        ),
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_multiplier=0.0,
    )


def select_playbook_for_regime(
    *,
    new_regime: str,
    market: MarketType,
    timeframe: str,
    groups_metadata: Sequence[GroupMetadata],
    validated_group_ids: frozenset[str] = frozenset(),
) -> tuple[str, str] | None:
    """Devuelve (group_id, group_name) óptimo y compatible para el régimen dado, o None."""
    reg_norm = (new_regime or "").strip().lower()
    if not reg_norm or reg_norm == "unknown" or not groups_metadata:
        return None
    try:
        regime_enum = MarketRegime(reg_norm)
    except ValueError:
        return None
    if regime_enum is MarketRegime.VOLATILE:
        return None

    has_real_volume = market is MarketType.CRYPTO
    recommender = StrategyRecommender(groups_metadata)
    ranked = recommender.recommend_all(
        market=market,
        has_real_volume=has_real_volume,
        timeframe=timeframe,
        regime=regime_enum,
        include_experimental=False,
    )
    meta_by_id = {g.id: g for g in groups_metadata}
    eligible = [
        r
        for r in ranked
        if not (meta_by_id[r.group_id].requires_real_volume and not has_real_volume)
        and r.status.value in ("recomendado", "cautela")
    ]
    if not eligible:
        return None

    # Priorizar Playbooks marcados como VALIDADO por el Auto-Estudio dentro de los elegibles
    eligible.sort(
        key=lambda r: (
            0 if r.status.value == "recomendado" else 1,
            0 if r.group_id in validated_group_ids else 1,
            -r.score,
        )
    )
    best = eligible[0]
    best_meta = meta_by_id.get(best.group_id)
    return best.group_id, (best_meta.name if best_meta is not None else best.group_id)


def evaluate_playbook_switch(
    *,
    state: AutoPilotState,
    current_group_id: str,
    new_regime: str,
    market: MarketType,
    timeframe: str,
    has_open_position: bool,
    config: AutoPilotConfig,
    groups_metadata: Sequence[GroupMetadata],
    validated_group_ids: frozenset[str] = frozenset(),
) -> tuple[str | None, str]:
    """Evalúa cambio de Playbook con histéresis de N velas cerradas (nunca cambia TF ni con trade abierto)."""
    if not config.allow_playbook_switch or has_open_position or not groups_metadata:
        return None, ""

    reg_norm = (new_regime or "").strip().lower()
    if not reg_norm or reg_norm == "unknown":
        return None, ""

    if reg_norm == state.pending_regime:
        state.pending_regime_streak += 1
    else:
        state.pending_regime = reg_norm
        state.pending_regime_streak = 1

    req = max(1, config.hysteresis_candles)
    if state.pending_regime_streak < req:
        return None, ""

    chosen = select_playbook_for_regime(
        new_regime=reg_norm,
        market=market,
        timeframe=timeframe,
        groups_metadata=groups_metadata,
        validated_group_ids=validated_group_ids,
    )
    if chosen is None:
        return None, ""

    best_gid, best_name = chosen
    if best_gid == current_group_id:
        return None, ""

    val_tag = " (Validado en Auto-Estudio)" if best_gid in validated_group_ids else ""
    streak_used = state.pending_regime_streak
    state.pending_regime = ""
    state.pending_regime_streak = 0
    reason = (
        f"{streak_used} vela{'s' if streak_used != 1 else ''} cerrada{'s' if streak_used != 1 else ''} "
        f"en régimen {reg_norm.upper()}{val_tag} (temporalidad {timeframe} fija)."
    )
    state.last_switch_reason = f"AUTO CAMBIO · {best_name} — {reason}"
    return best_gid, reason
