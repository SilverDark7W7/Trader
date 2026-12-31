"""Lógica pura de decisión, histéresis de régimen y freno automático para Auto (Solo Paper)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from trader.domain.journal.metrics import compute_friction_r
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
    sl_cooldown_by_symbol: dict[str, int] = field(default_factory=dict)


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
    entry_price: float = 0.0,
    market: MarketType = MarketType.CRYPTO,
    same_side_open_count: int = 0,
    side_label: str = "",
    sl_cooldown_remaining: int = 0,
    symbol: str = "",
    timeframe: str = "",
    regime: str = "",
    mtf_aligned: bool | None = None,
    funding_rate_bps: float = 0.0,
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

    # 1) Tope global O(1) de posiciones abiertas simultáneas en Auto
    max_open = max(1, int(config.max_open_positions))
    if open_positions_count >= max_open:
        return AutoPilotDecision(
            allow_entry=False,
            action="SEND_TO_SHADOW",
            reason=f"cupo global {open_positions_count}/{max_open} posiciones abiertas",
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=0.0,
            skip_category="cap",
        )

    # 2) Cooldown tras SL reciente en el mismo símbolo
    if sl_cooldown_remaining > 0:
        sym_txt = symbol.upper() if symbol else "Par"
        total_cd = max(sl_cooldown_remaining, int(config.sl_cooldown_candles))
        return AutoPilotDecision(
            allow_entry=False,
            action="SEND_TO_SHADOW",
            reason=f"{sym_txt} esperando {sl_cooldown_remaining}/{total_cd} velas tras SL",
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=0.0,
            skip_category="cooldown",
        )

    # 3) Protección contra correlación en la misma dirección dentro del mercado
    max_same = max(1, int(config.max_same_side_positions))
    if same_side_open_count >= max_same:
        side_txt = side_label.upper() if side_label else "operaciones"
        mkt_txt = "Cripto" if market is MarketType.CRYPTO else "Forex"
        return AutoPilotDecision(
            allow_entry=False,
            action="SEND_TO_SHADOW",
            reason=f"Máx. {max_same} {side_txt} abiertas en {mkt_txt}",
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=0.0,
            skip_category="correlation",
        )

    # 3b) Filtro Anti-Contra-MTF en tendencia fuerte (evita la causa #1 de pérdidas: CONTRA_MTF)
    if (
        config.block_counter_mtf_trending
        and (regime or "").strip().lower() == "trending"
        and mtf_aligned is False
    ):
        ctx_lbl = f"{symbol.upper()} {timeframe}".strip() or "señal"
        side_txt = side_label.upper() if side_label else "entrada"
        return AutoPilotDecision(
            allow_entry=False,
            action="SEND_TO_SHADOW",
            reason=f"{ctx_lbl}: {side_txt} bloqueada por ir CONTRA MTF en régimen TRENDING",
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=0.0,
            skip_category="mtf",
        )

    # 3c) Filtro Anti-Crowding Extremo de Futuros (solo extremos severos >= 8 bps en el mismo lado)
    if (
        config.futures_context_enabled
        and config.block_extreme_funding_crowding
        and market is MarketType.CRYPTO
        and side_label
    ):
        thr = max(1.0, float(config.extreme_funding_bps_threshold))
        side_u = side_label.strip().upper()
        crowded = (
            (side_u == "BUY" and funding_rate_bps >= thr)
            or (side_u == "SELL" and funding_rate_bps <= -thr)
        )
        if crowded:
            ctx_lbl = f"{symbol.upper()} {timeframe}".strip() or "señal"
            return AutoPilotDecision(
                allow_entry=False,
                action="SEND_TO_SHADOW",
                reason=(
                    f"{ctx_lbl}: Funding extremo en contra "
                    f"({funding_rate_bps:+.1f} bps para {side_u}, máx. ±{thr:.1f} bps)"
                ),
                stop_loss=stop_loss,
                take_profit=take_profit,
                risk_multiplier=0.0,
                skip_category="futures",
            )

    # 4) Filtro Anti-Fricción O(1): descontar comisiones ida/vuelta + spread en R
    friction_r = 0.0
    if entry_price > 0.0 and stop_loss > 0.0:
        eff_fee = config.fee_bps_per_side if market is MarketType.CRYPTO else 0.0
        _fp, friction_r = compute_friction_r(
            entry_price,
            stop_loss,
            fee_bps_per_side=eff_fee,
            spread_bps=config.spread_bps,
        )
        max_fr = max(0.05, float(config.max_friction_r))
        if friction_r > max_fr:
            ctx_lbl = f"{symbol.upper()} {timeframe}".strip() or "señal"
            return AutoPilotDecision(
                allow_entry=False,
                action="SEND_TO_SHADOW",
                reason=(
                    f"{ctx_lbl}: comisiones consumen {friction_r:.2f}R "
                    f"(máx. {max_fr:.2f}R)"
                ),
                stop_loss=stop_loss,
                take_profit=take_profit,
                risk_multiplier=0.0,
                skip_category="friction",
            )

    net_expected_r = score.expected_r - friction_r

    # 5) En Warmup permitimos operar en Paper con tamaño conservador si pasó anti-fricción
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

    # 6) En Calibrado exigir esperanza NETA positiva tras descontar fricción
    if friction_r > 0.0 and net_expected_r <= 0.0:
        ctx_lbl = f"{symbol.upper()} {timeframe}".strip() or "señal"
        return AutoPilotDecision(
            allow_entry=False,
            action="SEND_TO_SHADOW",
            reason=(
                f"{ctx_lbl}: esperanza neta {net_expected_r:+.2f}R "
                f"(bruta {score.expected_r:+.2f}R − fricción {friction_r:.2f}R)"
            ),
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_multiplier=0.0,
            skip_category="friction",
        )

    if score.probability_tp >= config.min_probability and net_expected_r > 0.0:
        return AutoPilotDecision(
            allow_entry=True,
            action="EXECUTE_PAPER",
            reason=(
                f"Aprobada por Criterio IA: P(TP) {score.probability_tp * 100:.0f}% "
                f"(≥ {config.min_probability * 100:.0f}%), E[R] neto {net_expected_r:+.2f}R."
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
            f"(umbral {config.min_probability * 100:.0f}%) · E[R] neto {net_expected_r:+.2f}R."
        ),
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_multiplier=0.0,
        skip_category="score",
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
