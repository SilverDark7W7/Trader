"""Motor puro O(1) de Riesgo Dinámico por Convicción (Meta-Labeling + Control de Drawdown).

100% Python puro en domain/ (< 1 µs, cero I/O):
- Reduce riesgo automáticamente en WARMUP (0.75×), contradicción del Auxiliar Chartista (0.75×)
  y racha perdedora reciente (1 SL => 0.75×, 2 SL => 0.50×).
- Escala a Alta Convicción (1.25×, máx. 2.5%) únicamente cuando TODO alinea:
  CALIBRADO sin Drift + 0 pérdidas seguidas + MTF a favor + E[R] neto >= 0.20 + refuerzo Chartista o Taker.
- Impone un techo duro de riesgo vivo simultáneo (default 4.0%), descontando como 0.0% cualquier
  posición abierta cuyo SL ya cubra entrada + fricción (Auto-BE neto o trailing en ganancia).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ChartistAlignment = Literal["SUPPORT", "NEUTRAL", "CONTRADICT"]
RiskTier = Literal["HIGH_CONVICTION", "STANDARD", "CAUTION", "DRAWDOWN_THROTTLE", "FIXED", "BLOCKED_CAP"]


@dataclass(frozen=True, slots=True)
class DynamicRiskConfig:
    enabled: bool = True
    min_risk_pct: float = 1.0
    max_risk_pct: float = 2.5
    max_total_open_risk_pct: float = 4.0


@dataclass(frozen=True, slots=True)
class DynamicRiskDecision:
    accepted: bool
    effective_risk_pct: float
    multiplier: float
    tier: RiskTier
    reasons: tuple[str, ...]
    reject_reason: str = ""
    clipped_by_portfolio_cap: bool = False

    @property
    def summary(self) -> str:
        if not self.accepted:
            return self.reject_reason
        r_txt = "; ".join(self.reasons) if self.reasons else "riesgo estándar"
        return f"Riesgo {self.effective_risk_pct:.2f}% ({self.multiplier:.2f}× · {self.tier}): {r_txt}"


def compute_dynamic_risk_pct(
    *,
    base_risk_pct: float,
    is_warmup: bool,
    is_drift: bool = False,
    probability_tp: float = 0.50,
    expected_r_net: float = 0.0,
    mtf_aligned: bool | None = None,
    chartist_alignment: ChartistAlignment = "NEUTRAL",
    taker_imbalance: float = 0.0,
    oi_change_pct: float = 0.0,
    consecutive_losses: int = 0,
    open_live_risk_pct: float = 0.0,
    config: DynamicRiskConfig | None = None,
) -> DynamicRiskDecision:
    """Calcula el % de riesgo efectivo y verifica el techo duro de riesgo vivo simultáneo."""
    cfg = config or DynamicRiskConfig()
    base = max(0.1, float(base_risk_pct))
    min_r = max(0.25, float(cfg.min_risk_pct))
    max_r = max(min_r, float(cfg.max_risk_pct))
    cap_r = max(0.5, float(cfg.max_total_open_risk_pct))
    live_r = max(0.0, float(open_live_risk_pct))

    reasons: list[str] = []
    if not cfg.enabled:
        eff = base
        tier: RiskTier = "FIXED"
        reasons.append(f"riesgo fijo {base:.2f}%")
    else:
        mult = 1.0
        penalized = False

        if is_warmup:
            mult *= 0.75
            penalized = True
            reasons.append("Warmup (0.75×)")

        if is_drift:
            mult *= 0.75
            penalized = True
            reasons.append("Drift activo (0.75×)")

        if chartist_alignment == "CONTRADICT":
            mult *= 0.75
            penalized = True
            reasons.append("Auxiliar Chartista advierte giro (0.75×)")

        if consecutive_losses >= 2:
            mult = min(mult, 0.50)
            penalized = True
            reasons.append(f"Control Drawdown ({consecutive_losses} SL seguidos → 0.50×)")
        elif consecutive_losses == 1:
            mult = min(mult, 0.75)
            penalized = True
            reasons.append("Control Drawdown (1 SL reciente → 0.75×)")

        has_reinforcement = (chartist_alignment == "SUPPORT") or (float(taker_imbalance) >= 0.25)
        high_conv = (
            (not penalized)
            and (not is_warmup)
            and (not is_drift)
            and consecutive_losses == 0
            and (mtf_aligned is True)
            and (float(expected_r_net) >= 0.20)
            and has_reinforcement
        )

        if high_conv:
            mult = 1.25
            tier = "HIGH_CONVICTION"
            ref_parts: list[str] = []
            if chartist_alignment == "SUPPORT":
                ref_parts.append("confluencia Chartista VALIDADO")
            if float(taker_imbalance) >= 0.25:
                ref_parts.append(f"Taker +{taker_imbalance:.2f}")
            if float(oi_change_pct) >= 1.0:
                ref_parts.append(f"OI +{oi_change_pct:.1f}%")
            reasons.append(
                f"Alta convicción (Calibrado + MTF + E[R] {expected_r_net:+.2f}R + {', '.join(ref_parts)})"
            )
        elif consecutive_losses >= 1:
            tier = "DRAWDOWN_THROTTLE"
        elif penalized:
            tier = "CAUTION"
        else:
            tier = "STANDARD"
            reasons.append(f"Calibrado estándar (P={probability_tp * 100:.0f}%, E[R] {expected_r_net:+.2f}R)")

        eff = max(min_r, min(max_r, base * mult))

    # Techo duro de riesgo vivo simultáneo en toda la cuenta (posiciones en Auto-BE cuentan 0.0%)
    remaining = max(0.0, cap_r - live_r)
    clipped = False
    if eff > remaining + 1e-9:
        if remaining < 0.5 - 1e-9:
            return DynamicRiskDecision(
                accepted=False,
                effective_risk_pct=0.0,
                multiplier=0.0,
                tier="BLOCKED_CAP",
                reasons=tuple(reasons),
                reject_reason=(
                    f"Tope de riesgo vivo simultáneo ({cap_r:.1f}%) alcanzado "
                    f"(riesgo vivo actual {live_r:.2f}%, cupo libre {remaining:.2f}%)"
                ),
                clipped_by_portfolio_cap=True,
            )
        eff = round(remaining, 4)
        clipped = True
        reasons.append(f"recortado al cupo de riesgo vivo ({eff:.2f}% / máx {cap_r:.1f}%)")

    eff_r = round(eff, 4)
    eff_mult = round(eff_r / base, 4)
    return DynamicRiskDecision(
        accepted=True,
        effective_risk_pct=eff_r,
        multiplier=eff_mult,
        tier=tier,
        reasons=tuple(reasons),
        clipped_by_portfolio_cap=clipped,
    )
