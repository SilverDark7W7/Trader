"""Generador puro de propuestas supervisadas (Auto-Tuner sin mutar YAML automáticamente)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime

from trader.domain.learning.models import TradeAutopsy, TuningProposal


def generate_tuning_proposals(
    autopsies: Sequence[TradeAutopsy],
    *,
    symbol: str,
    timeframe: str,
    strategy_group_id: str = "",
    min_evidence: int = 15,
    now: datetime | None = None,
) -> list[TuningProposal]:
    """Detecta patrones de fallo repetidos con muestra mínima y genera tarjetas de propuesta."""
    ts = now or datetime.now(tz=UTC)
    sym = symbol.upper()
    filtered = [
        a
        for a in autopsies
        if a.symbol.upper() == sym
        and a.timeframe == timeframe
        and (not strategy_group_id or a.strategy_group_id == strategy_group_id)
    ]
    total = len(filtered)
    if total < min_evidence:
        return []

    counts = Counter(a.cause_code for a in filtered)
    losses = [a for a in filtered if a.cause_code != "GANANCIA_PLAN"]
    loss_total = max(1, len(losses))
    gid = strategy_group_id or (filtered[-1].strategy_group_id if filtered else "impulso_rapido")
    proposals: list[TuningProposal] = []

    # 1) Barridas de mecha repetidas -> sugerir ampliar multiplicador SL ATR
    mecha_n = counts.get("BARRIDA_MECHA", 0)
    if mecha_n >= 4 and (mecha_n / loss_total) >= 0.30:
        avg_mae_atr = sum(a.metrics.get("mae_atr", 1.2) for a in filtered if a.cause_code == "BARRIDA_MECHA") / mecha_n
        suggested_mult = round(min(2.2, max(1.4, avg_mae_atr + 0.30)), 2)
        proposals.append(
            TuningProposal(
                proposal_id=f"prop:{sym}:{timeframe}:{gid}:sl_atr",
                symbol=sym,
                timeframe=timeframe,
                strategy_group_id=gid,
                title=f"Ampliar SL sugerido a {suggested_mult:.2f}× ATR en {sym} {timeframe}",
                rationale=(
                    f"{mecha_n} de {len(losses)} pérdidas ({mecha_n / loss_total * 100:.0f}%) fueron "
                    f"BARRIDA_MECHA en una muestra de {total} operaciones. Dar más margen contra mechas "
                    "evita salidas prematuras."
                ),
                evidence_count=total,
                suggested_change={"default_sl_atr_mult": suggested_mult},
                status="PENDING",
                created_at=ts,
            )
        )

    # 2) Pérdidas recurrentes contra MTF -> sugerir exigir alineación o elevar umbral
    mtf_n = counts.get("CONTRA_MTF", 0)
    if mtf_n >= 4 and (mtf_n / loss_total) >= 0.25:
        proposals.append(
            TuningProposal(
                proposal_id=f"prop:{sym}:{timeframe}:{gid}:mtf_guard",
                symbol=sym,
                timeframe=timeframe,
                strategy_group_id=gid,
                title=f"Exigir cautela estricta contra MTF en {sym} {timeframe}",
                rationale=(
                    f"{mtf_n} pérdidas ({mtf_n / loss_total * 100:.0f}%) ocurrieron operando en contra "
                    f"de la temporalidad superior (muestra={total}). Elevar el umbral Auto a 58% filtra entradas contra-tendencia."
                ),
                evidence_count=total,
                suggested_change={"auto_min_probability": 0.58, "require_mtf_alignment": True},
                status="PENDING",
                created_at=ts,
            )
        )

    # 3) Régimen inadecuado frecuente -> sugerir activar cambio automático de Playbook
    reg_n = counts.get("REGIMEN_INADECUADO", 0)
    if reg_n >= 4 and (reg_n / loss_total) >= 0.25:
        proposals.append(
            TuningProposal(
                proposal_id=f"prop:{sym}:{timeframe}:{gid}:regime_switch",
                symbol=sym,
                timeframe=timeframe,
                strategy_group_id=gid,
                title=f"Activar rotación automática de Playbook por régimen en {sym}",
                rationale=(
                    f"{reg_n} pérdidas ({reg_n / loss_total * 100:.0f}%) se produjeron usando el Playbook "
                    "en un régimen incompatible (ej. tendencial en RANGO). La rotación con histéresis de 3 velas reduce este error."
                ),
                evidence_count=total,
                suggested_change={"auto_allow_playbook_switch": True},
                status="PENDING",
                created_at=ts,
            )
        )

    # 4) Falsas rupturas / sesión débil
    weak_n = counts.get("SESION_DEBIL", 0) + counts.get("FALSA_RUPTURA", 0)
    if weak_n >= 5 and (weak_n / loss_total) >= 0.35:
        proposals.append(
            TuningProposal(
                proposal_id=f"prop:{sym}:{timeframe}:{gid}:filter_prob",
                symbol=sym,
                timeframe=timeframe,
                strategy_group_id=gid,
                title=f"Subir exigencia de filtro adaptativo a 56% en {sym} {timeframe}",
                rationale=(
                    f"Se registraron {weak_n} pérdidas por falsa ruptura o sesión débil "
                    f"({weak_n / loss_total * 100:.0f}% de las pérdidas en {total} ops). "
                    "Un umbral más selectivo filtra entradas sin impulso."
                ),
                evidence_count=total,
                suggested_change={"auto_min_probability": 0.56},
                status="PENDING",
                created_at=ts,
            )
        )

    return proposals
