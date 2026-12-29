"""Duelo Humano vs. Sistema (manual vs. paper) y detector proactivo de sesgos (100% puro)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from trader.domain.journal.context import normalize_origin
from trader.domain.models import TradeRecord


@dataclass(frozen=True, slots=True)
class OriginPerformance:
    origin: str
    total_trades: int
    closed_trades: int
    win_rate_pct: float
    net_pnl: float
    avg_r: float
    plan_adherence_pct: float
    avg_mae_r: float
    avg_mfe_r: float


@dataclass(frozen=True, slots=True)
class DuelReport:
    manual: OriginPerformance
    system: OriginPerformance
    delta_r: float
    diagnostics: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BiasAlert:
    code: str
    severity: Literal["caution", "high"]
    message: str


def _summarize_origin(origin_label: str, trades: Sequence[TradeRecord]) -> OriginPerformance:
    total = len(trades)
    closed = [t for t in trades if t.closed_at is not None and t.r_multiple is not None]
    n_closed = len(closed)
    wins = sum(1 for t in closed if (t.r_multiple or 0.0) > 0.0)
    win_rate = (wins / n_closed) * 100.0 if n_closed > 0 else 0.0
    net_pnl = sum(float(t.pnl or 0.0) for t in closed)
    avg_r = (sum(float(t.r_multiple or 0.0) for t in closed) / n_closed) if n_closed > 0 else 0.0

    disciplined = sum(
        1
        for t in trades
        if not t.error_tags and (t.execution_score is None or t.execution_score >= 4)
    )
    adherence = (disciplined / total) * 100.0 if total > 0 else 100.0

    maes = [float(t.mae_r) for t in closed if t.mae_r is not None]
    mfes = [float(t.mfe_r) for t in closed if t.mfe_r is not None]
    avg_mae = (sum(maes) / len(maes)) if maes else 0.0
    avg_mfe = (sum(mfes) / len(mfes)) if mfes else 0.0

    return OriginPerformance(
        origin=origin_label,
        total_trades=total,
        closed_trades=n_closed,
        win_rate_pct=win_rate,
        net_pnl=net_pnl,
        avg_r=avg_r,
        plan_adherence_pct=adherence,
        avg_mae_r=avg_mae,
        avg_mfe_r=avg_mfe,
    )


def compute_human_vs_system_duel(
    trades: Sequence[TradeRecord],
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> DuelReport:
    """Compara operaciones manuales frente a PaperTrader sin mezclar Gimnasio/Auto-Estudio."""
    filtered: list[TradeRecord] = []
    sym_u = symbol.upper() if symbol else None
    for t in trades:
        if sym_u and t.symbol.upper() != sym_u:
            continue
        if timeframe and t.timeframe != timeframe:
            continue
        filtered.append(t)

    manual_trades = [t for t in filtered if normalize_origin(t.origin) == "manual"]
    paper_trades = [t for t in filtered if normalize_origin(t.origin) == "paper"]

    man_perf = _summarize_origin("manual", manual_trades)
    sys_perf = _summarize_origin("paper", paper_trades)
    delta_r = man_perf.avg_r - sys_perf.avg_r

    diagnostics: list[str] = []

    if man_perf.closed_trades == 0 and sys_perf.closed_trades == 0:
        diagnostics.append(
            "Aún no hay suficientes operaciones cerradas en Manual y Paper para comparar el duelo."
        )
        return DuelReport(
            manual=man_perf,
            system=sys_perf,
            delta_r=0.0,
            diagnostics=tuple(diagnostics),
        )

    if man_perf.closed_trades > 0 and sys_perf.closed_trades > 0:
        if delta_r >= 0.08:
            diagnostics.append(
                f"Tu criterio supera al sistema automático en {delta_r:+.2f}R por operación "
                f"({man_perf.avg_r:+.2f}R vs {sys_perf.avg_r:+.2f}R)."
            )
        elif delta_r <= -0.08:
            diagnostics.append(
                f"El sistema Paper te supera en {abs(delta_r):.2f}R por operación "
                f"({sys_perf.avg_r:+.2f}R vs {man_perf.avg_r:+.2f}R): revisa disciplina y entradas tempranas."
            )
        else:
            diagnostics.append(
                f"Rendimiento parejo entre tú ({man_perf.avg_r:+.2f}R) y el sistema ({sys_perf.avg_r:+.2f}R)."
            )

    # Diagnóstico por sesión comparando manual vs sistema
    man_by_sess: dict[str, list[float]] = defaultdict(list)
    sys_by_sess: dict[str, list[float]] = defaultdict(list)
    for t in manual_trades:
        if t.closed_at is not None and t.r_multiple is not None and t.session:
            man_by_sess[t.session].append(float(t.r_multiple))
    for t in paper_trades:
        if t.closed_at is not None and t.r_multiple is not None and t.session:
            sys_by_sess[t.session].append(float(t.r_multiple))

    for sess, m_rs in man_by_sess.items():
        s_rs = sys_by_sess.get(sess)
        if len(m_rs) >= 2 and s_rs and len(s_rs) >= 2:
            m_avg = sum(m_rs) / len(m_rs)
            s_avg = sum(s_rs) / len(s_rs)
            if m_avg - s_avg >= 0.15:
                diagnostics.append(
                    f"Aportas valor filtrando en {sess} ({m_avg:+.2f}R vs {s_avg:+.2f}R del sistema)."
                )
            elif s_avg - m_avg >= 0.15:
                diagnostics.append(
                    f"En {sess} tu promedio ({m_avg:+.2f}R) queda debajo del sistema ({s_avg:+.2f}R)."
                )

    # Diagnóstico de pérdidas manuales en contra de MTF o en régimen RANGING
    manual_losses = [
        t for t in manual_trades if t.closed_at is not None and (t.r_multiple or 0.0) < 0.0
    ]
    if len(manual_losses) >= 2:
        bad_ctx = sum(
            1
            for t in manual_losses
            if t.mtf_aligned is False or t.regime.lower() == "ranging"
        )
        if bad_ctx / len(manual_losses) >= 0.50:
            diagnostics.append(
                f"Tus pérdidas se concentran entrando contra MTF o en régimen RANGING "
                f"({bad_ctx} de {len(manual_losses)} pérdidas manuales)."
            )

    # Diagnóstico de MAE/MFE: salidas prematuras (MFE alto pero resultado flojo)
    if man_perf.closed_trades >= 3 and man_perf.avg_mfe_r >= 1.5 and man_perf.avg_r < 0.5:
        diagnostics.append(
            f"Tus operaciones llegan en promedio a +{man_perf.avg_mfe_r:.2f}R (MFE) pero cierran "
            f"en {man_perf.avg_r:+.2f}R: revisa si estás cerrando tarde o dejando devolver ganancias."
        )

    return DuelReport(
        manual=man_perf,
        system=sys_perf,
        delta_r=delta_r,
        diagnostics=tuple(diagnostics),
    )


def detect_behavioral_biases(
    trades: Sequence[TradeRecord],
    *,
    current_hour_utc: int | None = None,
) -> tuple[BiasAlert, ...]:
    """Cruza etiquetas emocionales, rachas recientes y franjas horarias para avisar proactivamente."""
    manual = sorted(
        (t for t in trades if normalize_origin(t.origin) == "manual"),
        key=lambda t: t.opened_at,
    )
    if not manual:
        return ()

    alerts: list[BiasAlert] = []
    tag_counts: Counter[str] = Counter()
    for t in manual:
        for tag in t.error_tags:
            tag_counts[tag.strip()] += 1

    # 1. Racha reciente (pérdidas o euforia por ganancias) cruzada con FOMO / Sobreoperar
    closed = [t for t in manual if t.closed_at is not None and t.r_multiple is not None]
    loss_streak = 0
    win_streak = 0
    for t in reversed(closed):
        r = float(t.r_multiple or 0.0)
        if r < 0.0:
            if win_streak > 0:
                break
            loss_streak += 1
        elif r > 0.0:
            if loss_streak > 0:
                break
            win_streak += 1
        else:
            break

    emo_hits = tag_counts["FOMO"] + tag_counts["Sobreoperar"] + tag_counts["Entrada tardía"]
    if loss_streak >= 2 and emo_hits >= 1:
        alerts.append(
            BiasAlert(
                code="revenge_fomo_streak",
                severity="high",
                message=(
                    f"Zona de riesgo emocional: llevas {loss_streak} pérdidas seguidas y registras "
                    f"{emo_hits} etiquetas de FOMO/Sobreoperar. Tómate una pausa antes de volver a entrar."
                ),
            )
        )
    elif win_streak >= 3 and (tag_counts["Sobreoperar"] >= 1 or tag_counts["FOMO"] >= 1):
        alerts.append(
            BiasAlert(
                code="overconfidence_streak",
                severity="caution",
                message=(
                    f"Racha de {win_streak} ganancias seguidas con historial de FOMO/Sobreoperar: "
                    "mantén tu riesgo fijo y evita entrar sin 4/4 confluencias."
                ),
            )
        )

    # 2. Patrón repetido de ampliar SL ("Moví el SL")
    moved_sl = tag_counts["Moví el SL"]
    if moved_sl >= 2:
        alerts.append(
            BiasAlert(
                code="repeated_sl_widening",
                severity="high",
                message=(
                    f"Sesgo detectado: marcaste 'Moví el SL' {moved_sl} veces recientemente. "
                    "Activa el Candado disciplinario en Configuración para proteger tu riesgo."
                ),
            )
        )

    # 3. Horario vulnerable en la hora UTC actual
    if current_hour_utc is not None:
        hour_closed = [
            t for t in closed if t.hour_utc is not None and int(t.hour_utc) == int(current_hour_utc)
        ]
        if len(hour_closed) >= 2:
            h_avg = sum(float(t.r_multiple or 0.0) for t in hour_closed) / len(hour_closed)
            if h_avg <= -0.5:
                alerts.append(
                    BiasAlert(
                        code="vulnerable_hour",
                        severity="caution",
                        message=(
                            f"Franja horaria vulnerable ({current_hour_utc:02d}:00 UTC): "
                            f"promedias {h_avg:+.2f}R en {len(hour_closed)} operaciones a esta hora."
                        ),
                    )
                )

    return tuple(alerts)
