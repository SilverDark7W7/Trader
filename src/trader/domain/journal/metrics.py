"""Lógica pura del diario de trading: cálculo de R/PnL, veredicto diario y Anti-Tilt."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, date, datetime

from trader.domain.events import AntiTiltAlert
from trader.domain.models import DailyReview, DayVerdict, Side, TradeRecord

DEFAULT_TILT_TAGS: frozenset[str] = frozenset({"FOMO", "Sobreoperar"})


def compute_friction_r(
    entry_price: float,
    stop_loss: float,
    *,
    fee_bps_per_side: float = 0.0,
    spread_bps: float = 0.0,
) -> tuple[float, float]:
    """Devuelve (total_friction_pct, friction_r) para comisión ida/vuelta + spread en O(1)."""
    total_friction_pct = (2.0 * max(0.0, float(fee_bps_per_side)) + max(0.0, float(spread_bps))) / 10_000.0
    if entry_price <= 0.0 or total_friction_pct <= 0.0:
        return total_friction_pct, 0.0
    sl_dist_pct = abs(entry_price - stop_loss) / entry_price
    if sl_dist_pct <= 1e-9:
        return total_friction_pct, 0.0
    return total_friction_pct, total_friction_pct / sl_dist_pct


def calculate_trade_outcome(
    side: Side,
    entry_price: float,
    stop_loss: float,
    exit_price: float,
    risk_amount: float = 100.0,
    *,
    fee_bps_per_side: float = 0.0,
    spread_bps: float = 0.0,
    original_stop_loss: float | None = None,
) -> tuple[float, float]:
    """Calcula (pnl_neto, r_multiple_neto) descontando comisiones ida/vuelta + spread si aplican."""
    ref_sl = original_stop_loss if (original_stop_loss is not None and original_stop_loss > 0.0) else stop_loss
    risk_dist = abs(entry_price - ref_sl)
    if risk_dist <= 0.0:
        return 0.0, 0.0
    price_diff = (exit_price - entry_price) if side is Side.BUY else (entry_price - exit_price)
    gross_r = price_diff / risk_dist
    _f_pct, friction_r = compute_friction_r(
        entry_price,
        ref_sl,
        fee_bps_per_side=fee_bps_per_side,
        spread_bps=spread_bps,
    )
    net_r = gross_r - friction_r
    pnl = net_r * risk_amount
    return pnl, net_r


def aggregate_error_counts(trades: Sequence[TradeRecord]) -> tuple[tuple[str, int], ...]:
    """Cuenta y ordena de mayor a menor las etiquetas de error registradas."""
    counter: Counter[str] = Counter()
    for trade in trades:
        for tag in trade.error_tags:
            cleaned = tag.strip()
            if cleaned:
                counter[cleaned] += 1
    return tuple(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def _is_plan_respected(trade: TradeRecord) -> bool:
    if trade.error_tags:
        return False
    if trade.execution_score is not None and trade.execution_score < 4:
        return False
    return True


def _classify_day_verdict(
    total_trades: int,
    net_pnl: float,
    avg_r: float,
    plan_adherence_pct: float,
) -> DayVerdict:
    if total_trades == 0:
        return DayVerdict.FAIR
    if plan_adherence_pct >= 80.0 and (avg_r > 0.0 or net_pnl > 0.0):
        return DayVerdict.EXCELLENT
    if plan_adherence_pct >= 70.0 or (net_pnl > 0.0 and plan_adherence_pct >= 50.0):
        return DayVerdict.GOOD
    if plan_adherence_pct >= 40.0:
        return DayVerdict.FAIR
    return DayVerdict.BAD


def compute_daily_review(
    review_date: date,
    trades: Sequence[TradeRecord],
    reflection: str = "",
    improvement_action: str = "",
) -> DailyReview:
    """Genera las métricas automáticas y el veredicto de '¿Hoy fue un buen día?'."""
    total = len(trades)
    closed = [t for t in trades if t.pnl is not None or t.r_multiple is not None]
    wins = sum(1 for t in closed if (t.pnl or 0.0) > 0.0)
    win_rate = (wins / len(closed)) * 100.0 if closed else 0.0
    net_pnl = sum((t.pnl or 0.0) for t in closed)
    r_vals = [t.r_multiple for t in closed if t.r_multiple is not None]
    avg_r = sum(r_vals) / len(r_vals) if r_vals else 0.0

    respected = sum(1 for t in trades if _is_plan_respected(t))
    adherence = (respected / total) * 100.0 if total > 0 else 100.0
    verdict = _classify_day_verdict(total, net_pnl, avg_r, adherence)

    return DailyReview(
        review_date=review_date,
        total_trades=total,
        win_rate=win_rate,
        net_pnl=net_pnl,
        avg_r=avg_r,
        plan_adherence_pct=adherence,
        verdict=verdict,
        top_errors=aggregate_error_counts(trades),
        reflection=reflection,
        improvement_action=improvement_action,
    )


def evaluate_anti_tilt(
    trades: Sequence[TradeRecord],
    *,
    consecutive_losses_limit: int = 3,
    tilt_tags: frozenset[str] = DEFAULT_TILT_TAGS,
    now: datetime | None = None,
) -> AntiTiltAlert | None:
    """Detecta racha de pérdidas seguidas o etiquetas emocionales repetidas en la sesión."""
    ordered = sorted(trades, key=lambda t: t.opened_at)
    closed = [t for t in ordered if t.pnl is not None or t.r_multiple is not None]

    consecutive_losses = 0
    for trade in reversed(closed):
        is_loss = (trade.pnl is not None and trade.pnl < 0.0) or (
            trade.r_multiple is not None and trade.r_multiple < 0.0
        )
        if is_loss:
            consecutive_losses += 1
        else:
            break

    session_tilt_flags: list[str] = []
    for trade in ordered:
        for tag in trade.error_tags:
            if tag in tilt_tags:
                session_tilt_flags.append(tag)

    reasons: list[str] = []
    if consecutive_losses_limit > 0 and consecutive_losses >= consecutive_losses_limit:
        reasons.append(f"{consecutive_losses} pérdidas seguidas")
    if len(session_tilt_flags) >= 2:
        unique_flags = ", ".join(sorted(set(session_tilt_flags)))
        reasons.append(f"patrón emocional repetido ({unique_flags})")

    if not reasons:
        return None

    return AntiTiltAlert(
        triggered_at=now or datetime.now(tz=UTC),
        reason="Pausa recomendada: " + " y ".join(reasons),
        consecutive_losses=consecutive_losses,
        session_flags=tuple(sorted(set(session_tilt_flags))),
    )
