"""Lógica pura e inmutable para cálculo, validación, auditoría y toque de SL/TP."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from trader.domain.models import Candle, Side


class HitLevel(str, Enum):
    SL = "SL"
    TP = "TP"


class SlAdjustmentKind(str, Enum):
    UNCHANGED = "unchanged"
    WIDENED = "widened"
    PROTECTED = "protected"
    BREAKEVEN = "breakeven"


@dataclass(frozen=True, slots=True)
class LevelsValidation:
    valid: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class LevelsSummary:
    side: Side
    entry_price: float
    stop_loss: float
    take_profit: float
    sl_distance: float
    tp_distance: float
    sl_pct: float
    tp_pct: float
    rr_ratio: float
    valid: bool
    error: str = ""


@dataclass(frozen=True, slots=True)
class SlAdjustmentAudit:
    kind: SlAdjustmentKind
    note: str
    suggest_error_tag: str | None = None


def validate_sl_tp(
    side: Side,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    *,
    allow_breakeven_or_profit_sl: bool = False,
) -> LevelsValidation:
    """Valida que SL y TP estén del lado correcto según BUY/SELL."""
    if entry_price <= 0.0:
        return LevelsValidation(False, "El precio de entrada debe ser mayor que 0.")
    if stop_loss <= 0.0 or take_profit <= 0.0:
        return LevelsValidation(False, "SL y TP deben ser mayores que 0.")

    if side is Side.BUY:
        if take_profit <= entry_price:
            return LevelsValidation(
                False, "En COMPRA el Take Profit debe estar por encima de la entrada."
            )
        if allow_breakeven_or_profit_sl:
            if stop_loss >= take_profit:
                return LevelsValidation(
                    False, "En COMPRA el Stop Loss debe estar por debajo del Take Profit."
                )
        elif stop_loss >= entry_price:
            return LevelsValidation(
                False, "En COMPRA el Stop Loss debe estar por debajo de la entrada."
            )
        return LevelsValidation(True)

    # SELL
    if take_profit >= entry_price:
        return LevelsValidation(
            False, "En VENTA el Take Profit debe estar por debajo de la entrada."
        )
    if allow_breakeven_or_profit_sl:
        if stop_loss <= take_profit:
            return LevelsValidation(
                False, "En VENTA el Stop Loss debe estar por encima del Take Profit."
            )
    elif stop_loss <= entry_price:
        return LevelsValidation(
            False, "En VENTA el Stop Loss debe estar por encima de la entrada."
        )
    return LevelsValidation(True)


def compute_sl_from_pct(side: Side, entry_price: float, sl_pct: float) -> float:
    """Calcula el precio de SL dado un porcentaje positivo desde la entrada."""
    pct = max(0.0001, float(sl_pct)) / 100.0
    if side is Side.BUY:
        return entry_price * (1.0 - pct)
    return entry_price * (1.0 + pct)


def compute_sl_from_atr(
    side: Side,
    entry_price: float,
    atr: float,
    atr_mult: float,
) -> float:
    """Calcula el precio de SL como múltiplo de ATR desde la entrada."""
    dist = max(0.0, float(atr)) * max(0.05, float(atr_mult))
    if dist <= 0.0:
        return compute_sl_from_pct(side, entry_price, 0.5)
    if side is Side.BUY:
        return max(1e-9, entry_price - dist)
    return entry_price + dist


def compute_tp_from_rr(
    side: Side,
    entry_price: float,
    stop_loss: float,
    risk_r: float,
    reward_r: float,
) -> float:
    """Calcula TP bidireccional para cualquier relación `risk_r : reward_r` (ej. 1:2, 0.5:1, 1:0.5)."""
    r_in = max(0.01, float(risk_r))
    r_out = max(0.01, float(reward_r))
    sl_dist = abs(entry_price - stop_loss)
    if sl_dist <= 0.0:
        sl_dist = entry_price * 0.005
    tp_dist = sl_dist * (r_out / r_in)
    if side is Side.BUY:
        return entry_price + tp_dist
    return max(1e-9, entry_price - tp_dist)


def compute_tp_from_pct(side: Side, entry_price: float, tp_pct: float) -> float:
    """Calcula TP a partir de un porcentaje positivo desde la entrada."""
    pct = max(0.0001, float(tp_pct)) / 100.0
    if side is Side.BUY:
        return entry_price * (1.0 + pct)
    return max(1e-9, entry_price * (1.0 - pct))


def summarize_levels(
    side: Side,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    *,
    allow_breakeven_or_profit_sl: bool = False,
) -> LevelsSummary:
    """Resume distancias exactas, porcentajes, R:R y validación."""
    val = validate_sl_tp(
        side,
        entry_price,
        stop_loss,
        take_profit,
        allow_breakeven_or_profit_sl=allow_breakeven_or_profit_sl,
    )
    sl_dist = abs(entry_price - stop_loss)
    tp_dist = abs(take_profit - entry_price)
    sl_pct = (sl_dist / entry_price) * 100.0 if entry_price > 0.0 else 0.0
    tp_pct = (tp_dist / entry_price) * 100.0 if entry_price > 0.0 else 0.0
    rr = (tp_dist / sl_dist) if sl_dist > 0.0 else 0.0
    return LevelsSummary(
        side=side,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        sl_distance=sl_dist,
        tp_distance=tp_dist,
        sl_pct=sl_pct,
        tp_pct=tp_pct,
        rr_ratio=rr,
        valid=val.valid,
        error=val.reason,
    )


def audit_sl_adjustment(
    side: Side,
    entry_price: float,
    original_sl: float,
    new_sl: float,
    *,
    current_sl: float | None = None,
    tol_ratio: float = 1e-6,
) -> SlAdjustmentAudit:
    """Evalúa si mover el SL amplió la pérdida potencial o protegió la operación."""
    tol = max(abs(entry_price) * tol_ratio, 1e-9)
    ref_sl = original_sl if current_sl is None else current_sl
    if abs(new_sl - ref_sl) <= tol and abs(new_sl - original_sl) <= tol:
        return SlAdjustmentAudit(SlAdjustmentKind.UNCHANGED, "")

    if side is Side.BUY:
        widened = (new_sl < original_sl - tol) or (new_sl < ref_sl - tol)
        is_be = abs(new_sl - entry_price) <= tol or new_sl > entry_price
    else:
        widened = (new_sl > original_sl + tol) or (new_sl > ref_sl + tol)
        is_be = abs(new_sl - entry_price) <= tol or new_sl < entry_price

    if widened:
        return SlAdjustmentAudit(
            kind=SlAdjustmentKind.WIDENED,
            note="SL ampliado en contra del plan original.",
            suggest_error_tag="Moví el SL",
        )
    if is_be:
        return SlAdjustmentAudit(
            kind=SlAdjustmentKind.BREAKEVEN,
            note="Gestión: SL protegido (Breakeven / ganancia asegurada).",
            suggest_error_tag=None,
        )
    return SlAdjustmentAudit(
        kind=SlAdjustmentKind.PROTECTED,
        note="Gestión: SL protegido (riesgo reducido).",
        suggest_error_tag=None,
    )


def validate_sl_lock(
    side: Side,
    entry_price: float,
    original_sl: float,
    new_sl: float,
    *,
    current_sl: float | None = None,
    lock_sl_widening: bool = False,
) -> LevelsValidation:
    """Si `lock_sl_widening` está activo, rechaza cualquier ampliación de SL."""
    if not lock_sl_widening:
        return LevelsValidation(True)
    audit = audit_sl_adjustment(
        side,
        entry_price,
        original_sl,
        new_sl,
        current_sl=current_sl,
    )
    if audit.kind is SlAdjustmentKind.WIDENED:
        return LevelsValidation(
            False,
            "Candado disciplinario activo: no puedes ampliar el Stop Loss en contra "
            "(solo se permite protegerlo o moverlo a Breakeven).",
        )
    return LevelsValidation(True)


def check_sl_tp_hit(
    side: Side,
    stop_loss: float,
    take_profit: float,
    price: float,
    *,
    high: float | None = None,
    low: float | None = None,
) -> HitLevel | None:
    """Evalúa toque de SL/TP por tick o extremos de vela (desempate conservador: SL primero)."""
    hi = price if high is None else max(price, high)
    lo = price if low is None else min(price, low)

    if side is Side.BUY:
        hit_sl = lo <= stop_loss
        hit_tp = hi >= take_profit
    else:
        hit_sl = hi >= stop_loss
        hit_tp = lo <= take_profit

    if hit_sl:
        return HitLevel.SL
    if hit_tp:
        return HitLevel.TP
    return None


@dataclass(frozen=True, slots=True)
class OfflineCatchupResult:
    """Resultado de reproducir velas cerradas offline para actualizar MAE/MFE y detectar SL/TP."""

    worst_price: float
    best_price: float
    hit_level: HitLevel | None
    hit_price: float | None
    hit_close_time_ms: int | None
    candles_processed: int


def replay_offline_candles(
    *,
    side: Side,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    opened_at_ms: int,
    candles: Sequence[Candle],
    initial_worst: float | None = None,
    initial_best: float | None = None,
) -> OfflineCatchupResult:
    """Recorre cronológicamente velas cerradas posteriores a `opened_at_ms` para catch-up offline.

    - Actualiza `worst_price` y `best_price` usando `low` y `high` reales de cada vela.
    - Si una vela tocó SL o TP, se detiene en el primer toque (empate conservador a favor de SL).
    - Costo en el hot path en vivo: 0 µs (solo corre durante re-hidratación tras reinicio).
    """
    worst = entry_price if initial_worst is None else float(initial_worst)
    best = entry_price if initial_best is None else float(initial_best)
    ordered = sorted(
        (c for c in candles if c.is_closed and c.close_time_ms > opened_at_ms),
        key=lambda c: c.open_time_ms,
    )
    processed = 0
    for c in ordered:
        processed += 1
        if side is Side.BUY:
            if c.low < worst:
                worst = c.low
            if c.high > best:
                best = c.high
        else:
            if c.high > worst:
                worst = c.high
            if c.low < best:
                best = c.low

        hit = check_sl_tp_hit(
            side=side,
            stop_loss=stop_loss,
            take_profit=take_profit,
            price=c.close,
            high=c.high,
            low=c.low,
        )
        if hit is not None:
            hit_p = stop_loss if hit is HitLevel.SL else take_profit
            return OfflineCatchupResult(
                worst_price=worst,
                best_price=best,
                hit_level=hit,
                hit_price=hit_p,
                hit_close_time_ms=c.close_time_ms,
                candles_processed=processed,
            )

    return OfflineCatchupResult(
        worst_price=worst,
        best_price=best,
        hit_level=None,
        hit_price=None,
        hit_close_time_ms=None,
        candles_processed=processed,
    )


@dataclass(frozen=True, slots=True)
class SlManagementAction:
    """Propuesta pura de ajuste protector de SL en Paper (Auto-BE neto o Auto-Trailing)."""

    new_sl: float | None
    kind: str  # "NONE" | "BREAKEVEN" | "TRAILING"
    reason: str = ""


def compute_paper_sl_management(
    *,
    side: Side,
    entry_price: float,
    original_sl: float,
    current_sl: float,
    take_profit: float,
    price: float,
    high: float | None = None,
    low: float | None = None,
    atr: float = 0.0,
    total_friction_pct: float = 0.0,
    breakeven_enabled: bool = True,
    breakeven_trigger_r: float = 1.2,
    trailing_enabled: bool = False,
    trailing_trigger_r: float = 1.5,
    trailing_atr_mult: float = 1.0,
    breakeven_applied: bool = False,
) -> SlManagementAction:
    """Evalúa Auto-Breakeven neto y Auto-Trailing opcional en O(1) (JAMÁS mueve el SL en contra)."""
    orig_risk = abs(entry_price - original_sl)
    if entry_price <= 0.0 or orig_risk <= 1e-9:
        return SlManagementAction(None, "NONE")

    tol = max(abs(entry_price) * 1e-6, 1e-9)
    best_p = max(price, high if high is not None else price) if side is Side.BUY else min(
        price, low if low is not None else price
    )
    fav_r = (
        (best_p - entry_price) / orig_risk
        if side is Side.BUY
        else (entry_price - best_p) / orig_risk
    )
    if fav_r <= 0.0:
        return SlManagementAction(None, "NONE")

    candidate_sl: float | None = None
    kind = "NONE"
    reason = ""

    # 1) Auto-Breakeven neto (cubre comisión ida/vuelta + spread)
    if breakeven_enabled and not breakeven_applied and fav_r >= max(0.5, float(breakeven_trigger_r)):
        f_pct = max(0.0, float(total_friction_pct))
        net_be = entry_price * (1.0 + f_pct) if side is Side.BUY else entry_price * (1.0 - f_pct)
        improves = (net_be > current_sl + tol and net_be < take_profit - tol) if side is Side.BUY else (
            net_be < current_sl - tol and net_be > take_profit + tol
        )
        if improves:
            candidate_sl = net_be
            kind = "BREAKEVEN"
            reason = f"Auto-BE neto activado en +{breakeven_trigger_r:.2f}R (cubre fricción {f_pct * 100:.2f}%)."

    # 2) Auto-Trailing opcional (solo si está activado, TP >= 2.0R y ATR válido)
    orig_rr = abs(take_profit - entry_price) / orig_risk
    if (
        trailing_enabled
        and orig_rr >= 2.0 - 1e-6
        and atr > 0.0
        and fav_r >= max(1.0, float(trailing_trigger_r))
    ):
        dist = max(0.5, float(trailing_atr_mult)) * atr
        trail_sl = (best_p - dist) if side is Side.BUY else (best_p + dist)
        ref_sl = candidate_sl if candidate_sl is not None else current_sl
        improves_trail = (
            trail_sl > ref_sl + tol and trail_sl < take_profit - tol
        ) if side is Side.BUY else (
            trail_sl < ref_sl - tol and trail_sl > take_profit + tol
        )
        if improves_trail:
            candidate_sl = trail_sl
            kind = "TRAILING"
            reason = f"Auto-Trailing activado en +{fav_r:.2f}R ({trailing_atr_mult:.2f}× ATR)."

    # Regla de oro: jamás mover el SL hacia atrás / en contra del trade
    if candidate_sl is not None:
        strictly_better = (
            candidate_sl > current_sl + tol and candidate_sl >= original_sl - tol
        ) if side is Side.BUY else (
            candidate_sl < current_sl - tol and candidate_sl <= original_sl + tol
        )
        if strictly_better:
            return SlManagementAction(candidate_sl, kind, reason)

    return SlManagementAction(None, "NONE")
