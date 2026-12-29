"""Lógica pura e inmutable para cálculo, validación, auditoría y toque de SL/TP."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from trader.domain.models import Side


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
