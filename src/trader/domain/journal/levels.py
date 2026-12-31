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


@dataclass(frozen=True, slots=True)
class StructuralLevelsResult:
    """Resultado inmutable del cálculo estructural y neto de SL/TP con exactitud de broker."""

    accepted: bool
    stop_loss: float
    take_profit: float
    sl_distance: float
    tp_distance: float
    gross_rr: float
    net_rr: float
    friction_r: float
    note: str
    reject_code: str = ""  # "" | "sl_too_wide" | "obstacle_too_close" | "invalid_levels"
    tp_adjusted_for_obstacle: bool = False


def compute_structural_sl_tp(
    *,
    side: Side,
    entry_price: float,
    atr: float,
    strategy_group_id: str = "impulso_rapido",
    regime: str = "unknown",
    structural_sl_anchor: float | None = None,
    anchor_includes_buffer: bool = False,
    candle_extreme: float | None = None,
    bb_mid: float | None = None,
    bb_extreme: float | None = None,
    obstacle_price: float | None = None,
    min_sl_pct: float = 0.15,
    fee_bps_per_side: float = 5.0,
    spread_bps: float = 2.0,
    tick_size: float = 0.0,
    target_net_rr: float | None = None,
    fallback_sl_atr_mult: float = 1.5,
    sl_buffer_atr: float = 0.25,
    min_sl_atr: float = 0.85,
    max_sl_atr: float = 2.60,
    obstacle_buffer_atr: float = 0.15,
    min_obstacle_net_rr: float = 1.35,
    enforce_obstacle_rejection: bool = True,
    reject_if_anchor_exceeds_max: bool = False,
) -> StructuralLevelsResult:
    """Calcula SL/TP anclados a estructura real, compensando fricción y respetando obstáculos y tick_size.

    100% Python puro y estrictamente causal (0 look-ahead, < 2 µs):
    1) SL estructural:
       - Reversión en rango (`cazador_rangos`): extremo de mecha / banda Bollinger + colchón `0.25× ATR`.
       - Patrones Chartistas (`chartist_*`): punto de invalidación del patrón + colchón `0.20–0.25× ATR`.
       - Tendencia / Rupturas: pivote causal (`SwingDetector`) o extremo de vela señal + colchón `0.25× ATR`.
       - Bandas obligatorias: piso `max(entry * min_sl_pct, 0.85× ATR)` y techo `2.60× ATR`.
    2) TP neto compensando fricción (`gross_tp_dist = sl_dist * (target_net_rr + friction_r)`):
       - Tendencia / Rupturas / Chartistas: `2.0R` netos (mínimo `1.6R` netos salvo ajuste ante obstáculo).
       - Reversión en rango: objetivo natural (`bb_mid`) sujeto a mínimo `1.5R` netos.
    3) Obstáculo estructural cercano (`obstacle_price`):
       - Si el espacio neto antes del obstáculo está en `[1.5R, target_net_rr)`: ajusta el TP justo antes.
       - Si está `< 1.35R` netos y `enforce_obstacle_rejection=True`: rechaza con `obstacle_too_close`.
    4) Redondeo conservador al `tick_size` del broker y re-verificación de invariante y `net_rr`.
    """
    from trader.domain.trading.broker_rules import round_sl_tp_conservative

    entry = float(entry_price)
    safe_atr = max(0.0, float(atr))
    if entry <= 0.0:
        return StructuralLevelsResult(
            accepted=False,
            stop_loss=0.0,
            take_profit=0.0,
            sl_distance=0.0,
            tp_distance=0.0,
            gross_rr=0.0,
            net_rr=0.0,
            friction_r=0.0,
            note="Precio de entrada inválido.",
            reject_code="invalid_levels",
        )

    gid = (strategy_group_id or "impulso_rapido").strip().lower()
    is_range = gid == "cazador_rangos"
    is_chartist = gid.startswith("chartist_")

    min_pct_dist = entry * max(0.0, float(min_sl_pct)) / 100.0
    floor_dist = max(min_pct_dist, safe_atr * max(0.25, float(min_sl_atr))) if safe_atr > 0.0 else max(min_pct_dist, entry * 0.005)
    ceil_dist = (safe_atr * max(1.0, float(max_sl_atr))) if safe_atr > 0.0 else max(floor_dist * 4.0, entry * 0.05)

    def _valid_protective(p: float | None) -> bool:
        if p is None or p <= 0.0:
            return False
        return (p < entry) if side is Side.BUY else (p > entry)

    def _with_buf(p: float, buf: float) -> float:
        return max(1e-9, p - buf) if side is Side.BUY else (p + buf)

    buf = (0.0 if anchor_includes_buffer else safe_atr * max(0.0, float(sl_buffer_atr))) if safe_atr > 0.0 else 0.0
    candle_buf = (safe_atr * max(0.0, float(sl_buffer_atr))) if safe_atr > 0.0 else 0.0

    # --- 1) Elección del ancla estructural de SL ---
    sl_source = "ATR base"
    chosen_sl: float | None = None

    if is_range:
        candidates: list[float] = []
        if _valid_protective(bb_extreme):
            candidates.append(float(bb_extreme))  # type: ignore[arg-type]
        if _valid_protective(candle_extreme):
            candidates.append(float(candle_extreme))  # type: ignore[arg-type]
        if candidates:
            extreme = min(candidates) if side is Side.BUY else max(candidates)
            chosen_sl = _with_buf(extreme, candle_buf)
            sl_source = "SL rango (mecha/Bollinger + 0.25 ATR)"
    elif is_chartist:
        if _valid_protective(structural_sl_anchor):
            chosen_sl = _with_buf(float(structural_sl_anchor), buf)  # type: ignore[arg-type]
            sl_source = "SL estructural patrón"
        elif _valid_protective(candle_extreme):
            chosen_sl = _with_buf(float(candle_extreme), candle_buf)  # type: ignore[arg-type]
            sl_source = "SL vela señal + 0.25 ATR"
    else:
        if _valid_protective(structural_sl_anchor):
            chosen_sl = _with_buf(float(structural_sl_anchor), buf)  # type: ignore[arg-type]
            sl_source = "SL estructural swing + 0.25 ATR"
        elif _valid_protective(candle_extreme):
            chosen_sl = _with_buf(float(candle_extreme), candle_buf)  # type: ignore[arg-type]
            sl_source = "SL vela señal + 0.25 ATR"

    if chosen_sl is None:
        base_dist = max(floor_dist, min(ceil_dist, safe_atr * max(0.5, float(fallback_sl_atr_mult)))) if safe_atr > 0.0 else floor_dist
        chosen_sl = (entry - base_dist) if side is Side.BUY else (entry + base_dist)
        sl_source = f"SL ATR ({fallback_sl_atr_mult:g}×)"

    sl_dist = abs(entry - chosen_sl)

    # Validar banda techo (max_sl_atr)
    if safe_atr > 0.0 and sl_dist > ceil_dist + 1e-12:
        # Intentar fallback a vela señal si está dentro de bandas sanas
        fallback_used = False
        if not reject_if_anchor_exceeds_max and _valid_protective(candle_extreme):
            c_sl = _with_buf(float(candle_extreme), candle_buf)  # type: ignore[arg-type]
            c_dist = abs(entry - c_sl)
            if floor_dist - 1e-12 <= c_dist <= ceil_dist + 1e-12:
                chosen_sl = c_sl
                sl_dist = c_dist
                sl_source = "SL vela señal + 0.25 ATR"
                fallback_used = True
        if not fallback_used:
            if reject_if_anchor_exceeds_max:
                return StructuralLevelsResult(
                    accepted=False,
                    stop_loss=chosen_sl,
                    take_profit=entry,
                    sl_distance=sl_dist,
                    tp_distance=0.0,
                    gross_rr=0.0,
                    net_rr=0.0,
                    friction_r=0.0,
                    note=f"AUTO NIVELES · SL estructural demasiado amplio ({sl_dist / safe_atr:.2f}× > {max_sl_atr:g}× ATR)",
                    reject_code="sl_too_wide",
                )
            sl_dist = max(floor_dist, min(ceil_dist, safe_atr * max(0.5, float(fallback_sl_atr_mult))))
            chosen_sl = (entry - sl_dist) if side is Side.BUY else (entry + sl_dist)
            sl_source = f"SL acotado ({sl_dist / safe_atr:.2f}× ATR)"

    # Validar banda piso (min_sl_pct y 0.85× ATR)
    if sl_dist < floor_dist:
        sl_dist = floor_dist
        chosen_sl = (entry - sl_dist) if side is Side.BUY else (entry + sl_dist)

    if side is Side.BUY and chosen_sl <= 0.0:
        return StructuralLevelsResult(
            accepted=False,
            stop_loss=chosen_sl,
            take_profit=entry,
            sl_distance=sl_dist,
            tp_distance=0.0,
            gross_rr=0.0,
            net_rr=0.0,
            friction_r=0.0,
            note="SL inválido (<= 0).",
            reject_code="invalid_levels",
        )

    # --- 2) Fricción real y TP neto objetivo ---
    sl_pct = sl_dist / entry
    friction_pct = (2.0 * max(0.0, float(fee_bps_per_side)) + max(0.0, float(spread_bps))) / 10_000.0
    friction_r = (friction_pct / sl_pct) if sl_pct > 1e-12 else 0.0

    if target_net_rr is not None:
        desired_net_rr = max(1.5 if is_range else 1.6, float(target_net_rr))
    else:
        desired_net_rr = 1.5 if is_range else 2.0

    gross_tp_dist = sl_dist * (desired_net_rr + friction_r)
    chosen_tp = (entry + gross_tp_dist) if side is Side.BUY else max(1e-9, entry - gross_tp_dist)
    tp_note = f"TP {desired_net_rr:g}R neto"

    # En Cazador de Rangos, si la media de Bollinger está entre 1.5R y 2.0R netos, usarla como objetivo natural
    if is_range and bb_mid is not None and bb_mid > 0.0:
        mid_on_tp_side = (bb_mid > entry) if side is Side.BUY else (bb_mid < entry)
        if mid_on_tp_side:
            mid_net_rr = (abs(bb_mid - entry) / sl_dist) - friction_r
            if 1.50 <= mid_net_rr <= 2.05:
                chosen_tp = float(bb_mid)
                tp_note = f"TP media rango ({mid_net_rr:.2f}R neto)"

    # --- 3) Chequeo de obstáculo estructural significativo ---
    tp_adjusted = False
    if obstacle_price is not None and obstacle_price > 0.0:
        obs = float(obstacle_price)
        obs_on_tp_side = (obs > entry) if side is Side.BUY else (obs < entry)
        if obs_on_tp_side:
            obs_buf = safe_atr * max(0.0, float(obstacle_buffer_atr)) if safe_atr > 0.0 else 0.0
            adj_tp = (obs - obs_buf) if side is Side.BUY else (obs + obs_buf)
            adj_valid = (adj_tp > entry) if side is Side.BUY else (adj_tp < entry)
            obs_net_rr = ((abs(adj_tp - entry) / sl_dist) - friction_r) if adj_valid else -1.0
            if obs_net_rr < float(min_obstacle_net_rr):
                if enforce_obstacle_rejection:
                    return StructuralLevelsResult(
                        accepted=False,
                        stop_loss=chosen_sl,
                        take_profit=chosen_tp,
                        sl_distance=sl_dist,
                        tp_distance=abs(chosen_tp - entry),
                        gross_rr=abs(chosen_tp - entry) / sl_dist,
                        net_rr=max(-1.0, obs_net_rr),
                        friction_r=round(friction_r, 4),
                        note=(
                            f"AUTO NIVELES · Obstáculo estructural en {obs:g} impide "
                            f">= {min_obstacle_net_rr:.2f}R netos (disponible {max(0.0, obs_net_rr):.2f}R)"
                        ),
                        reject_code="obstacle_too_close",
                    )
            elif 1.50 <= obs_net_rr < desired_net_rr:
                chosen_tp = adj_tp
                tp_adjusted = True
                wall_lbl = "resistencia" if side is Side.BUY else "soporte"
                tp_note = f"TP ajustado antes de {wall_lbl} en {obs:g} ({obs_net_rr:.2f}R neto)"

    # --- 4) Redondeo conservador a tick_size e invariante final ---
    entry_r, sl_r, tp_r = round_sl_tp_conservative(side, entry, chosen_sl, chosen_tp, tick_size)
    val = validate_sl_tp(side, entry_r, sl_r, tp_r)
    if not val.valid:
        return StructuralLevelsResult(
            accepted=False,
            stop_loss=sl_r,
            take_profit=tp_r,
            sl_distance=abs(entry_r - sl_r),
            tp_distance=abs(tp_r - entry_r),
            gross_rr=0.0,
            net_rr=0.0,
            friction_r=round(friction_r, 4),
            note=f"AUTO NIVELES · {val.reason}",
            reject_code="invalid_levels",
        )

    final_sl_dist = abs(entry_r - sl_r)
    final_tp_dist = abs(tp_r - entry_r)
    final_sl_pct = final_sl_dist / entry_r
    final_friction_r = (friction_pct / final_sl_pct) if final_sl_pct > 1e-12 else 0.0
    final_gross_rr = (final_tp_dist / final_sl_dist) if final_sl_dist > 1e-12 else 0.0
    final_net_rr = final_gross_rr - final_friction_r

    if final_net_rr < (float(min_obstacle_net_rr) - 0.05):
        return StructuralLevelsResult(
            accepted=False,
            stop_loss=sl_r,
            take_profit=tp_r,
            sl_distance=final_sl_dist,
            tp_distance=final_tp_dist,
            gross_rr=round(final_gross_rr, 4),
            net_rr=round(final_net_rr, 4),
            friction_r=round(final_friction_r, 4),
            note=f"AUTO NIVELES · R:R neto tras redondeo y fricción insuficiente ({final_net_rr:.2f}R)",
            reject_code="invalid_levels",
        )

    return StructuralLevelsResult(
        accepted=True,
        stop_loss=sl_r,
        take_profit=tp_r,
        sl_distance=final_sl_dist,
        tp_distance=final_tp_dist,
        gross_rr=round(final_gross_rr, 4),
        net_rr=round(final_net_rr, 4),
        friction_r=round(final_friction_r, 4),
        note=f"{sl_source} · {tp_note}",
        reject_code="",
        tp_adjusted_for_obstacle=tp_adjusted,
    )
