"""Validador y normalizador puro de reglas reales de broker para Paper Trading (O(1), < 1 µs).

Garantiza que ninguna operación abierta en Paper (manual o Auto) sea imposible de ejecutar en
un broker real con el mismo capital, apalancamiento, mínimos nocionales, step_size y tick_size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from trader.domain.models import MarketType, Side


@dataclass(frozen=True, slots=True)
class BrokerProfileSpec:
    """Perfil predefinido de cuenta real para simular límites de broker en Paper."""

    id: str
    label: str
    fee_bps_per_side: float
    spread_bps: float
    max_leverage: float
    allow_short: bool
    min_notional_usd: float
    min_sl_pct: float


BROKER_PROFILES: dict[str, BrokerProfileSpec] = {
    "crypto_futures": BrokerProfileSpec(
        id="crypto_futures",
        label="Crypto Futuros (5× · BUY/SELL · 5+2 bps)",
        fee_bps_per_side=5.0,
        spread_bps=2.0,
        max_leverage=5.0,
        allow_short=True,
        min_notional_usd=5.0,
        min_sl_pct=0.15,
    ),
    "crypto_spot": BrokerProfileSpec(
        id="crypto_spot",
        label="Crypto Spot (1× · solo BUY · 10+2 bps)",
        fee_bps_per_side=10.0,
        spread_bps=2.0,
        max_leverage=1.0,
        allow_short=False,
        min_notional_usd=10.0,
        min_sl_pct=0.15,
    ),
    "forex_cfd": BrokerProfileSpec(
        id="forex_cfd",
        label="Forex CFD (30× · BUY/SELL · 0+1.5 bps)",
        fee_bps_per_side=0.0,
        spread_bps=1.5,
        max_leverage=30.0,
        allow_short=True,
        min_notional_usd=10.0,
        min_sl_pct=0.05,
    ),
}


def profile_spec_for(profile_id: str) -> BrokerProfileSpec | None:
    return BROKER_PROFILES.get((profile_id or "").strip().lower())


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    """Especificación de contrato/exchange (preparada para cargarse desde la API real en el futuro)."""

    symbol: str
    market: MarketType
    tick_size: float
    step_size: float
    min_qty: float
    min_notional_usd: float


@dataclass(frozen=True, slots=True)
class BrokerAccountRules:
    """Límites activos de la cuenta simulada del broker."""

    max_leverage: float = 5.0
    allow_short: bool = True
    min_notional_usd: float = 5.0
    min_sl_pct: float = 0.15  # porcentaje (0.15 => 0.15%)


@dataclass(frozen=True, slots=True)
class OrderValidationResult:
    """Resultado inmutable de la validación y dimensionamiento de una orden simulada."""

    accepted: bool
    reason: str
    reject_code: str  # "" | "short_not_allowed" | "sl_too_tight" | "insufficient_margin" | "below_min_notional" | "invalid_levels"
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    quantity: float = 0.0
    notional_usd: float = 0.0
    margin_required_usd: float = 0.0
    effective_risk_usd: float = 0.0
    clipped_by_margin: bool = False


_CRYPTO_SPECS: dict[str, tuple[float, float, float, float]] = {
    # symbol: (tick_size, step_size, min_qty, min_notional_usd)
    "BTCUSDT": (0.01, 0.00001, 0.00001, 5.0),
    "ETHUSDT": (0.01, 0.0001, 0.0001, 5.0),
    "BNBUSDT": (0.01, 0.001, 0.001, 5.0),
    "SOLUSDT": (0.01, 0.01, 0.01, 5.0),
    "AVAXUSDT": (0.01, 0.01, 0.01, 5.0),
    "LINKUSDT": (0.001, 0.01, 0.01, 5.0),
    "XRPUSDT": (0.0001, 0.1, 0.1, 5.0),
    "ADAUSDT": (0.0001, 0.1, 0.1, 5.0),
    "DOGEUSDT": (0.00001, 1.0, 1.0, 5.0),
}


def default_instrument_spec(
    symbol: str,
    market: MarketType,
    *,
    reference_price: float = 0.0,
    min_notional_override: float | None = None,
) -> InstrumentSpec:
    """Devuelve especificaciones realistas por símbolo/mercado cuando no hay caché del exchange."""
    sym = symbol.upper().strip()
    if market is MarketType.FOREX:
        if "JPY" in sym:
            tick = 0.001
        elif "XAU" in sym or "GOLD" in sym:
            tick = 0.01
        else:
            tick = 0.00001
        min_not = 10.0 if min_notional_override is None else max(1.0, float(min_notional_override))
        return InstrumentSpec(
            symbol=sym,
            market=market,
            tick_size=tick,
            step_size=0.01,
            min_qty=0.01,
            min_notional_usd=min_not,
        )

    if sym in _CRYPTO_SPECS:
        tick, step, min_q, min_not = _CRYPTO_SPECS[sym]
    elif reference_price >= 1_000.0:
        tick, step, min_q, min_not = (0.01, 0.0001, 0.0001, 5.0)
    elif reference_price >= 10.0:
        tick, step, min_q, min_not = (0.001, 0.01, 0.01, 5.0)
    elif reference_price >= 0.5:
        tick, step, min_q, min_not = (0.0001, 0.1, 0.1, 5.0)
    else:
        tick, step, min_q, min_not = (0.00001, 1.0, 1.0, 5.0)

    if min_notional_override is not None:
        min_not = max(1.0, float(min_notional_override))
    return InstrumentSpec(
        symbol=sym,
        market=market,
        tick_size=tick,
        step_size=step,
        min_qty=min_q,
        min_notional_usd=min_not,
    )


def _step_decimals(step: float) -> int:
    if step <= 0.0 or step >= 1.0:
        return 0
    return max(0, min(10, int(round(-math.log10(step)))))


def _round_to_tick(price: float, tick_size: float) -> float:
    if tick_size <= 0.0:
        return price
    dec = _step_decimals(tick_size)
    return round(round(price / tick_size) * tick_size, dec)


def _floor_to_step(qty: float, step_size: float) -> float:
    """Redondea siempre hacia abajo al múltiplo exacto de step_size (nunca excede riesgo ni margen)."""
    if qty <= 0.0:
        return 0.0
    if step_size <= 0.0:
        return qty
    dec = _step_decimals(step_size)
    # Pequeño epsilon relativo para evitar que 10.0 / 0.1 = 99.99999999999999 baje a 99
    ratio = qty / step_size
    units = math.floor(ratio + 1e-9)
    floored = round(max(0, units) * step_size, dec)
    # Garantizar invariante estricto: jamás superar qty original por encima del ruido flotante
    if floored > qty + (step_size * 1e-7) and units > 0:
        floored = round((units - 1) * step_size, dec)
    return max(0.0, floored)


def validate_and_size_order(
    *,
    equity: float,
    free_margin: float,
    risk_pct: float,
    side: Side,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    rules: BrokerAccountRules,
    spec: InstrumentSpec,
    risk_multiplier: float = 1.0,
) -> OrderValidationResult:
    """Aplica los 5 candados reales de broker en O(1) (< 1 µs) y devuelve la orden normalizada."""
    # Candado 1: Cortos permitidos
    if side is Side.SELL and not rules.allow_short:
        return OrderValidationResult(
            accepted=False,
            reason="BROKER: Cortos (SELL) no permitidos en Spot",
            reject_code="short_not_allowed",
        )

    # Validación básica de precios y dirección
    if entry_price <= 0.0 or stop_loss <= 0.0 or take_profit <= 0.0:
        return OrderValidationResult(
            accepted=False,
            reason="BROKER: Precios de entrada/SL/TP inválidos",
            reject_code="invalid_levels",
        )
    if side is Side.BUY and not (stop_loss < entry_price < take_profit):
        return OrderValidationResult(
            accepted=False,
            reason="BROKER: Niveles inválidos para BUY (requiere SL < Entrada < TP)",
            reject_code="invalid_levels",
        )
    if side is Side.SELL and not (take_profit < entry_price < stop_loss):
        return OrderValidationResult(
            accepted=False,
            reason="BROKER: Niveles inválidos para SELL (requiere TP < Entrada < SL)",
            reject_code="invalid_levels",
        )

    # Candado 2: Distancia mínima realista de SL
    raw_sl_pct = abs(entry_price - stop_loss) / entry_price
    min_sl_ratio = max(0.0, float(rules.min_sl_pct)) / 100.0
    if raw_sl_pct + 1e-12 < min_sl_ratio:
        return OrderValidationResult(
            accepted=False,
            reason=(
                f"BROKER: SL demasiado pegado al precio "
                f"({raw_sl_pct * 100.0:.2f}% < mín. {rules.min_sl_pct:.2f}%)"
            ),
            reject_code="sl_too_tight",
        )

    # Redondeo de precios a tick_size
    entry_r = _round_to_tick(entry_price, spec.tick_size)
    sl_r = _round_to_tick(stop_loss, spec.tick_size)
    tp_r = _round_to_tick(take_profit, spec.tick_size)
    if entry_r <= 0.0 or abs(entry_r - sl_r) <= 1e-12:
        return OrderValidationResult(
            accepted=False,
            reason="BROKER: SL colapsa sobre la entrada tras redondear al tick_size",
            reject_code="sl_too_tight",
        )
    if side is Side.BUY and not (sl_r < entry_r < tp_r):
        return OrderValidationResult(
            accepted=False,
            reason="BROKER: Niveles BUY inválidos tras redondear al tick_size",
            reject_code="invalid_levels",
        )
    if side is Side.SELL and not (tp_r < entry_r < sl_r):
        return OrderValidationResult(
            accepted=False,
            reason="BROKER: Niveles SELL inválidos tras redondear al tick_size",
            reject_code="invalid_levels",
        )

    # Candado 3: Tope de poder de compra y margen libre
    max_lev = max(1.0, float(rules.max_leverage))
    min_notional = max(float(rules.min_notional_usd), float(spec.min_notional_usd))
    avail_margin = max(0.0, float(free_margin))
    buying_power = avail_margin * max_lev

    if buying_power + 1e-9 < min_notional:
        return OrderValidationResult(
            accepted=False,
            reason=(
                f"BROKER: Margen libre insuficiente "
                f"(libre ${avail_margin:,.2f} × {max_lev:g}x = ${buying_power:,.2f} < mínimo ${min_notional:,.2f})"
            ),
            reject_code="insufficient_margin",
        )

    tick_dec = _step_decimals(spec.tick_size) if spec.tick_size > 0.0 else 10
    sl_dist = round(abs(entry_r - sl_r), tick_dec)
    sl_dist_pct = sl_dist / entry_r
    mult = max(0.25, min(1.5, float(risk_multiplier)))
    desired_risk_usd = max(0.0, float(equity)) * (max(0.0, float(risk_pct)) / 100.0) * mult
    desired_notional = desired_risk_usd / sl_dist_pct if sl_dist_pct > 1e-12 else 0.0

    clipped = False
    target_notional = desired_notional
    if target_notional > buying_power:
        target_notional = buying_power
        clipped = True

    # Candado 4: Redondeo de cantidad SIEMPRE hacia abajo al múltiplo de step_size
    raw_qty = target_notional / entry_r if entry_r > 0.0 else 0.0
    qty = _floor_to_step(raw_qty, spec.step_size)
    notional = qty * entry_r
    # Asegurar que tras multiplicación no exceda el poder de compra libre
    if notional > buying_power + 1e-9 and spec.step_size > 0.0 and qty >= spec.step_size:
        dec = _step_decimals(spec.step_size)
        qty = round(max(0.0, qty - spec.step_size), dec)
        notional = qty * entry_r

    # Candado 5: Mínimos del exchange (min_qty y min_notional_usd)
    if qty + 1e-12 < spec.min_qty or notional + 1e-9 < min_notional:
        return OrderValidationResult(
            accepted=False,
            reason=(
                f"BROKER: Orden (${notional:,.2f}) menor al mínimo del broker "
                f"(${min_notional:,.2f})"
            ),
            reject_code="below_min_notional",
            entry_price=entry_r,
            stop_loss=sl_r,
            take_profit=tp_r,
            quantity=qty,
            notional_usd=notional,
        )

    margin_required = notional / max_lev
    effective_risk = qty * abs(entry_r - sl_r)
    note = ""
    if clipped:
        note = (
            f"Tamaño recortado al margen libre "
            f"(nocional ${notional:,.2f}, margen ${margin_required:,.2f}, riesgo real ${effective_risk:,.2f})."
        )
    return OrderValidationResult(
        accepted=True,
        reason=note,
        reject_code="",
        entry_price=entry_r,
        stop_loss=sl_r,
        take_profit=tp_r,
        quantity=qty,
        notional_usd=round(notional, 6),
        margin_required_usd=round(margin_required, 6),
        effective_risk_usd=round(effective_risk, 6),
        clipped_by_margin=clipped,
    )
