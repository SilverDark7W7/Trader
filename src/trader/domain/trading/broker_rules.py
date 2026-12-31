"""Validador y normalizador puro de reglas reales de broker para Paper Trading (O(1), < 1 µs).

Paridad matemática 1:1 con broker real: SizedOrder, redondeo exacto con Decimal en tick_size
y step_size (siempre hacia abajo en cantidad), margen libre reservado, apalancamiento, mínimos
nocionales y fricción neta (comisiones + spread).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation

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
    "crypto_futures_1x": BrokerProfileSpec(
        id="crypto_futures_1x",
        label="Crypto Futuros 1× (sin préstamo · BUY/SELL · 5+2 bps)",
        fee_bps_per_side=5.0,
        spread_bps=2.0,
        max_leverage=1.0,
        allow_short=True,
        min_notional_usd=5.0,
        min_sl_pct=0.15,
    ),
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
    """Especificación de contrato/exchange (cargable desde exchangeInfo público o fallback)."""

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
    profile: str = "crypto_futures"
    fee_bps_per_side: float = 0.0
    spread_bps: float = 0.0


@dataclass(frozen=True, slots=True)
class SizedOrder:
    """Orden normalizada 1:1 lista para ejecución en Paper hoy o API real mañana."""

    symbol: str
    side: Side
    qty: float
    entry: float
    sl: float
    tp: float
    notional_usd: float
    required_margin_usd: float
    risk_usd: float
    sl_pct: float
    friction_pct: float
    friction_r: float
    estimated_fee_usd: float
    risk_multiplier: float = 1.0
    effective_risk_pct: float = 0.0
    sizing_reason: str = ""


@dataclass(frozen=True, slots=True)
class OrderValidationResult:
    """Resultado inmutable de la validación y dimensionamiento de una orden simulada."""

    accepted: bool
    reason: str
    reject_code: str  # "" | "short_not_allowed" | "sl_too_tight" | "insufficient_margin" | "below_min_notional" | "invalid_levels"
    order: SizedOrder | None = None
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    quantity: float = 0.0
    notional_usd: float = 0.0
    margin_required_usd: float = 0.0
    effective_risk_usd: float = 0.0
    clipped_by_margin: bool = False

    @property
    def reject_reason(self) -> str:
        return self.reason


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


def _to_dec(val: float) -> Decimal:
    try:
        return Decimal(str(val))
    except InvalidOperation:
        return Decimal("0")


def _quantize_to_step(val: float, step: float, rounding: str) -> float:
    if step <= 0.0:
        return float(val)
    d_val = _to_dec(val)
    d_step = _to_dec(step)
    if d_step <= 0:
        return float(val)
    units = (d_val / d_step).to_integral_value(rounding=rounding)
    return float(units * d_step)


def _round_to_tick(price: float, tick_size: float) -> float:
    return _quantize_to_step(price, tick_size, ROUND_HALF_UP)


def _floor_to_step(qty: float, step_size: float) -> float:
    """Redondea SIEMPRE hacia abajo al múltiplo exacto de step_size con aritmética Decimal."""
    if qty <= 0.0:
        return 0.0
    return max(0.0, _quantize_to_step(qty, step_size, ROUND_FLOOR))


def round_sl_to_tick(
    price: float,
    tick_size: float,
    side: Side,
    *,
    conservative_favor: bool = False,
) -> float:
    """Redondea un SL al tick_size del instrumento (si conservative_favor=True, asegura cubrir comisión)."""
    if tick_size <= 0.0:
        return float(price)
    if conservative_favor:
        rounding = ROUND_CEILING if side is Side.BUY else ROUND_FLOOR
    else:
        rounding = ROUND_HALF_UP
    return _quantize_to_step(price, tick_size, rounding)


def round_sl_tp_conservative(
    side: Side,
    entry: float,
    stop_loss: float,
    take_profit: float,
    tick_size: float,
) -> tuple[float, float, float]:
    """Redondeo conservador 1:1 de broker respecto a `tick_size`:

    - BUY : `SL` redondeado hacia abajo (ROUND_FLOOR, nunca acorta protección) y `TP` hacia abajo (facilita llenado).
    - SELL: `SL` redondeado hacia arriba (ROUND_CEILING, nunca acorta protección) y `TP` hacia arriba (facilita llenado).
    """
    if tick_size <= 0.0:
        return float(entry), float(stop_loss), float(take_profit)
    entry_r = _round_to_tick(entry, tick_size)
    if side is Side.BUY:
        sl_r = _quantize_to_step(stop_loss, tick_size, ROUND_FLOOR)
        tp_r = _quantize_to_step(take_profit, tick_size, ROUND_FLOOR)
    else:
        sl_r = _quantize_to_step(stop_loss, tick_size, ROUND_CEILING)
        tp_r = _quantize_to_step(take_profit, tick_size, ROUND_CEILING)
    return entry_r, sl_r, tp_r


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
    sizing_reason: str = "",
) -> OrderValidationResult:
    """Aplica los candados reales de broker en O(1) con Decimal y devuelve SizedOrder normalizado."""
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

    # Candado 2: Redondeo de precios a tick_size + distancia mínima realista de SL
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

    entry_r, sl_r, tp_r = round_sl_tp_conservative(
        side,
        entry_price,
        stop_loss,
        take_profit,
        spec.tick_size,
    )
    d_entry = _to_dec(entry_r)
    d_sl = _to_dec(sl_r)
    d_sl_dist = abs(d_entry - d_sl)

    if d_entry <= 0 or d_sl_dist <= 0:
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

    d_sl_pct = d_sl_dist / d_entry
    mult = max(0.10, min(2.5, float(risk_multiplier)))
    d_desired_risk = _to_dec(max(0.0, float(equity))) * (_to_dec(max(0.0, float(risk_pct))) / Decimal("100")) * _to_dec(mult)
    d_desired_notional = d_desired_risk / d_sl_pct
    d_buying_power = _to_dec(buying_power)

    clipped = False
    d_target_notional = d_desired_notional
    if d_target_notional > d_buying_power:
        d_target_notional = d_buying_power
        clipped = True

    # Candado 4: Redondeo de cantidad SIEMPRE hacia abajo al múltiplo exacto de step_size (Decimal)
    d_step = _to_dec(spec.step_size)
    d_raw_qty = d_target_notional / d_entry
    if d_step > 0:
        d_units = (d_raw_qty / d_step).to_integral_value(rounding=ROUND_FLOOR)
        d_qty = max(Decimal("0"), d_units * d_step)
    else:
        d_qty = max(Decimal("0"), d_raw_qty)

    d_notional = d_qty * d_entry
    if d_notional > d_buying_power and d_step > 0 and d_qty >= d_step:
        d_qty = max(Decimal("0"), d_qty - d_step)
        d_notional = d_qty * d_entry

    qty = float(d_qty)
    notional = float(d_notional)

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

    sl_pct_f = float(d_sl_pct)
    eff_fee = max(0.0, float(rules.fee_bps_per_side)) if spec.market is MarketType.CRYPTO else 0.0
    eff_spread = max(0.0, float(rules.spread_bps))
    friction_pct = (2.0 * eff_fee + eff_spread) / 10_000.0
    friction_r = (friction_pct / sl_pct_f) if sl_pct_f > 1e-12 else 0.0
    estimated_fee_usd = round(notional * friction_pct, 6)

    margin_required = round(notional / max_lev, 6)
    effective_risk = round(float(d_qty * d_sl_dist), 6)
    notional_r = round(notional, 6)

    sized = SizedOrder(
        symbol=spec.symbol,
        side=side,
        qty=qty,
        entry=entry_r,
        sl=sl_r,
        tp=tp_r,
        notional_usd=notional_r,
        required_margin_usd=margin_required,
        risk_usd=effective_risk,
        sl_pct=round(sl_pct_f, 8),
        friction_pct=round(friction_pct, 8),
        friction_r=round(friction_r, 6),
        estimated_fee_usd=estimated_fee_usd,
        risk_multiplier=round(mult, 4),
        effective_risk_pct=round((effective_risk / equity) * 100.0, 4) if equity > 0.0 else 0.0,
        sizing_reason=sizing_reason,
    )

    note = ""
    if clipped:
        note = (
            f"Tamaño recortado al margen libre "
            f"(nocional ${notional_r:,.2f}, margen ${margin_required:,.2f}, riesgo real ${effective_risk:,.2f})."
        )
    return OrderValidationResult(
        accepted=True,
        reason=note,
        reject_code="",
        order=sized,
        entry_price=entry_r,
        stop_loss=sl_r,
        take_profit=tp_r,
        quantity=qty,
        notional_usd=notional_r,
        margin_required_usd=margin_required,
        effective_risk_usd=effective_risk,
        clipped_by_margin=clipped,
    )
