"""Evaluación pura de oportunidad por activo y decisión de rotación para Auto (Solo Paper)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from trader.domain.engine.indicators import (
    IncrementalATR,
    IncrementalEMA,
    IncrementalRSI,
    RollingMean,
)
from trader.domain.models import Candle, MarketType


@dataclass(frozen=True, slots=True)
class AssetOpportunity:
    """Resumen cuantitativo de tradabilidad actual de un activo en una temporalidad fija."""

    symbol: str
    market: MarketType
    timeframe: str
    score: float  # 0..100
    volume_ratio: float
    atr_pct: float
    trend_separation_pct: float
    rsi: float
    reason: str


@dataclass(frozen=True, slots=True)
class AssetRotationDecision:
    """Decisión pura sobre si Auto debe cambiar del par actual a otro más favorable."""

    should_switch: bool
    target_symbol: str
    current_score: float
    target_score: float
    reason: str


def score_asset_opportunity(
    *,
    symbol: str,
    market: MarketType,
    timeframe: str,
    candles: Sequence[Candle],
) -> AssetOpportunity | None:
    """Puntúa de 0 a 100 qué tan operable está un activo ahora usando solo velas cerradas."""
    closed = [c for c in candles if c.is_closed]
    if len(closed) < 25:
        return None

    ema20 = IncrementalEMA(20)
    ema50 = IncrementalEMA(50)
    rsi14 = IncrementalRSI(14)
    atr14 = IncrementalATR(14)
    vol20 = RollingMean(20)

    recent_vol_ratios: list[float] = []
    recent_range_atrs: list[float] = []

    for c in closed:
        ef = ema20.update(c.close)
        es = ema50.update(c.close)
        rv = rsi14.update(c.close)
        av = atr14.update(c.high, c.low, c.close)
        vm = vol20.update(c.volume)

        if vm is not None and vm > 1e-12:
            recent_vol_ratios.append(c.volume / vm)
        if av is not None and av > 1e-12:
            recent_range_atrs.append((c.high - c.low) / av)

    last = closed[-1]
    if last.close <= 0.0 or ema20.value is None or atr14.value is None or rsi14.value is None:
        return None

    ef_val = ema20.value
    es_val = ema50.value if ema50.value is not None else ef_val
    atr_val = atr14.value
    rsi_val = rsi14.value
    atr_pct = (atr_val / last.close) * 100.0
    sep_pct = (abs(ef_val - es_val) / last.close) * 100.0

    # 1) Actividad / volumen real (Cripto) o expansión de rango vs ATR (Forex): 0..40 pts
    has_real_vol = market is MarketType.CRYPTO
    if has_real_vol and recent_vol_ratios:
        tail = recent_vol_ratios[-3:]
        vol_metric = max(sum(tail) / len(tail), tail[-1])
        if vol_metric >= 1.8:
            vol_pts = 40.0
        elif vol_metric >= 1.4:
            vol_pts = 32.0 + ((vol_metric - 1.4) / 0.4) * 8.0
        elif vol_metric >= 1.0:
            vol_pts = 18.0 + ((vol_metric - 1.0) / 0.4) * 14.0
        else:
            vol_pts = max(0.0, vol_metric * 18.0)
    elif recent_range_atrs:
        tail_r = recent_range_atrs[-3:]
        vol_metric = max(sum(tail_r) / len(tail_r), tail_r[-1])
        if vol_metric >= 1.35:
            vol_pts = 38.0
        elif vol_metric >= 0.95:
            vol_pts = 20.0 + ((vol_metric - 0.95) / 0.40) * 18.0
        else:
            vol_pts = max(0.0, vol_metric * 20.0)
    else:
        vol_metric = 0.0
        vol_pts = 0.0

    # 2) Volatilidad saludable (ni plano muerto ni pico caótico): 0..25 pts
    min_atr = 0.04 if has_real_vol else 0.015
    ideal_lo = 0.12 if has_real_vol else 0.04
    ideal_hi = 1.60 if has_real_vol else 0.45
    max_atr = 3.50 if has_real_vol else 1.20
    if atr_pct < min_atr:
        atr_pts = 3.0
    elif atr_pct < ideal_lo:
        atr_pts = 10.0 + ((atr_pct - min_atr) / max(ideal_lo - min_atr, 1e-6)) * 12.0
    elif atr_pct <= ideal_hi:
        atr_pts = 25.0
    elif atr_pct <= max_atr:
        atr_pts = 14.0
    else:
        atr_pts = 5.0

    # 3) Claridad direccional / setup cercano (EMA + precio + RSI): 0..35 pts
    dir_pts = 0.0
    if sep_pct >= (0.08 if has_real_vol else 0.03):
        dir_pts += 15.0
    elif sep_pct >= (0.03 if has_real_vol else 0.012):
        dir_pts += 9.0
    else:
        dir_pts += 3.0

    bull_align = ef_val > es_val and last.close > ef_val
    bear_align = ef_val < es_val and last.close < ef_val
    if bull_align or bear_align:
        dir_pts += 10.0

    if (bull_align and 50.0 <= rsi_val <= 68.0) or (bear_align and 32.0 <= rsi_val <= 50.0):
        dir_pts += 10.0
    elif rsi_val <= 30.0 or rsi_val >= 70.0:
        dir_pts += 6.0  # extremo operable por reversión

    total = round(max(0.0, min(100.0, vol_pts + atr_pts + dir_pts)), 1)

    vol_lbl = f"vol {vol_metric:.2f}×" if has_real_vol else f"exp {vol_metric:.2f}× ATR"
    if bull_align:
        bias_lbl = "impulso alcista"
    elif bear_align:
        bias_lbl = "impulso bajista"
    else:
        bias_lbl = "lateral"
    reason = f"{vol_lbl} · ATR {atr_pct:.2f}% · {bias_lbl}"

    return AssetOpportunity(
        symbol=symbol.upper(),
        market=market,
        timeframe=timeframe,
        score=total,
        volume_ratio=round(vol_metric, 3),
        atr_pct=round(atr_pct, 4),
        trend_separation_pct=round(sep_pct, 4),
        rsi=round(rsi_val, 2),
        reason=reason,
    )


def evaluate_asset_rotation(
    *,
    current_symbol: str,
    opportunities: Sequence[AssetOpportunity],
    open_symbols: frozenset[str] = frozenset(),
    max_open_positions: int = 3,
    min_score_margin: float = 12.0,
    min_target_score: float = 48.0,
) -> AssetRotationDecision:
    """Decide si Auto debe rotar a otro par libre más favorable (dejando abiertas vigiladas en 2º plano)."""
    cur_sym = current_symbol.upper()
    open_u = frozenset(s.upper() for s in open_symbols)
    by_sym = {op.symbol.upper(): op for op in opportunities}
    cur_op = by_sym.get(cur_sym)
    cur_score = cur_op.score if cur_op is not None else 0.0
    cur_has_open = cur_sym in open_u

    if len(open_u) >= max(1, int(max_open_positions)):
        return AssetRotationDecision(
            should_switch=False,
            target_symbol=cur_sym,
            current_score=cur_score,
            target_score=cur_score,
            reason=f"Cupo global {len(open_u)}/{max_open_positions} lleno; vigilando posiciones abiertas.",
        )

    candidates = [
        op
        for op in opportunities
        if op.symbol.upper() != cur_sym and op.symbol.upper() not in open_u
    ]
    if not candidates:
        return AssetRotationDecision(
            should_switch=False,
            target_symbol=cur_sym,
            current_score=cur_score,
            target_score=cur_score,
            reason="Sin otros candidatos libres disponibles para comparar.",
        )

    best = max(candidates, key=lambda op: op.score)
    if best.score < min_target_score:
        return AssetRotationDecision(
            should_switch=False,
            target_symbol=cur_sym,
            current_score=cur_score,
            target_score=best.score,
            reason=(
                f"Mercado tranquilo en general: mejor candidato libre ({best.symbol} {best.score:.0f}/100) "
                f"no supera el mínimo ({min_target_score:.0f}/100)."
            ),
        )

    # Si el par actual ya tiene una operación abierta (vigilada en 2º plano por OpenPositionsPricePoller),
    # no hace falta esperar aquí: pasamos al mejor par libre para aprovechar el resto del cupo global.
    if cur_has_open:
        return AssetRotationDecision(
            should_switch=True,
            target_symbol=best.symbol.upper(),
            current_score=cur_score,
            target_score=best.score,
            reason=(
                f"{cur_sym} con operación abierta (vigilada en 2º plano) → "
                f"buscando nueva oportunidad en {best.symbol} ({best.score:.0f}/100: {best.reason})."
            ),
        )

    if best.score < cur_score + min_score_margin:
        return AssetRotationDecision(
            should_switch=False,
            target_symbol=cur_sym,
            current_score=cur_score,
            target_score=best.score,
            reason=(
                f"{cur_sym} ({cur_score:.0f}/100) sigue competitivo frente a "
                f"{best.symbol} ({best.score:.0f}/100)."
            ),
        )

    return AssetRotationDecision(
        should_switch=True,
        target_symbol=best.symbol.upper(),
        current_score=cur_score,
        target_score=best.score,
        reason=(
            f"{cur_sym} con baja actividad ({cur_score:.0f}/100) → "
            f"{best.symbol} más activo ({best.score:.0f}/100: {best.reason})."
        ),
    )


# --- Grupos de criptos para AUTO PAR (ideales para dividir trabajo entre 2 PCs) ---

CRYPTO_ASSET_POOLS: dict[str, tuple[str, ...]] = {
    "all": (
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
        "BNBUSDT",
        "XRPUSDT",
        "ADAUSDT",
        "DOGEUSDT",
        "AVAXUSDT",
    ),
    "group_a": ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"),
    "group_b": ("AVAXUSDT", "ADAUSDT", "DOGEUSDT", "XRPUSDT"),
}

CRYPTO_ASSET_POOL_LABELS: dict[str, str] = {
    "all": "Todas las criptos (8 pares)",
    "group_a": "Grupo A · Líderes (BTC, ETH, SOL, BNB)",
    "group_b": "Grupo B · Altcoins (AVAX, ADA, DOGE, XRP)",
}


@dataclass(frozen=True, slots=True)
class AssetPoolAssessment:
    """Evaluación en vivo de un grupo de criptos para recomendar color (verde/amarillo/rojo)."""

    pool_id: str  # "all" | "group_a" | "group_b"
    label: str
    symbols: tuple[str, ...]
    score: float  # 0..100
    status: str  # "recomendado" | "cautela" | "no_recomendado"
    avg_range_pct: float
    avg_quote_vol_m: float
    reason: str


def _score_ticker_24h(abs_chg_pct: float, range_pct: float, quote_vol_usd: float) -> float:
    """Puntúa 0..100 un par cripto a partir de su ticker 24h (movimiento limpio + liquidez)."""
    # 1) Rango intradía saludable (ni plano muerto ni crash caótico): 0..55 pts
    if range_pct < 0.8:
        rng_pts = 8.0
    elif range_pct < 1.8:
        rng_pts = 18.0 + ((range_pct - 0.8) / 1.0) * 20.0
    elif range_pct <= 9.0:
        rng_pts = 55.0
    elif range_pct <= 16.0:
        rng_pts = 38.0 - ((range_pct - 9.0) / 7.0) * 18.0
    else:
        rng_pts = 10.0  # volatilidad caótica

    # 2) Liquidez 24h en USD: 0..30 pts
    vol_m = max(0.0, quote_vol_usd) / 1_000_000.0
    if vol_m >= 250.0:
        vol_pts = 30.0
    elif vol_m >= 50.0:
        vol_pts = 20.0 + ((vol_m - 50.0) / 200.0) * 10.0
    elif vol_m >= 15.0:
        vol_pts = 10.0 + ((vol_m - 15.0) / 35.0) * 10.0
    else:
        vol_pts = 4.0

    # 3) Dirección limpia (cambio neto saludable sin ser vertical extremo): 0..15 pts
    if 0.6 <= abs_chg_pct <= 7.0:
        dir_pts = 15.0
    elif abs_chg_pct < 0.6:
        dir_pts = 6.0
    elif abs_chg_pct <= 12.0:
        dir_pts = 9.0
    else:
        dir_pts = 3.0

    return max(0.0, min(100.0, rng_pts + vol_pts + dir_pts))


def assess_crypto_asset_pools(
    ticker_metrics: dict[str, tuple[float, float, float]],
) -> tuple[AssetPoolAssessment, ...]:
    """Clasifica los grupos de criptos en verde/amarillo/rojo según actividad y liquidez actual.

    `ticker_metrics[symbol] = (abs_change_24h_pct, range_24h_pct, quote_volume_usd)`
    """
    assessments: list[AssetPoolAssessment] = []
    for pool_id in ("all", "group_a", "group_b"):
        syms = CRYPTO_ASSET_POOLS[pool_id]
        label = CRYPTO_ASSET_POOL_LABELS[pool_id]
        scores: list[float] = []
        ranges: list[float] = []
        vols_m: list[float] = []
        for s in syms:
            m = ticker_metrics.get(s.upper())
            if m is None:
                continue
            abs_chg, rng_pct, q_vol = m
            scores.append(_score_ticker_24h(abs_chg, rng_pct, q_vol))
            ranges.append(max(0.0, rng_pct))
            vols_m.append(max(0.0, q_vol) / 1_000_000.0)
        if not scores:
            assessments.append(
                AssetPoolAssessment(
                    pool_id=pool_id,
                    label=label,
                    symbols=syms,
                    score=50.0,
                    status="cautela",
                    avg_range_pct=0.0,
                    avg_quote_vol_m=0.0,
                    reason="Sin lectura de mercado aún (modo offline o cargando).",
                )
            )
            continue
        avg_sc = round(sum(scores) / len(scores), 1)
        avg_rng = round(sum(ranges) / len(ranges), 2)
        avg_vol_m = round(sum(vols_m) / len(vols_m), 1)
        if avg_sc >= 68.0:
            status = "recomendado"
            reason = f"Recomendado ahora ({avg_sc:.0f}/100 · rango 24h {avg_rng:.1f}%, vol ${avg_vol_m:,.0f}M)."
        elif avg_sc >= 48.0:
            status = "cautela"
            reason = f"Moderado ({avg_sc:.0f}/100 · rango 24h {avg_rng:.1f}%, vol ${avg_vol_m:,.0f}M)."
        else:
            status = "no_recomendado"
            reason = f"Poco favorable ahora ({avg_sc:.0f}/100 · mercado muy plano o caótico: rango {avg_rng:.1f}%)."
        assessments.append(
            AssetPoolAssessment(
                pool_id=pool_id,
                label=label,
                symbols=syms,
                score=avg_sc,
                status=status,
                avg_range_pct=avg_rng,
                avg_quote_vol_m=avg_vol_m,
                reason=reason,
            )
        )
    return tuple(assessments)
