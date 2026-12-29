"""Clasificador puro O(1) de régimen de mercado en dominio."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from trader.domain.engine.hub import MarketSnapshot
from trader.domain.models import MarketType


class MarketRegime(str, Enum):
    TRENDING = "trending"
    RANGING = "ranging"
    SQUEEZE = "squeeze"
    VOLATILE = "volatile"


@dataclass(frozen=True, slots=True)
class RegimeState:
    regime: MarketRegime
    adx: float
    ema_spread_pct: float
    atr_pct: float
    is_squeeze: bool
    reason: str


def classify_regime(snapshot: MarketSnapshot) -> RegimeState:
    """Clasifica el régimen actual a partir de MarketSnapshot (0 dependencias externas)."""
    adx = snapshot.adx if snapshot.adx is not None else 0.0
    atr_pct = snapshot.atr_pct if snapshot.atr_pct is not None else 0.0
    range_atr = snapshot.range_atr_ratio if snapshot.range_atr_ratio is not None else 0.0

    ema_spread_pct = 0.0
    if (
        snapshot.ema_fast is not None
        and snapshot.ema_slow is not None
        and snapshot.candle.close > 0.0
    ):
        ema_spread_pct = abs(snapshot.ema_fast - snapshot.ema_slow) / snapshot.candle.close * 100.0

    is_squeeze = (
        snapshot.bb_upper is not None
        and snapshot.bb_lower is not None
        and snapshot.kc_upper is not None
        and snapshot.kc_lower is not None
        and snapshot.bb_upper < snapshot.kc_upper
        and snapshot.bb_lower > snapshot.kc_lower
    )

    # 1. Volatilidad extrema (protección contra noticias / latigazos)
    atr_extreme = 2.0 if snapshot.candle.market is MarketType.CRYPTO else 0.55
    if (atr_pct >= atr_extreme) or (range_atr >= 3.2 and atr_pct >= atr_extreme * 0.45):
        return RegimeState(
            regime=MarketRegime.VOLATILE,
            adx=adx,
            ema_spread_pct=ema_spread_pct,
            atr_pct=atr_pct,
            is_squeeze=is_squeeze,
            reason=f"Volatilidad extrema (ATR {atr_pct:.2f}%, vela {range_atr:.1f}× ATR); conviene pausar.",
        )

    # 2. Compresión (Bollinger dentro de Keltner)
    if is_squeeze:
        return RegimeState(
            regime=MarketRegime.SQUEEZE,
            adx=adx,
            ema_spread_pct=ema_spread_pct,
            atr_pct=atr_pct,
            is_squeeze=True,
            reason="Compresión activa (Bollinger dentro de Keltner): posible ruptura inminente.",
        )

    # 3. Tendencia vs Rango (ADX 14 Wilder + separación EMA 20/50)
    if snapshot.adx is not None:
        if adx >= 22.0 and ema_spread_pct >= 0.03:
            return RegimeState(
                regime=MarketRegime.TRENDING,
                adx=adx,
                ema_spread_pct=ema_spread_pct,
                atr_pct=atr_pct,
                is_squeeze=False,
                reason=f"Mercado en TENDENCIA (ADX {adx:.1f}, EMAs separadas {ema_spread_pct:.2f}%).",
            )
        if adx < 20.0:
            return RegimeState(
                regime=MarketRegime.RANGING,
                adx=adx,
                ema_spread_pct=ema_spread_pct,
                atr_pct=atr_pct,
                is_squeeze=False,
                reason=f"Mercado en RANGO lateral (ADX {adx:.1f} < 20): estrategias tendenciales pierden precisión.",
            )
        # Zona gris 20..22: desempate por separación de EMAs
        if ema_spread_pct >= 0.12:
            return RegimeState(
                regime=MarketRegime.TRENDING,
                adx=adx,
                ema_spread_pct=ema_spread_pct,
                atr_pct=atr_pct,
                is_squeeze=False,
                reason=f"Tendencia moderada (ADX {adx:.1f}, separación EMAs {ema_spread_pct:.2f}%).",
            )
        return RegimeState(
            regime=MarketRegime.RANGING,
            adx=adx,
            ema_spread_pct=ema_spread_pct,
            atr_pct=atr_pct,
            is_squeeze=False,
            reason=f"Mercado sin fuerza direccional clara (ADX {adx:.1f}).",
        )

    # Fallback mientras ADX calienta
    if ema_spread_pct >= 0.15:
        return RegimeState(
            regime=MarketRegime.TRENDING,
            adx=adx,
            ema_spread_pct=ema_spread_pct,
            atr_pct=atr_pct,
            is_squeeze=False,
            reason=f"Tendencia preliminar por separación de EMAs ({ema_spread_pct:.2f}%).",
        )
    return RegimeState(
        regime=MarketRegime.RANGING,
        adx=adx,
        ema_spread_pct=ema_spread_pct,
        atr_pct=atr_pct,
        is_squeeze=False,
        reason="Mercado lateral / esperando dirección clara.",
    )
