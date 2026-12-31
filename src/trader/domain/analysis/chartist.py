"""Detectores determinísticos y estrictamente causales del Auxiliar Chartista (Python puro).

Reglas de diseño:
- 0 librerías externas (100% Python puro).
- Corre ÚNICAMENTE al cierre oficial de vela (is_closed=True) -> 0 µs en ticks intravela.
- Cero repaint y cero look-ahead: jamás lee velas futuras; los pivotes usan SwingDetector
  confirmado estrictamente en t + k.
- Exactamente 6 detectores limpios (4 de velas + 2 figuras chartistas) para evitar sobreajuste.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from trader.domain.engine.indicators import IncrementalATR, IncrementalEMA
from trader.domain.engine.swing_detector import SwingDetector, SwingPivot
from trader.domain.journal.levels import (
    compute_sl_from_atr,
    compute_structural_sl_tp,
    compute_tp_from_rr,
    validate_sl_tp,
)
from trader.domain.models import Candle, MarketType, Side

CHARTIST_PATTERN_IDS: tuple[str, ...] = (
    "chartist_engulfing",
    "chartist_pinbar",
    "chartist_inside_breakout",
    "chartist_three_drive",
    "chartist_morning_evening_star",
    "chartist_doji_reversal",
    "chartist_flag_pennant",
    "chartist_double_top_bottom",
    "chartist_triangle_breakout",
    "chartist_head_shoulders",
)

CHARTIST_PATTERN_NAMES: dict[str, str] = {
    "chartist_engulfing": "Envolvente (Engulfing)",
    "chartist_pinbar": "Pin Bar (Martillo / Shooting Star)",
    "chartist_inside_breakout": "Ruptura Inside Bar",
    "chartist_three_drive": "Tres Soldados / Tres Cuervos",
    "chartist_morning_evening_star": "Estrella Mañana / Tarde",
    "chartist_doji_reversal": "Doji con Confirmación",
    "chartist_flag_pennant": "Bandera / Banderín",
    "chartist_double_top_bottom": "Doble Techo / Doble Suelo",
    "chartist_triangle_breakout": "Ruptura de Triángulo",
    "chartist_head_shoulders": "Hombro-Cabeza-Hombro",
}


def is_chartist_pattern(group_id: str) -> bool:
    return group_id in CHARTIST_PATTERN_NAMES


@dataclass(frozen=True, slots=True)
class ChartistSignal:
    """Detección inmutable emitida al cierre de vela por el Auxiliar Chartista."""

    pattern_id: str
    symbol: str
    timeframe: str
    market: MarketType
    direction: Side
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence_raw: float
    context_tags: tuple[str, ...]
    atr: float
    regime: str
    mtf_aligned: bool | None
    relative_volume: float
    timestamp_ms: int
    reason: str


def _candle_body(c: Candle) -> float:
    return abs(c.close - c.open)


def _candle_range(c: Candle) -> float:
    return max(0.0, c.high - c.low)


def _is_bull(c: Candle) -> bool:
    return c.close > c.open


def _is_bear(c: Candle) -> bool:
    return c.close < c.open


def _build_levels(
    *,
    side: Side,
    entry: float,
    atr: float,
    structural_sl: float | None,
    sl_atr_mult: float = 1.5,
    rr_reward: float = 2.0,
    market: MarketType = MarketType.CRYPTO,
    obstacle_price: float | None = None,
) -> tuple[float, float]:
    """Calcula SL/TP estructurales compensando fricción y ajustando ante obstáculos mayores."""
    fee_bps = 5.0 if market is MarketType.CRYPTO else 0.0
    spread_bps = 2.0 if market is MarketType.CRYPTO else 1.5
    min_sl_pct = 0.15 if market is MarketType.CRYPTO else 0.05
    res = compute_structural_sl_tp(
        side=side,
        entry_price=entry,
        atr=atr,
        strategy_group_id="chartist_pattern",
        structural_sl_anchor=structural_sl,
        anchor_includes_buffer=True,
        obstacle_price=obstacle_price,
        min_sl_pct=min_sl_pct,
        fee_bps_per_side=fee_bps,
        spread_bps=spread_bps,
        tick_size=0.0,
        target_net_rr=rr_reward,
        fallback_sl_atr_mult=sl_atr_mult,
        min_sl_atr=0.85,
        max_sl_atr=2.60,
        enforce_obstacle_rejection=False,
    )
    if res.accepted and validate_sl_tp(side, entry, res.stop_loss, res.take_profit).valid:
        return res.stop_loss, res.take_profit
    fallback_sl = compute_sl_from_atr(side, entry, atr, sl_atr_mult)
    return fallback_sl, compute_tp_from_rr(side, entry, fallback_sl, 1.0, rr_reward)


class ChartistDetectorEngine:
    """Motor incremental y causal de los 6 patrones del Auxiliar Chartista para un (symbol, timeframe)."""

    def __init__(
        self,
        *,
        atr_period: int = 14,
        swing_k: int = 2,
        sl_atr_mult: float = 1.5,
        rr_reward: float = 2.0,
    ) -> None:
        self._atr = IncrementalATR(atr_period)
        self._ema50 = IncrementalEMA(50)
        self._ema200 = IncrementalEMA(200)
        self._swing = SwingDetector(window_k=swing_k, min_atr_impulse=1.2)
        # Pivotes causales mayores (k=3, >= 2.0 ATR) para ajuste de TP ante obstáculos sin sobre-filtrar
        self._major_swing = SwingDetector(window_k=3, min_atr_impulse=2.0)
        self._sl_atr_mult = float(sl_atr_mult)
        self._rr_reward = float(rr_reward)

        self._candles: deque[Candle] = deque(maxlen=64)
        self._volumes: deque[float] = deque(maxlen=25)
        self._confirmed_highs: deque[SwingPivot] = deque(maxlen=12)
        self._confirmed_lows: deque[SwingPivot] = deque(maxlen=12)
        self._major_highs: deque[SwingPivot] = deque(maxlen=6)
        self._major_lows: deque[SwingPivot] = deque(maxlen=6)
        self._last_high_ms: int = -1
        self._last_low_ms: int = -1
        self._last_major_high_ms: int = -1
        self._last_major_low_ms: int = -1
        self._fired_double_top_pair: tuple[int, int] | None = None
        self._fired_double_bot_pair: tuple[int, int] | None = None
        self._fired_hch_top_key: tuple[int, int, int] | None = None
        self._fired_hch_bot_key: tuple[int, int, int] | None = None
        self._last_flag_ms: int = -1
        self._last_triangle_ms: int = -1

    def on_closed_candle(
        self,
        candle: Candle,
        *,
        regime: str = "unknown",
        mtf_aligned: bool | None = None,
        allowed_patterns: frozenset[str] | None = None,
    ) -> list[ChartistSignal]:
        """Procesa una vela cerrada y devuelve las señales chartistas confirmadas en ese cierre.

        Si `candle.is_closed` es False, retorna `[]` de inmediato (0 costo y 0 repaint).
        """
        if not candle.is_closed:
            return []

        atr = self._atr.update(candle.high, candle.low, candle.close)
        ema50 = self._ema50.update(candle.close)
        ema200 = self._ema200.update(candle.close)

        # Relativo de volumen causal (contra las velas previas)
        prev_vol_avg = (
            (sum(self._volumes) / len(self._volumes))
            if self._volumes
            else 0.0
        )
        rel_vol = (candle.volume / prev_vol_avg) if (prev_vol_avg > 1e-12 and candle.volume > 0.0) else 1.0
        self._volumes.append(max(0.0, candle.volume))

        # Actualizar SwingDetector estrictamente causal (pivote confirmado en t + k)
        self._swing.update(candle, atr)
        if self._swing.last_high is not None and self._swing.last_high.pivot_time_ms != self._last_high_ms:
            self._last_high_ms = self._swing.last_high.pivot_time_ms
            self._confirmed_highs.append(self._swing.last_high)
        if self._swing.last_low is not None and self._swing.last_low.pivot_time_ms != self._last_low_ms:
            self._last_low_ms = self._swing.last_low.pivot_time_ms
            self._confirmed_lows.append(self._swing.last_low)

        self._major_swing.update(candle, atr)
        if (
            self._major_swing.last_high is not None
            and self._major_swing.last_high.pivot_time_ms != self._last_major_high_ms
        ):
            self._last_major_high_ms = self._major_swing.last_high.pivot_time_ms
            self._major_highs.append(self._major_swing.last_high)
        if (
            self._major_swing.last_low is not None
            and self._major_swing.last_low.pivot_time_ms != self._last_major_low_ms
        ):
            self._last_major_low_ms = self._major_swing.last_low.pivot_time_ms
            self._major_lows.append(self._major_swing.last_low)

        self._candles.append(candle)
        if atr is None or atr <= 1e-12 or len(self._candles) < 3:
            return []

        tags = self._build_context_tags(candle.close, atr, ema50, ema200, regime, mtf_aligned)
        signals: list[ChartistSignal] = []

        def _want(pid: str) -> bool:
            return allowed_patterns is None or pid in allowed_patterns

        # --- 4 patrones de velas japonesas (ventana 1..4 velas, < 5 µs) ---
        if _want("chartist_engulfing"):
            sig = self._detect_engulfing(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if _want("chartist_pinbar"):
            sig = self._detect_pinbar(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if _want("chartist_inside_breakout"):
            sig = self._detect_inside_breakout(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if _want("chartist_three_drive"):
            sig = self._detect_three_drive(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if _want("chartist_morning_evening_star"):
            sig = self._detect_morning_evening_star(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if _want("chartist_doji_reversal"):
            sig = self._detect_doji_reversal(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        # --- 4 figuras chartistas causales (ventana 12..60 velas, < 60 µs al cierre) ---
        if _want("chartist_flag_pennant") and len(self._candles) >= 15:
            sig = self._detect_flag_pennant(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if _want("chartist_double_top_bottom") and len(self._candles) >= 15:
            sig = self._detect_double_top_bottom(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if _want("chartist_triangle_breakout") and len(self._candles) >= 14:
            sig = self._detect_triangle_breakout(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if _want("chartist_head_shoulders") and len(self._candles) >= 20:
            sig = self._detect_head_shoulders(candle, atr, tags, regime, mtf_aligned, rel_vol)
            if sig is not None:
                signals.append(sig)

        if signals and atr > 0.0:
            refined: list[ChartistSignal] = []
            for sig in signals:
                obs = self._nearest_major_obstacle(sig.direction, sig.entry_price, atr)
                if obs is not None:
                    res = compute_structural_sl_tp(
                        side=sig.direction,
                        entry_price=sig.entry_price,
                        atr=atr,
                        strategy_group_id=sig.pattern_id,
                        structural_sl_anchor=sig.stop_loss,
                        anchor_includes_buffer=True,
                        obstacle_price=obs,
                        min_sl_pct=0.15 if sig.market is MarketType.CRYPTO else 0.05,
                        fee_bps_per_side=5.0 if sig.market is MarketType.CRYPTO else 0.0,
                        spread_bps=2.0 if sig.market is MarketType.CRYPTO else 1.5,
                        target_net_rr=self._rr_reward,
                        fallback_sl_atr_mult=self._sl_atr_mult,
                        enforce_obstacle_rejection=False,
                    )
                    if res.accepted and res.tp_adjusted_for_obstacle:
                        sig = ChartistSignal(
                            pattern_id=sig.pattern_id,
                            symbol=sig.symbol,
                            timeframe=sig.timeframe,
                            market=sig.market,
                            direction=sig.direction,
                            entry_price=sig.entry_price,
                            stop_loss=res.stop_loss,
                            take_profit=res.take_profit,
                            confidence_raw=sig.confidence_raw,
                            context_tags=sig.context_tags,
                            atr=sig.atr,
                            regime=sig.regime,
                            mtf_aligned=sig.mtf_aligned,
                            relative_volume=sig.relative_volume,
                            timestamp_ms=sig.timestamp_ms,
                            reason=f"{sig.reason} · {res.note}",
                        )
                refined.append(sig)
            return refined

        return signals

    def _nearest_major_obstacle(self, side: Side, entry: float, atr: float) -> float | None:
        """Devuelve el pivote mayor causal más cercano del lado del TP (solo muros significativos)."""
        max_dist = atr * 5.0
        if side is Side.BUY:
            cands = [p.price for p in self._major_highs if entry < p.price <= entry + max_dist]
            return min(cands) if cands else None
        cands = [p.price for p in self._major_lows if (entry - max_dist) <= p.price < entry]
        return max(cands) if cands else None

    @staticmethod
    def _build_context_tags(
        price: float,
        atr: float,
        ema50: float | None,
        ema200: float | None,
        regime: str,
        mtf_aligned: bool | None,
    ) -> tuple[str, ...]:
        out: list[str] = [f"regime:{regime or 'unknown'}"]
        if mtf_aligned is True:
            out.append("mtf:aligned")
        elif mtf_aligned is False:
            out.append("mtf:counter")
        if ema50 is not None and atr > 0.0:
            dist50 = (price - ema50) / atr
            out.append(f"ema50_atr:{dist50:+.2f}")
        if ema200 is not None and atr > 0.0:
            dist200 = (price - ema200) / atr
            out.append(f"ema200_atr:{dist200:+.2f}")
        return tuple(out)

    # ------------------------------------------------------------------
    # Detector 1: Envolvente (chartist_engulfing)
    # ------------------------------------------------------------------

    def _detect_engulfing(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        prev = self._candles[-2]
        cur_body = _candle_body(cur)
        prev_body = _candle_body(prev)
        if cur_body < 0.60 * atr or prev_body <= 1e-12:
            return None

        # Envolvente alcista: vela previa bajista, actual alcista absorbiendo cuerpo previo
        if _is_bear(prev) and _is_bull(cur) and cur.open <= prev.close and cur.close >= prev.open:
            struct_sl = min(cur.low, prev.low) - 0.15 * atr
            sl, tp = _build_levels(
                side=Side.BUY,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            ratio = cur_body / max(prev_body, 1e-9)
            conf = min(0.95, 0.55 + 0.15 * min(2.0, ratio - 1.0) + 0.10 * min(1.0, cur_body / atr))
            return ChartistSignal(
                pattern_id="chartist_engulfing",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.BUY,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=round(conf, 3),
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason=f"Envolvente alcista (cuerpo {cur_body / atr:.2f}× ATR absorbe vela previa).",
            )

        # Envolvente bajista: vela previa alcista, actual bajista absorbiendo cuerpo previo
        if _is_bull(prev) and _is_bear(cur) and cur.open >= prev.close and cur.close <= prev.open:
            struct_sl = max(cur.high, prev.high) + 0.15 * atr
            sl, tp = _build_levels(
                side=Side.SELL,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            ratio = cur_body / max(prev_body, 1e-9)
            conf = min(0.95, 0.55 + 0.15 * min(2.0, ratio - 1.0) + 0.10 * min(1.0, cur_body / atr))
            return ChartistSignal(
                pattern_id="chartist_engulfing",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.SELL,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=round(conf, 3),
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason=f"Envolvente bajista (cuerpo {cur_body / atr:.2f}× ATR absorbe vela previa).",
            )
        return None

    # ------------------------------------------------------------------
    # Detector 2: Pin Bar — Martillo / Shooting Star (chartist_pinbar)
    # ------------------------------------------------------------------

    def _detect_pinbar(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        rng = _candle_range(cur)
        if rng < 0.65 * atr or rng <= 1e-12:
            return None
        body = _candle_body(cur)
        eff_body = max(body, 0.05 * rng)
        upper_wick = cur.high - max(cur.open, cur.close)
        lower_wick = min(cur.open, cur.close) - cur.low
        close_pos = (cur.close - cur.low) / rng  # 0=fondo, 1=techo

        # Martillo alcista: mecha inferior >= 2.0× cuerpo, cierre en el tercio superior (>= 0.66)
        if lower_wick >= 2.0 * eff_body and upper_wick <= 0.35 * lower_wick and close_pos >= 0.66:
            struct_sl = cur.low - 0.15 * atr
            sl, tp = _build_levels(
                side=Side.BUY,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            wick_ratio = lower_wick / eff_body
            conf = min(0.95, 0.55 + 0.10 * min(3.0, wick_ratio - 1.5))
            return ChartistSignal(
                pattern_id="chartist_pinbar",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.BUY,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=round(conf, 3),
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason=f"Pin Bar alcista (mecha rechazo {wick_ratio:.1f}× cuerpo, cierre en tercio superior).",
            )

        # Shooting Star bajista: mecha superior >= 2.0× cuerpo, cierre en el tercio inferior (<= 0.34)
        if upper_wick >= 2.0 * eff_body and lower_wick <= 0.35 * upper_wick and close_pos <= 0.34:
            struct_sl = cur.high + 0.15 * atr
            sl, tp = _build_levels(
                side=Side.SELL,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            wick_ratio = upper_wick / eff_body
            conf = min(0.95, 0.55 + 0.10 * min(3.0, wick_ratio - 1.5))
            return ChartistSignal(
                pattern_id="chartist_pinbar",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.SELL,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=round(conf, 3),
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason=f"Pin Bar bajista (mecha rechazo {wick_ratio:.1f}× cuerpo, cierre en tercio inferior).",
            )
        return None

    # ------------------------------------------------------------------
    # Detector 3: Ruptura de Inside Bar (chartist_inside_breakout)
    # ------------------------------------------------------------------

    def _detect_inside_breakout(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        if len(self._candles) < 3:
            return None
        mother = self._candles[-3]
        inside = self._candles[-2]
        m_rng = _candle_range(mother)
        i_rng = _candle_range(inside)
        if m_rng < 0.70 * atr or i_rng <= 1e-12:
            return None
        # Inside bar estricta y comprimida dentro de la vela madre
        if not (inside.high <= mother.high and inside.low >= mother.low and i_rng <= 0.75 * m_rng):
            return None

        if cur.close > mother.high and _is_bull(cur):
            struct_sl = inside.low - 0.15 * atr
            sl, tp = _build_levels(
                side=Side.BUY,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            return ChartistSignal(
                pattern_id="chartist_inside_breakout",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.BUY,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=0.68,
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason=f"Ruptura alcista de Inside Bar (cierre > máximo madre {mother.high:,.5f}).",
            )

        if cur.close < mother.low and _is_bear(cur):
            struct_sl = inside.high + 0.15 * atr
            sl, tp = _build_levels(
                side=Side.SELL,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            return ChartistSignal(
                pattern_id="chartist_inside_breakout",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.SELL,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=0.68,
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason=f"Ruptura bajista de Inside Bar (cierre < mínimo madre {mother.low:,.5f}).",
            )
        return None

    # ------------------------------------------------------------------
    # Detector 4: Tres Soldados / Tres Cuervos (chartist_three_drive)
    # ------------------------------------------------------------------

    def _detect_three_drive(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        if len(self._candles) < 3:
            return None
        c1, c2, c3 = self._candles[-3], self._candles[-2], cur
        b1, b2, b3 = _candle_body(c1), _candle_body(c2), _candle_body(c3)
        min_b = 0.55 * atr
        if b1 < min_b or b2 < min_b or b3 < min_b:
            return None

        # Tres Soldados Blancos
        if _is_bull(c1) and _is_bull(c2) and _is_bull(c3):
            opens_inside = (c1.open <= c2.open <= c1.close) and (c2.open <= c3.open <= c2.close)
            closes_higher = c2.close > c1.close and c3.close > c2.close
            small_upper_wicks = (
                (c1.high - c1.close) <= 0.35 * b1
                and (c2.high - c2.close) <= 0.35 * b2
                and (c3.high - c3.close) <= 0.35 * b3
            )
            if opens_inside and closes_higher and small_upper_wicks:
                struct_sl = c2.low - 0.15 * atr
                sl, tp = _build_levels(
                    side=Side.BUY,
                    entry=cur.close,
                    atr=atr,
                    structural_sl=struct_sl,
                    sl_atr_mult=self._sl_atr_mult,
                    rr_reward=self._rr_reward,
                )
                return ChartistSignal(
                    pattern_id="chartist_three_drive",
                    symbol=cur.symbol.upper(),
                    timeframe=cur.timeframe,
                    market=cur.market,
                    direction=Side.BUY,
                    entry_price=cur.close,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence_raw=0.72,
                    context_tags=tags,
                    atr=atr,
                    regime=regime,
                    mtf_aligned=mtf_aligned,
                    relative_volume=rel_vol,
                    timestamp_ms=cur.close_time_ms,
                    reason="Tres Soldados Blancos (3 cuerpos alcistas >= 0.55× ATR consecutivos).",
                )

        # Tres Cuervos Negros
        if _is_bear(c1) and _is_bear(c2) and _is_bear(c3):
            opens_inside = (c1.close <= c2.open <= c1.open) and (c2.close <= c3.open <= c2.open)
            closes_lower = c2.close < c1.close and c3.close < c2.close
            small_lower_wicks = (
                (c1.close - c1.low) <= 0.35 * b1
                and (c2.close - c2.low) <= 0.35 * b2
                and (c3.close - c3.low) <= 0.35 * b3
            )
            if opens_inside and closes_lower and small_lower_wicks:
                struct_sl = c2.high + 0.15 * atr
                sl, tp = _build_levels(
                    side=Side.SELL,
                    entry=cur.close,
                    atr=atr,
                    structural_sl=struct_sl,
                    sl_atr_mult=self._sl_atr_mult,
                    rr_reward=self._rr_reward,
                )
                return ChartistSignal(
                    pattern_id="chartist_three_drive",
                    symbol=cur.symbol.upper(),
                    timeframe=cur.timeframe,
                    market=cur.market,
                    direction=Side.SELL,
                    entry_price=cur.close,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence_raw=0.72,
                    context_tags=tags,
                    atr=atr,
                    regime=regime,
                    mtf_aligned=mtf_aligned,
                    relative_volume=rel_vol,
                    timestamp_ms=cur.close_time_ms,
                    reason="Tres Cuervos Negros (3 cuerpos bajistas >= 0.55× ATR consecutivos).",
                )
        return None

    # ------------------------------------------------------------------
    # Detector 5: Bandera / Banderín (chartist_flag_pennant)
    # ------------------------------------------------------------------

    def _detect_flag_pennant(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        buf = list(self._candles)
        n = len(buf)
        if n < 15:
            return None
        # Evitar disparos duplicados en velas consecutivas de la misma ruptura
        if self._last_flag_ms > 0 and (cur.close_time_ms - self._last_flag_ms) < 5 * max(
            1, cur.close_time_ms - cur.open_time_ms
        ):
            return None

        # Probar longitudes de pausa ordenada (5..20 velas antes de la vela actual de ruptura)
        max_pause = min(20, n - 7)
        for pause_len in range(5, max_pause + 1):
            pause = buf[n - 1 - pause_len : n - 1]
            pause_hi = max(c.high for c in pause)
            pause_lo = min(c.low for c in pause)
            pause_avg_rng = sum(_candle_range(c) for c in pause) / pause_len

            # ¿La vela actual rompe el extremo superior o inferior de la pausa?
            bull_break = cur.close > pause_hi and _is_bull(cur)
            bear_break = cur.close < pause_lo and _is_bear(cur)
            if not (bull_break or bear_break):
                continue

            # Buscar mástil previo de 5..12 velas inmediatamente antes de la pausa
            pole_end = n - 1 - pause_len
            max_pole = min(12, pole_end)
            for pole_len in range(5, max_pole + 1):
                pole = buf[pole_end - pole_len : pole_end]
                pole_avg_rng = sum(_candle_range(c) for c in pole) / pole_len
                if pole_avg_rng <= 1e-12:
                    continue
                # Compresión de rango en la pausa respecto al mástil
                if pause_avg_rng > 0.80 * pole_avg_rng:
                    continue

                # Volumen decreciente si hay volumen real (Cripto)
                pole_vol = sum(c.volume for c in pole) / pole_len
                pause_vol = sum(c.volume for c in pause) / pause_len
                if cur.market is MarketType.CRYPTO and pole_vol > 0.0 and pause_vol > 0.95 * pole_vol:
                    continue

                if bull_break:
                    pole_lo = min(c.low for c in pole)
                    pole_hi = max(c.high for c in pole)
                    pole_move = pole_hi - pole_lo
                    if pole_move < 2.5 * atr:
                        continue
                    # El mástil debe terminar cerca del techo (impulso alcista)
                    if pole[-1].close < pole_lo + 0.65 * pole_move:
                        continue
                    # Retroceso de la pausa <= 50% del mástil
                    retrace = (pole_hi - pause_lo) / pole_move
                    if retrace > 0.50 or pause_hi > pole_hi + 0.35 * atr:
                        continue

                    struct_sl = pause_lo - 0.15 * atr
                    sl, tp = _build_levels(
                        side=Side.BUY,
                        entry=cur.close,
                        atr=atr,
                        structural_sl=struct_sl,
                        sl_atr_mult=self._sl_atr_mult,
                        rr_reward=self._rr_reward,
                    )
                    self._last_flag_ms = cur.close_time_ms
                    return ChartistSignal(
                        pattern_id="chartist_flag_pennant",
                        symbol=cur.symbol.upper(),
                        timeframe=cur.timeframe,
                        market=cur.market,
                        direction=Side.BUY,
                        entry_price=cur.close,
                        stop_loss=sl,
                        take_profit=tp,
                        confidence_raw=0.76,
                        context_tags=tags,
                        atr=atr,
                        regime=regime,
                        mtf_aligned=mtf_aligned,
                        relative_volume=rel_vol,
                        timestamp_ms=cur.close_time_ms,
                        reason=(
                            f"Bandera alcista: mástil {pole_move / atr:.1f}× ATR, "
                            f"pausa {pause_len}v (retroceso {retrace * 100:.0f}%) y ruptura al cierre."
                        ),
                    )

                if bear_break:
                    pole_hi = max(c.high for c in pole)
                    pole_lo = min(c.low for c in pole)
                    pole_move = pole_hi - pole_lo
                    if pole_move < 2.5 * atr:
                        continue
                    if pole[-1].close > pole_hi - 0.65 * pole_move:
                        continue
                    retrace = (pause_hi - pole_lo) / pole_move
                    if retrace > 0.50 or pause_lo < pole_lo - 0.35 * atr:
                        continue

                    struct_sl = pause_hi + 0.15 * atr
                    sl, tp = _build_levels(
                        side=Side.SELL,
                        entry=cur.close,
                        atr=atr,
                        structural_sl=struct_sl,
                        sl_atr_mult=self._sl_atr_mult,
                        rr_reward=self._rr_reward,
                    )
                    self._last_flag_ms = cur.close_time_ms
                    return ChartistSignal(
                        pattern_id="chartist_flag_pennant",
                        symbol=cur.symbol.upper(),
                        timeframe=cur.timeframe,
                        market=cur.market,
                        direction=Side.SELL,
                        entry_price=cur.close,
                        stop_loss=sl,
                        take_profit=tp,
                        confidence_raw=0.76,
                        context_tags=tags,
                        atr=atr,
                        regime=regime,
                        mtf_aligned=mtf_aligned,
                        relative_volume=rel_vol,
                        timestamp_ms=cur.close_time_ms,
                        reason=(
                            f"Bandera bajista: mástil {pole_move / atr:.1f}× ATR, "
                            f"pausa {pause_len}v (retroceso {retrace * 100:.0f}%) y ruptura al cierre."
                        ),
                    )
        return None

    # ------------------------------------------------------------------
    # Detector 6: Doble Techo / Doble Suelo (chartist_double_top_bottom)
    # ------------------------------------------------------------------

    def _detect_double_top_bottom(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        prev = self._candles[-2]

        # Doble Techo (SELL): 2 Swing Highs confirmados con diferencia <= 0.35× ATR y valle intermedio (neckline)
        if len(self._confirmed_highs) >= 2:
            h1, h2 = self._confirmed_highs[-2], self._confirmed_highs[-1]
            pair_key = (h1.pivot_time_ms, h2.pivot_time_ms)
            if (
                pair_key != self._fired_double_top_pair
                and h2.confirmed_at_ms <= cur.close_time_ms
                and abs(h1.price - h2.price) <= 0.35 * atr
            ):
                between = [
                    c.low
                    for c in self._candles
                    if h1.pivot_time_ms < c.open_time_ms < h2.pivot_time_ms
                ]
                if between:
                    neckline = min(between)
                    avg_top = (h1.price + h2.price) / 2.0
                    height = avg_top - neckline
                    # Ruptura fresca al cierre por debajo de neckline
                    if height >= 1.2 * atr and cur.close < neckline and prev.close >= neckline - 0.15 * atr:
                        self._fired_double_top_pair = pair_key
                        struct_sl = max(h1.price, h2.price) + 0.15 * atr
                        sl, tp = _build_levels(
                            side=Side.SELL,
                            entry=cur.close,
                            atr=atr,
                            structural_sl=struct_sl,
                            sl_atr_mult=self._sl_atr_mult,
                            rr_reward=self._rr_reward,
                        )
                        return ChartistSignal(
                            pattern_id="chartist_double_top_bottom",
                            symbol=cur.symbol.upper(),
                            timeframe=cur.timeframe,
                            market=cur.market,
                            direction=Side.SELL,
                            entry_price=cur.close,
                            stop_loss=sl,
                            take_profit=tp,
                            confidence_raw=0.75,
                            context_tags=tags,
                            atr=atr,
                            regime=regime,
                            mtf_aligned=mtf_aligned,
                            relative_volume=rel_vol,
                            timestamp_ms=cur.close_time_ms,
                            reason=(
                                f"Doble Techo causal ({h1.price:,.4f} / {h2.price:,.4f}): "
                                f"ruptura de cuello {neckline:,.4f} al cierre."
                            ),
                        )

        # Doble Suelo (BUY): 2 Swing Lows confirmados con diferencia <= 0.35× ATR y cresta intermedia (neckline)
        if len(self._confirmed_lows) >= 2:
            l1, l2 = self._confirmed_lows[-2], self._confirmed_lows[-1]
            pair_key = (l1.pivot_time_ms, l2.pivot_time_ms)
            if (
                pair_key != self._fired_double_bot_pair
                and l2.confirmed_at_ms <= cur.close_time_ms
                and abs(l1.price - l2.price) <= 0.35 * atr
            ):
                between = [
                    c.high
                    for c in self._candles
                    if l1.pivot_time_ms < c.open_time_ms < l2.pivot_time_ms
                ]
                if between:
                    neckline = max(between)
                    avg_bot = (l1.price + l2.price) / 2.0
                    height = neckline - avg_bot
                    if height >= 1.2 * atr and cur.close > neckline and prev.close <= neckline + 0.15 * atr:
                        self._fired_double_bot_pair = pair_key
                        struct_sl = min(l1.price, l2.price) - 0.15 * atr
                        sl, tp = _build_levels(
                            side=Side.BUY,
                            entry=cur.close,
                            atr=atr,
                            structural_sl=struct_sl,
                            sl_atr_mult=self._sl_atr_mult,
                            rr_reward=self._rr_reward,
                        )
                        return ChartistSignal(
                            pattern_id="chartist_double_top_bottom",
                            symbol=cur.symbol.upper(),
                            timeframe=cur.timeframe,
                            market=cur.market,
                            direction=Side.BUY,
                            entry_price=cur.close,
                            stop_loss=sl,
                            take_profit=tp,
                            confidence_raw=0.75,
                            context_tags=tags,
                            atr=atr,
                            regime=regime,
                            mtf_aligned=mtf_aligned,
                            relative_volume=rel_vol,
                            timestamp_ms=cur.close_time_ms,
                            reason=(
                                f"Doble Suelo causal ({l1.price:,.4f} / {l2.price:,.4f}): "
                                f"ruptura de cuello {neckline:,.4f} al cierre."
                            ),
                        )

        return None

    # ------------------------------------------------------------------
    # Detector 7: Estrella de la Mañana / Tarde (chartist_morning_evening_star)
    # ------------------------------------------------------------------

    def _detect_morning_evening_star(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        if len(self._candles) < 3:
            return None
        c1, star, c3 = self._candles[-3], self._candles[-2], cur
        b1, b2, b3 = _candle_body(c1), _candle_body(star), _candle_body(c3)
        if b1 < 0.70 * atr or b3 < 0.60 * atr:
            return None
        # La vela intermedia ("estrella") debe ser de indecisión/cuerpo pequeño
        if b2 > 0.35 * b1 or b2 > 0.40 * atr:
            return None

        mid_c1 = (c1.open + c1.close) / 2.0
        # Estrella de la Mañana (alcista): bajista fuerte -> estrella -> alcista cerrando >= mitad de c1
        if _is_bear(c1) and _is_bull(c3) and c3.close >= mid_c1 and star.low <= c1.close + 0.25 * atr:
            struct_sl = min(c1.low, star.low, c3.low) - 0.15 * atr
            sl, tp = _build_levels(
                side=Side.BUY,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            return ChartistSignal(
                pattern_id="chartist_morning_evening_star",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.BUY,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=0.73,
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason="Estrella de la Mañana (reversión alcista en 3 velas con indecisión intermedia).",
            )

        # Estrella de la Tarde (bajista): alcista fuerte -> estrella -> bajista cerrando <= mitad de c1
        if _is_bull(c1) and _is_bear(c3) and c3.close <= mid_c1 and star.high >= c1.close - 0.25 * atr:
            struct_sl = max(c1.high, star.high, c3.high) + 0.15 * atr
            sl, tp = _build_levels(
                side=Side.SELL,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            return ChartistSignal(
                pattern_id="chartist_morning_evening_star",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.SELL,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=0.73,
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason="Estrella de la Tarde (reversión bajista en 3 velas con indecisión intermedia).",
            )
        return None

    # ------------------------------------------------------------------
    # Detector 8: Doji / Indecisión con Confirmación (chartist_doji_reversal)
    # ------------------------------------------------------------------

    def _detect_doji_reversal(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        if len(self._candles) < 3:
            return None
        doji = self._candles[-2]
        d_rng = _candle_range(doji)
        d_body = _candle_body(doji)
        c_body = _candle_body(cur)
        # Doji real: rango visible (>= 0.45× ATR) y cuerpo muy estrecho (<= 15% del rango)
        if d_rng < 0.45 * atr or d_rng <= 1e-12 or (d_body / d_rng) > 0.15:
            return None
        if c_body < 0.50 * atr:
            return None

        # Confirmación alcista rompiendo el máximo del Doji al cierre
        if _is_bull(cur) and cur.close > doji.high:
            struct_sl = min(doji.low, cur.low) - 0.15 * atr
            sl, tp = _build_levels(
                side=Side.BUY,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            return ChartistSignal(
                pattern_id="chartist_doji_reversal",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.BUY,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=0.66,
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason="Doji de indecisión resuelto al alza con cierre por encima del máximo previo.",
            )

        # Confirmación bajista rompiendo el mínimo del Doji al cierre
        if _is_bear(cur) and cur.close < doji.low:
            struct_sl = max(doji.high, cur.high) + 0.15 * atr
            sl, tp = _build_levels(
                side=Side.SELL,
                entry=cur.close,
                atr=atr,
                structural_sl=struct_sl,
                sl_atr_mult=self._sl_atr_mult,
                rr_reward=self._rr_reward,
            )
            return ChartistSignal(
                pattern_id="chartist_doji_reversal",
                symbol=cur.symbol.upper(),
                timeframe=cur.timeframe,
                market=cur.market,
                direction=Side.SELL,
                entry_price=cur.close,
                stop_loss=sl,
                take_profit=tp,
                confidence_raw=0.66,
                context_tags=tags,
                atr=atr,
                regime=regime,
                mtf_aligned=mtf_aligned,
                relative_volume=rel_vol,
                timestamp_ms=cur.close_time_ms,
                reason="Doji de indecisión resuelto a la baja con cierre por debajo del mínimo previo.",
            )
        return None

    # ------------------------------------------------------------------
    # Detector 9: Ruptura de Triángulo causal (chartist_triangle_breakout)
    # ------------------------------------------------------------------

    def _detect_triangle_breakout(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        buf = list(self._candles)
        n = len(buf)
        if n < 14:
            return None
        bar_ms = max(1, cur.close_time_ms - cur.open_time_ms)
        if self._last_triangle_ms > 0 and (cur.close_time_ms - self._last_triangle_ms) < 6 * bar_ms:
            return None

        # Evaluar compresión triangular en ventanas típicas (12, 16 o 20 velas previas)
        for win_len in (12, 16, 20):
            if n - 1 < win_len:
                continue
            window = buf[n - 1 - win_len : n - 1]
            half = win_len // 2
            first_half = window[:half]
            second_half = window[half:]

            hi1 = max(c.high for c in first_half)
            lo1 = min(c.low for c in first_half)
            hi2 = max(c.high for c in second_half)
            lo2 = min(c.low for c in second_half)

            span1 = hi1 - lo1
            span2 = hi2 - lo2
            if span1 < 1.6 * atr or span2 <= 1e-12:
                continue
            converges = (span2 <= 0.65 * span1) and (hi2 <= hi1 + 0.15 * atr) and (lo2 >= lo1 - 0.15 * atr)
            if not converges:
                continue

            # Ruptura confirmada al cierre fuera de la zona comprimida
            if _is_bull(cur) and cur.close > hi2 + 0.10 * atr and _candle_body(cur) >= 0.45 * atr:
                self._last_triangle_ms = cur.close_time_ms
                struct_sl = lo2 - 0.15 * atr
                sl, tp = _build_levels(
                    side=Side.BUY,
                    entry=cur.close,
                    atr=atr,
                    structural_sl=struct_sl,
                    sl_atr_mult=self._sl_atr_mult,
                    rr_reward=self._rr_reward,
                )
                return ChartistSignal(
                    pattern_id="chartist_triangle_breakout",
                    symbol=cur.symbol.upper(),
                    timeframe=cur.timeframe,
                    market=cur.market,
                    direction=Side.BUY,
                    entry_price=cur.close,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence_raw=0.74,
                    context_tags=tags,
                    atr=atr,
                    regime=regime,
                    mtf_aligned=mtf_aligned,
                    relative_volume=rel_vol,
                    timestamp_ms=cur.close_time_ms,
                    reason=f"Ruptura alcista de Triángulo (compresión {span2 / span1 * 100:.0f}% en {win_len}v).",
                )

            if _is_bear(cur) and cur.close < lo2 - 0.10 * atr and _candle_body(cur) >= 0.45 * atr:
                self._last_triangle_ms = cur.close_time_ms
                struct_sl = hi2 + 0.15 * atr
                sl, tp = _build_levels(
                    side=Side.SELL,
                    entry=cur.close,
                    atr=atr,
                    structural_sl=struct_sl,
                    sl_atr_mult=self._sl_atr_mult,
                    rr_reward=self._rr_reward,
                )
                return ChartistSignal(
                    pattern_id="chartist_triangle_breakout",
                    symbol=cur.symbol.upper(),
                    timeframe=cur.timeframe,
                    market=cur.market,
                    direction=Side.SELL,
                    entry_price=cur.close,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence_raw=0.74,
                    context_tags=tags,
                    atr=atr,
                    regime=regime,
                    mtf_aligned=mtf_aligned,
                    relative_volume=rel_vol,
                    timestamp_ms=cur.close_time_ms,
                    reason=f"Ruptura bajista de Triángulo (compresión {span2 / span1 * 100:.0f}% en {win_len}v).",
                )
        return None

    # ------------------------------------------------------------------
    # Detector 10: Hombro-Cabeza-Hombro causal (chartist_head_shoulders)
    # ------------------------------------------------------------------

    def _detect_head_shoulders(
        self,
        cur: Candle,
        atr: float,
        tags: tuple[str, ...],
        regime: str,
        mtf_aligned: bool | None,
        rel_vol: float,
    ) -> ChartistSignal | None:
        prev = self._candles[-2]

        # HCH bajista: 3 Swing Highs confirmados donde el central (cabeza) es más alto que ambos hombros
        if len(self._confirmed_highs) >= 3:
            ls, head, rs = self._confirmed_highs[-3], self._confirmed_highs[-2], self._confirmed_highs[-1]
            key = (ls.pivot_time_ms, head.pivot_time_ms, rs.pivot_time_ms)
            if (
                key != self._fired_hch_top_key
                and rs.confirmed_at_ms <= cur.close_time_ms
                and head.price > ls.price + 0.35 * atr
                and head.price > rs.price + 0.35 * atr
                and abs(ls.price - rs.price) <= 0.65 * atr
            ):
                v1 = [c.low for c in self._candles if ls.pivot_time_ms < c.open_time_ms < head.pivot_time_ms]
                v2 = [c.low for c in self._candles if head.pivot_time_ms < c.open_time_ms < rs.pivot_time_ms]
                if v1 and v2:
                    neckline = (min(v1) + min(v2)) / 2.0
                    height = head.price - neckline
                    if height >= 1.4 * atr and cur.close < neckline and prev.close >= neckline - 0.15 * atr:
                        self._fired_hch_top_key = key
                        struct_sl = rs.price + 0.15 * atr
                        sl, tp = _build_levels(
                            side=Side.SELL,
                            entry=cur.close,
                            atr=atr,
                            structural_sl=struct_sl,
                            sl_atr_mult=self._sl_atr_mult,
                            rr_reward=self._rr_reward,
                        )
                        return ChartistSignal(
                            pattern_id="chartist_head_shoulders",
                            symbol=cur.symbol.upper(),
                            timeframe=cur.timeframe,
                            market=cur.market,
                            direction=Side.SELL,
                            entry_price=cur.close,
                            stop_loss=sl,
                            take_profit=tp,
                            confidence_raw=0.77,
                            context_tags=tags,
                            atr=atr,
                            regime=regime,
                            mtf_aligned=mtf_aligned,
                            relative_volume=rel_vol,
                            timestamp_ms=cur.close_time_ms,
                            reason=f"Hombro-Cabeza-Hombro causal: ruptura bajista de cuello {neckline:,.4f}.",
                        )

        # HCH Invertido alcista: 3 Swing Lows confirmados donde la cabeza es el mínimo más profundo
        if len(self._confirmed_lows) >= 3:
            ls, head, rs = self._confirmed_lows[-3], self._confirmed_lows[-2], self._confirmed_lows[-1]
            key = (ls.pivot_time_ms, head.pivot_time_ms, rs.pivot_time_ms)
            if (
                key != self._fired_hch_bot_key
                and rs.confirmed_at_ms <= cur.close_time_ms
                and head.price < ls.price - 0.35 * atr
                and head.price < rs.price - 0.35 * atr
                and abs(ls.price - rs.price) <= 0.65 * atr
            ):
                p1 = [c.high for c in self._candles if ls.pivot_time_ms < c.open_time_ms < head.pivot_time_ms]
                p2 = [c.high for c in self._candles if head.pivot_time_ms < c.open_time_ms < rs.pivot_time_ms]
                if p1 and p2:
                    neckline = (max(p1) + max(p2)) / 2.0
                    height = neckline - head.price
                    if height >= 1.4 * atr and cur.close > neckline and prev.close <= neckline + 0.15 * atr:
                        self._fired_hch_bot_key = key
                        struct_sl = rs.price - 0.15 * atr
                        sl, tp = _build_levels(
                            side=Side.BUY,
                            entry=cur.close,
                            atr=atr,
                            structural_sl=struct_sl,
                            sl_atr_mult=self._sl_atr_mult,
                            rr_reward=self._rr_reward,
                        )
                        return ChartistSignal(
                            pattern_id="chartist_head_shoulders",
                            symbol=cur.symbol.upper(),
                            timeframe=cur.timeframe,
                            market=cur.market,
                            direction=Side.BUY,
                            entry_price=cur.close,
                            stop_loss=sl,
                            take_profit=tp,
                            confidence_raw=0.77,
                            context_tags=tags,
                            atr=atr,
                            regime=regime,
                            mtf_aligned=mtf_aligned,
                            relative_volume=rel_vol,
                            timestamp_ms=cur.close_time_ms,
                            reason=f"Hombro-Cabeza-Hombro Invertido causal: ruptura alcista de cuello {neckline:,.4f}.",
                        )

        return None
