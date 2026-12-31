"""Banco compartido de indicadores O(1) con evaluación perezosa (lazy) y MarketSnapshot."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import time

from trader.domain.engine.indicators import (
    IncrementalADX,
    IncrementalATR,
    IncrementalBollinger,
    IncrementalEMA,
    IncrementalKeltner,
    IncrementalRSI,
    IncrementalVWAP,
    RollingMean,
    RollingMedian,
    project_intrabar_volume,
)
from trader.domain.engine.ring_buffer import CandleSeries, UpdateKind
from trader.domain.engine.swing_detector import FibLevels, SwingDetector
from trader.domain.models import Candle, MarketType, Side

ALL_INDICATOR_KEYS: frozenset[str] = frozenset(
    {
        "ema_20",
        "ema_50",
        "sma_50",
        "sma_200",
        "rsi_14",
        "atr_14",
        "volume_20",
        "adx_14",
        "bollinger",
        "keltner",
        "vwap",
        "swing_fib",
    }
)


@dataclass(frozen=True, slots=True)
class MtfContext:
    """Estado causal de la temporalidad superior (sin look-ahead)."""

    timeframe: str
    direction: Side | None
    ema_fast: float | None = None
    ema_slow: float | None = None
    sma_200: float | None = None
    ready: bool = False


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Instantánea inmutable de mercado e indicadores compartida por todas las estrategias."""

    candle: Candle
    is_closed: bool
    has_real_volume: bool
    ema_fast: float | None = None
    ema_slow: float | None = None
    sma_50: float | None = None
    sma_200: float | None = None
    rsi: float | None = None
    prev_rsi: float | None = None
    atr: float | None = None
    atr_pct: float | None = None
    volume_avg: float | None = None
    volume_median: float | None = None
    volume_ratio: float | None = None
    projected_volume_ratio: float | None = None
    body_atr_ratio: float | None = None
    range_atr_ratio: float | None = None
    adx: float | None = None
    plus_di: float | None = None
    minus_di: float | None = None
    bb_mid: float | None = None
    bb_upper: float | None = None
    bb_lower: float | None = None
    kc_mid: float | None = None
    kc_upper: float | None = None
    kc_lower: float | None = None
    vwap: float | None = None
    fib: FibLevels | None = None
    last_pivot_high: float | None = None
    last_pivot_low: float | None = None
    mtf: MtfContext | None = None
    active_indicators: frozenset[str] = frozenset()


class IndicatorHub:
    """Calcula cada indicador O(1) una sola vez por tick y solo si está habilitado."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        *,
        required_indicators: Iterable[str] | None = None,
        history_capacity: int = 500,
        ema_fast_period: int = 20,
        ema_slow_period: int = 50,
        rsi_period: int = 14,
        atr_period: int = 14,
        volume_period: int = 20,
        swing_k: int = 3,
        swing_min_atr: float = 2.5,
    ) -> None:
        self.symbol = symbol.upper()
        self.timeframe = timeframe
        self._series = CandleSeries(self.symbol, self.timeframe, capacity=history_capacity)

        self._ema_fast_period = ema_fast_period
        self._ema_slow_period = ema_slow_period
        self._rsi_period = rsi_period
        self._atr_period = atr_period
        self._volume_period = volume_period
        self._swing_k = swing_k
        self._swing_min_atr = swing_min_atr

        self._active: set[str] = set()
        self._initialized: set[str] = set()
        self.update_counts: dict[str, int] = {k: 0 for k in ALL_INDICATOR_KEYS}

        # Instancias perezosas (creadas solo cuando se activan)
        self._ema_20: IncrementalEMA | None = None
        self._ema_50: IncrementalEMA | None = None
        self._sma_50: RollingMean | None = None
        self._sma_200: RollingMean | None = None
        self._rsi_14: IncrementalRSI | None = None
        self._prev_rsi: float | None = None
        self._atr_14: IncrementalATR | None = None
        self._volume_20: RollingMean | None = None
        self._volume_median_20: RollingMedian | None = None
        self._adx_14: IncrementalADX | None = None
        self._bollinger: IncrementalBollinger | None = None
        self._keltner: IncrementalKeltner | None = None
        self._vwap: IncrementalVWAP | None = None
        self._swing: SwingDetector | None = None

        self.last_snapshot: MarketSnapshot | None = None
        self.set_required_indicators(
            required_indicators
            if required_indicators is not None
            else ("ema_20", "ema_50", "rsi_14", "atr_14", "volume_20", "adx_14")
        )

    @property
    def active_indicators(self) -> frozenset[str]:
        return frozenset(self._active)

    def closed_candles(self) -> list[Candle]:
        return list(self._series.closed)

    def _ensure_instance(self, key: str) -> None:
        if key == "ema_20" and self._ema_20 is None:
            self._ema_20 = IncrementalEMA(self._ema_fast_period)
        elif key == "ema_50" and self._ema_50 is None:
            self._ema_50 = IncrementalEMA(self._ema_slow_period)
        elif key == "sma_50" and self._sma_50 is None:
            self._sma_50 = RollingMean(50)
        elif key == "sma_200" and self._sma_200 is None:
            self._sma_200 = RollingMean(200)
        elif key == "rsi_14" and self._rsi_14 is None:
            self._rsi_14 = IncrementalRSI(self._rsi_period)
        elif key == "atr_14" and self._atr_14 is None:
            self._atr_14 = IncrementalATR(self._atr_period)
        elif key == "volume_20":
            if self._volume_20 is None:
                self._volume_20 = RollingMean(self._volume_period)
            if self._volume_median_20 is None:
                self._volume_median_20 = RollingMedian(self._volume_period)
        elif key == "adx_14" and self._adx_14 is None:
            self._adx_14 = IncrementalADX(14)
        elif key == "bollinger" and self._bollinger is None:
            self._bollinger = IncrementalBollinger(20, 2.0)
        elif key == "keltner" and self._keltner is None:
            self._keltner = IncrementalKeltner(20, 14, 1.5)
        elif key == "vwap" and self._vwap is None:
            self._vwap = IncrementalVWAP()
        elif key == "swing_fib" and self._swing is None:
            self._swing = SwingDetector(self._swing_k, self._swing_min_atr)

    def _backfill_key(self, key: str, closed: Sequence[Candle]) -> None:
        self._ensure_instance(key)
        if not closed:
            return
        if key == "ema_20" and self._ema_20 is not None:
            for c in closed:
                self._ema_20.update(c.close)
        elif key == "ema_50" and self._ema_50 is not None:
            for c in closed:
                self._ema_50.update(c.close)
        elif key == "sma_50" and self._sma_50 is not None:
            for c in closed:
                self._sma_50.update(c.close)
        elif key == "sma_200" and self._sma_200 is not None:
            for c in closed:
                self._sma_200.update(c.close)
        elif key == "rsi_14" and self._rsi_14 is not None:
            for c in closed:
                self._prev_rsi = self._rsi_14.value
                self._rsi_14.update(c.close)
        elif key == "atr_14" and self._atr_14 is not None:
            for c in closed:
                self._atr_14.update(c.high, c.low, c.close)
        elif key == "volume_20" and self._volume_20 is not None:
            for c in closed:
                self._volume_20.update(c.volume)
                if self._volume_median_20 is not None:
                    self._volume_median_20.update(c.volume)
        elif key == "adx_14" and self._adx_14 is not None:
            for c in closed:
                self._adx_14.update(c.high, c.low, c.close)
        elif key == "bollinger" and self._bollinger is not None:
            for c in closed:
                self._bollinger.update(c.close)
        elif key == "keltner" and self._keltner is not None:
            for c in closed:
                self._keltner.update(c.high, c.low, c.close)
        elif key == "vwap" and self._vwap is not None:
            for c in closed:
                self._vwap.update(c.open_time_ms, c.high, c.low, c.close, c.volume)
        elif key == "swing_fib" and self._swing is not None:
            tmp_atr = IncrementalATR(self._atr_period)
            for c in closed:
                a = tmp_atr.update(c.high, c.low, c.close)
                self._swing.update(c, a)
        self.update_counts[key] += len(closed)

    def set_required_indicators(self, required: Iterable[str]) -> None:
        """Activa únicamente los indicadores necesarios; los inactivos consumen 0 CPU."""
        target = {k for k in required if k in ALL_INDICATOR_KEYS}
        if "swing_fib" in target:
            target.add("atr_14")
        newly_added = target - self._initialized
        self._active = target
        if newly_added:
            closed = list(self._series.closed)
            for key in newly_added:
                self._backfill_key(key, closed)
                self._initialized.add(key)

    def _update_closed_active(self, candle: Candle) -> None:
        active = self._active
        if "ema_20" in active and self._ema_20 is not None:
            self._ema_20.update(candle.close)
            self.update_counts["ema_20"] += 1
        if "ema_50" in active and self._ema_50 is not None:
            self._ema_50.update(candle.close)
            self.update_counts["ema_50"] += 1
        if "sma_50" in active and self._sma_50 is not None:
            self._sma_50.update(candle.close)
            self.update_counts["sma_50"] += 1
        if "sma_200" in active and self._sma_200 is not None:
            self._sma_200.update(candle.close)
            self.update_counts["sma_200"] += 1
        if "rsi_14" in active and self._rsi_14 is not None:
            self._prev_rsi = self._rsi_14.value
            self._rsi_14.update(candle.close)
            self.update_counts["rsi_14"] += 1
        if "atr_14" in active and self._atr_14 is not None:
            self._atr_14.update(candle.high, candle.low, candle.close)
            self.update_counts["atr_14"] += 1
        if "volume_20" in active and self._volume_20 is not None:
            self._volume_20.update(candle.volume)
            if self._volume_median_20 is not None:
                self._volume_median_20.update(candle.volume)
            self.update_counts["volume_20"] += 1
        if "adx_14" in active and self._adx_14 is not None:
            self._adx_14.update(candle.high, candle.low, candle.close)
            self.update_counts["adx_14"] += 1
        if "bollinger" in active and self._bollinger is not None:
            self._bollinger.update(candle.close)
            self.update_counts["bollinger"] += 1
        if "keltner" in active and self._keltner is not None:
            self._keltner.update(candle.high, candle.low, candle.close)
            self.update_counts["keltner"] += 1
        if "vwap" in active and self._vwap is not None:
            self._vwap.update(
                candle.open_time_ms, candle.high, candle.low, candle.close, candle.volume
            )
            self.update_counts["vwap"] += 1
        if "swing_fib" in active and self._swing is not None:
            atr_val = self._atr_14.value if self._atr_14 is not None else None
            self._swing.update(candle, atr_val)
            self.update_counts["swing_fib"] += 1

    def warmup(self, candles: Sequence[Candle]) -> int:
        used = 0
        for c in candles:
            kind = self._series.update(c)
            if kind is UpdateKind.CLOSED:
                self._update_closed_active(c)
                used += 1
        return used

    def on_candle(
        self,
        candle: Candle,
        *,
        mtf: MtfContext | None = None,
        now_ms: int | None = None,
    ) -> MarketSnapshot | None:
        """Actualiza O(1) en cierre real o calcula preview() intravela sin mutar estado."""
        kind = self._series.update(candle)
        if kind is UpdateKind.IGNORED:
            return None

        is_closed = kind is UpdateKind.CLOSED
        active = self._active

        if is_closed:
            self._update_closed_active(candle)
            ema_f = self._ema_20.value if ("ema_20" in active and self._ema_20) else None
            ema_s = self._ema_50.value if ("ema_50" in active and self._ema_50) else None
            sma_50 = self._sma_50.value if ("sma_50" in active and self._sma_50) else None
            sma_200 = self._sma_200.value if ("sma_200" in active and self._sma_200) else None
            rsi = self._rsi_14.value if ("rsi_14" in active and self._rsi_14) else None
            prev_rsi = self._prev_rsi if "rsi_14" in active else None
            atr = self._atr_14.value if ("atr_14" in active and self._atr_14) else None
            vol_avg = self._volume_20.value if ("volume_20" in active and self._volume_20) else None
            vol_med = self._volume_median_20.value if ("volume_20" in active and self._volume_median_20) else None
            adx = self._adx_14.value if ("adx_14" in active and self._adx_14) else None
            pdi = self._adx_14.plus_di if ("adx_14" in active and self._adx_14) else None
            mdi = self._adx_14.minus_di if ("adx_14" in active and self._adx_14) else None
            bb = self._bollinger.value if ("bollinger" in active and self._bollinger) else None
            kc = self._keltner.value if ("keltner" in active and self._keltner) else None
            vwap = self._vwap.value if ("vwap" in active and self._vwap) else None
        else:
            ema_f = self._ema_20.preview(candle.close) if ("ema_20" in active and self._ema_20) else None
            ema_s = self._ema_50.preview(candle.close) if ("ema_50" in active and self._ema_50) else None
            sma_50 = self._sma_50.preview(candle.close) if ("sma_50" in active and self._sma_50) else None
            sma_200 = self._sma_200.preview(candle.close) if ("sma_200" in active and self._sma_200) else None
            rsi = self._rsi_14.preview(candle.close) if ("rsi_14" in active and self._rsi_14) else None
            prev_rsi = self._rsi_14.value if ("rsi_14" in active and self._rsi_14) else None
            atr = (
                self._atr_14.preview(candle.high, candle.low, candle.close)
                if ("atr_14" in active and self._atr_14)
                else None
            )
            vol_avg = self._volume_20.value if ("volume_20" in active and self._volume_20) else None
            vol_med = self._volume_median_20.value if ("volume_20" in active and self._volume_median_20) else None
            if "adx_14" in active and self._adx_14 is not None:
                adx, pdi, mdi = self._adx_14.preview(candle.high, candle.low, candle.close)
            else:
                adx, pdi, mdi = None, None, None
            bb = self._bollinger.preview(candle.close) if ("bollinger" in active and self._bollinger) else None
            kc = (
                self._keltner.preview(candle.high, candle.low, candle.close)
                if ("keltner" in active and self._keltner)
                else None
            )
            vwap = (
                self._vwap.preview(
                    candle.open_time_ms, candle.high, candle.low, candle.close, candle.volume
                )
                if ("vwap" in active and self._vwap)
                else None
            )

        fib = self._swing.fib if ("swing_fib" in active and self._swing) else None
        piv_hi = (
            self._swing.last_high.price
            if ("swing_fib" in active and self._swing and self._swing.last_high)
            else None
        )
        piv_lo = (
            self._swing.last_low.price
            if ("swing_fib" in active and self._swing and self._swing.last_low)
            else None
        )

        atr_pct = (atr / candle.close) * 100.0 if (atr is not None and candle.close > 0.0) else None
        # Mediana rodante de 20 velas cerradas como divisor oficial (inmune a picos de 1 sola vela)
        vol_base = vol_med if (vol_med is not None and vol_med > 0.0) else vol_avg
        vol_ratio = (candle.volume / vol_base) if (vol_base is not None and vol_base > 0.0) else None
        if is_closed or vol_base is None or vol_base <= 0.0:
            proj_vol_ratio = vol_ratio
        else:
            ref_now = int(now_ms) if now_ms is not None else int(time.time() * 1000.0)
            proj_vol = project_intrabar_volume(
                candle.volume,
                candle.open_time_ms,
                candle.close_time_ms,
                ref_now,
            )
            proj_vol_ratio = proj_vol / vol_base
        body_atr = abs(candle.close - candle.open) / atr if (atr is not None and atr > 0.0) else None
        range_atr = (candle.high - candle.low) / atr if (atr is not None and atr > 0.0) else None
        has_real_volume = candle.market is MarketType.CRYPTO

        snap = MarketSnapshot(
            candle=candle,
            is_closed=is_closed,
            has_real_volume=has_real_volume,
            ema_fast=ema_f,
            ema_slow=ema_s,
            sma_50=sma_50,
            sma_200=sma_200,
            rsi=rsi,
            prev_rsi=prev_rsi,
            atr=atr,
            atr_pct=atr_pct,
            volume_avg=vol_avg,
            volume_median=vol_med,
            volume_ratio=vol_ratio,
            projected_volume_ratio=proj_vol_ratio,
            body_atr_ratio=body_atr,
            range_atr_ratio=range_atr,
            adx=adx,
            plus_di=pdi,
            minus_di=mdi,
            bb_mid=bb[0] if bb is not None else None,
            bb_upper=bb[1] if bb is not None else None,
            bb_lower=bb[2] if bb is not None else None,
            kc_mid=kc[0] if kc is not None else None,
            kc_upper=kc[1] if kc is not None else None,
            kc_lower=kc[2] if kc is not None else None,
            vwap=vwap,
            fib=fib,
            last_pivot_high=piv_hi,
            last_pivot_low=piv_lo,
            mtf=mtf,
            active_indicators=frozenset(active),
        )
        self.last_snapshot = snap
        return snap
