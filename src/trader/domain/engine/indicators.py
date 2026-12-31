"""Indicadores técnicos incrementales O(1) en Python escalar (sin mutar en preview)."""

from __future__ import annotations

from collections import deque
import math


class RollingMean:
    """Media móvil simple O(1) usando deque y suma acumulada."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period debe ser >= 1.")
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._sum = 0.0

    @property
    def ready(self) -> bool:
        return len(self._values) == self.period

    @property
    def value(self) -> float | None:
        if not self.ready:
            return None
        return self._sum / self.period

    def preview(self, x: float) -> float | None:
        if len(self._values) < self.period - 1:
            return None
        if len(self._values) == self.period:
            return (self._sum - self._values[0] + x) / self.period
        return (self._sum + x) / self.period

    def update(self, x: float) -> float | None:
        if len(self._values) == self.period:
            self._sum -= self._values[0]
        self._values.append(x)
        self._sum += x
        return self.value


class RollingMedian:
    """Mediana rodante en Python puro (ventana corta ej. 20 velas, < 2 µs al cierre, O(1) en lectura)."""

    def __init__(self, period: int = 20) -> None:
        if period < 1:
            raise ValueError("period debe ser >= 1.")
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._median: float | None = None

    @property
    def ready(self) -> bool:
        return len(self._values) == self.period

    @property
    def value(self) -> float | None:
        return self._median if self.ready else None

    @staticmethod
    def _median_of(vals: list[float]) -> float:
        s = sorted(vals)
        n = len(s)
        mid = n // 2
        if n % 2 == 1:
            return s[mid]
        return 0.5 * (s[mid - 1] + s[mid])

    def preview(self, x: float) -> float | None:
        n = len(self._values)
        if n < self.period - 1:
            return None
        if n == self.period:
            buf = list(self._values)[1:]
            buf.append(x)
        else:
            buf = list(self._values)
            buf.append(x)
        return self._median_of(buf)

    def update(self, x: float) -> float | None:
        self._values.append(x)
        if len(self._values) == self.period:
            self._median = self._median_of(list(self._values))
            return self._median
        return None


def project_intrabar_volume(
    current_volume: float,
    open_time_ms: int,
    close_time_ms: int,
    now_ms: int,
    *,
    min_elapsed_fraction: float = 0.15,
) -> float:
    """Proyección visual de ritmo de volumen SOLO para vela abierta (jamás usada al cierre oficial)."""
    vol = max(0.0, float(current_volume))
    span = close_time_ms - open_time_ms
    if span <= 0 or vol <= 0.0:
        return vol
    elapsed = max(0.0, min(float(span), float(now_ms - open_time_ms)))
    frac = max(float(min_elapsed_fraction), min(1.0, elapsed / float(span)))
    return vol / frac


def compute_price_action_features(
    *,
    is_buy: bool,
    open_price: float,
    high: float,
    low: float,
    close: float,
    atr: float,
    ref_ema: float | None = None,
    obstacle_price: float | None = None,
    max_clearance_atr: float = 5.0,
) -> tuple[float, float, float]:
    """Calcula 3 features causales de acción del precio en O(1) (< 1 µs):

    Returns:
        `(ema_extension_atr, wick_rejection_ratio, sr_clearance_atr)`
        - `ema_extension_atr`: distancia con signo a EMA/VWAP en ATR orientada al lado del trade
          (positivo alto => entrar persiguiendo tarde una vela ya estirada).
        - `wick_rejection_ratio`: mecha en contra de la señal / rango total en [0.0, 1.0].
        - `sr_clearance_atr`: distancia libre en ATR hasta el próximo muro causal (tope `max_clearance_atr`).
    """
    safe_atr = max(0.0, float(atr))
    # 1) Extensión respecto a EMA 20 / VWAP en múltiplos de ATR (orientada al lado del trade)
    if ref_ema is not None and ref_ema > 0.0 and safe_atr > 1e-12:
        raw_ext = (float(close) - float(ref_ema)) / safe_atr
        ema_ext = raw_ext if is_buy else -raw_ext
        ema_ext = max(-8.0, min(8.0, ema_ext))
    else:
        ema_ext = 0.0

    # 2) Proporción de mecha de rechazo en contra de la dirección de la señal en [0.0, 1.0]
    rng = max(0.0, float(high) - float(low))
    if rng > 1e-12:
        if is_buy:
            contra_wick = max(0.0, float(high) - max(float(open_price), float(close)))
        else:
            contra_wick = max(0.0, min(float(open_price), float(close)) - float(low))
        wick_ratio = max(0.0, min(1.0, contra_wick / rng))
    else:
        wick_ratio = 0.0

    # 3) Distancia libre hasta el próximo obstáculo estructural causal (resistencia BUY / soporte SELL)
    cap = max(1.0, float(max_clearance_atr))
    if obstacle_price is not None and obstacle_price > 0.0 and safe_atr > 1e-12:
        obs = float(obstacle_price)
        if is_buy and obs > close:
            clearance = min(cap, (obs - close) / safe_atr)
        elif (not is_buy) and obs < close:
            clearance = min(cap, (close - obs) / safe_atr)
        else:
            clearance = cap
    else:
        clearance = cap

    return round(ema_ext, 4), round(wick_ratio, 4), round(clearance, 4)


class IncrementalEMA:
    """Media móvil exponencial O(1) con semilla SMA de los primeros N valores."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period debe ser >= 1.")
        self.period = period
        self._alpha = 2.0 / (period + 1.0)
        self._count = 0
        self._seed_sum = 0.0
        self._value: float | None = None

    @property
    def ready(self) -> bool:
        return self._value is not None

    @property
    def value(self) -> float | None:
        return self._value

    def preview(self, x: float) -> float | None:
        if self._value is not None:
            return x * self._alpha + self._value * (1.0 - self._alpha)
        if self._count + 1 == self.period:
            return (self._seed_sum + x) / self.period
        return None

    def update(self, x: float) -> float | None:
        if self._value is not None:
            self._value = x * self._alpha + self._value * (1.0 - self._alpha)
            return self._value
        self._seed_sum += x
        self._count += 1
        if self._count == self.period:
            self._value = self._seed_sum / self.period
        return self._value


def _rsi_from_averages(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0:
        return 50.0 if avg_gain == 0.0 else 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


class IncrementalRSI:
    """RSI de Wilder O(1) con semilla de promedio simple de N cambios."""

    def __init__(self, period: int = 14) -> None:
        if period < 1:
            raise ValueError("period debe ser >= 1.")
        self.period = period
        self._prev_close: float | None = None
        self._seed_count = 0
        self._gain_sum = 0.0
        self._loss_sum = 0.0
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._value: float | None = None

    @property
    def ready(self) -> bool:
        return self._value is not None

    @property
    def value(self) -> float | None:
        return self._value

    def preview(self, close: float) -> float | None:
        if self._prev_close is None:
            return None
        delta = close - self._prev_close
        gain = delta if delta > 0.0 else 0.0
        loss = -delta if delta < 0.0 else 0.0
        if self._avg_gain is not None and self._avg_loss is not None:
            n = self.period
            avg_gain = (self._avg_gain * (n - 1) + gain) / n
            avg_loss = (self._avg_loss * (n - 1) + loss) / n
            return _rsi_from_averages(avg_gain, avg_loss)
        if self._seed_count + 1 == self.period:
            avg_gain = (self._gain_sum + gain) / self.period
            avg_loss = (self._loss_sum + loss) / self.period
            return _rsi_from_averages(avg_gain, avg_loss)
        return None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        delta = close - self._prev_close
        self._prev_close = close
        gain = delta if delta > 0.0 else 0.0
        loss = -delta if delta < 0.0 else 0.0

        if self._avg_gain is not None and self._avg_loss is not None:
            n = self.period
            self._avg_gain = (self._avg_gain * (n - 1) + gain) / n
            self._avg_loss = (self._avg_loss * (n - 1) + loss) / n
            self._value = _rsi_from_averages(self._avg_gain, self._avg_loss)
            return self._value

        self._gain_sum += gain
        self._loss_sum += loss
        self._seed_count += 1
        if self._seed_count == self.period:
            self._avg_gain = self._gain_sum / self.period
            self._avg_loss = self._loss_sum / self.period
            self._value = _rsi_from_averages(self._avg_gain, self._avg_loss)
        return self._value


def _true_range(high: float, low: float, prev_close: float | None) -> float:
    hl = high - low
    if prev_close is None:
        return hl
    hc = abs(high - prev_close)
    lc = abs(low - prev_close)
    return max(hl, hc, lc)


class IncrementalATR:
    """ATR de Wilder O(1) con semilla SMA de los primeros N True Ranges."""

    def __init__(self, period: int = 14) -> None:
        if period < 1:
            raise ValueError("period debe ser >= 1.")
        self.period = period
        self._prev_close: float | None = None
        self._seed_count = 0
        self._tr_sum = 0.0
        self._value: float | None = None

    @property
    def ready(self) -> bool:
        return self._value is not None

    @property
    def value(self) -> float | None:
        return self._value

    def preview(self, high: float, low: float, close: float) -> float | None:
        _ = close
        tr = _true_range(high, low, self._prev_close)
        if self._value is not None:
            n = self.period
            return (self._value * (n - 1) + tr) / n
        if self._seed_count + 1 == self.period:
            return (self._tr_sum + tr) / self.period
        return None

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = _true_range(high, low, self._prev_close)
        self._prev_close = close
        if self._value is not None:
            n = self.period
            self._value = (self._value * (n - 1) + tr) / n
            return self._value
        self._tr_sum += tr
        self._seed_count += 1
        if self._seed_count == self.period:
            self._value = self._tr_sum / self.period
        return self._value


class IncrementalADX:
    """ADX de Wilder O(1) con +DI y -DI, sin mutar estado en preview()."""

    def __init__(self, period: int = 14) -> None:
        if period < 2:
            raise ValueError("period debe ser >= 2.")
        self.period = period
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

        self._dm_count = 0
        self._tr_sum = 0.0
        self._pdm_sum = 0.0
        self._mdm_sum = 0.0

        self._smooth_tr: float | None = None
        self._smooth_pdm: float | None = None
        self._smooth_mdm: float | None = None

        self._dx_count = 0
        self._dx_sum = 0.0
        self._adx: float | None = None
        self._plus_di: float | None = None
        self._minus_di: float | None = None

    @property
    def ready(self) -> bool:
        return self._adx is not None

    @property
    def value(self) -> float | None:
        return self._adx

    @property
    def plus_di(self) -> float | None:
        return self._plus_di

    @property
    def minus_di(self) -> float | None:
        return self._minus_di

    @staticmethod
    def _dm_components(
        high: float,
        low: float,
        prev_high: float,
        prev_low: float,
        prev_close: float,
    ) -> tuple[float, float, float]:
        up_move = high - prev_high
        down_move = prev_low - low
        pdm = up_move if (up_move > down_move and up_move > 0.0) else 0.0
        mdm = down_move if (down_move > up_move and down_move > 0.0) else 0.0
        tr = _true_range(high, low, prev_close)
        return tr, pdm, mdm

    @staticmethod
    def _di_and_dx(smooth_tr: float, smooth_pdm: float, smooth_mdm: float) -> tuple[float, float, float]:
        if smooth_tr <= 0.0:
            return 0.0, 0.0, 0.0
        pdi = 100.0 * (smooth_pdm / smooth_tr)
        mdi = 100.0 * (smooth_mdm / smooth_tr)
        denom = pdi + mdi
        dx = 100.0 * abs(pdi - mdi) / denom if denom > 0.0 else 0.0
        return pdi, mdi, dx

    def preview(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, float | None, float | None]:
        _ = close
        if self._prev_high is None or self._prev_low is None or self._prev_close is None:
            return None, None, None
        tr, pdm, mdm = self._dm_components(
            high, low, self._prev_high, self._prev_low, self._prev_close
        )
        n = self.period
        if self._smooth_tr is not None and self._smooth_pdm is not None and self._smooth_mdm is not None:
            s_tr = self._smooth_tr - (self._smooth_tr / n) + tr
            s_pdm = self._smooth_pdm - (self._smooth_pdm / n) + pdm
            s_mdm = self._smooth_mdm - (self._smooth_mdm / n) + mdm
            pdi, mdi, dx = self._di_and_dx(s_tr, s_pdm, s_mdm)
            if self._adx is not None:
                return ((self._adx * (n - 1) + dx) / n), pdi, mdi
            if self._dx_count + 1 == n:
                return ((self._dx_sum + dx) / n), pdi, mdi
            return None, pdi, mdi
        if self._dm_count + 1 == n:
            pdi, mdi, _dx = self._di_and_dx(self._tr_sum + tr, self._pdm_sum + pdm, self._mdm_sum + mdm)
            return None, pdi, mdi
        return None, None, None

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, float | None, float | None]:
        if self._prev_high is None or self._prev_low is None or self._prev_close is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None, None, None

        tr, pdm, mdm = self._dm_components(
            high, low, self._prev_high, self._prev_low, self._prev_close
        )
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        n = self.period
        if self._smooth_tr is None:
            self._tr_sum += tr
            self._pdm_sum += pdm
            self._mdm_sum += mdm
            self._dm_count += 1
            if self._dm_count < n:
                return None, None, None
            self._smooth_tr = self._tr_sum
            self._smooth_pdm = self._pdm_sum
            self._smooth_mdm = self._mdm_sum
        else:
            assert self._smooth_pdm is not None and self._smooth_mdm is not None
            self._smooth_tr = self._smooth_tr - (self._smooth_tr / n) + tr
            self._smooth_pdm = self._smooth_pdm - (self._smooth_pdm / n) + pdm
            self._smooth_mdm = self._smooth_mdm - (self._smooth_mdm / n) + mdm

        pdi, mdi, dx = self._di_and_dx(self._smooth_tr, self._smooth_pdm, self._smooth_mdm)
        self._plus_di = pdi
        self._minus_di = mdi

        if self._adx is not None:
            self._adx = (self._adx * (n - 1) + dx) / n
            return self._adx, pdi, mdi

        self._dx_sum += dx
        self._dx_count += 1
        if self._dx_count == n:
            self._adx = self._dx_sum / n
        return self._adx, pdi, mdi


class IncrementalBollinger:
    """Bandas de Bollinger O(1) con suma y suma de cuadrados rodante."""

    def __init__(self, period: int = 20, num_std: float = 2.0) -> None:
        if period < 2:
            raise ValueError("period debe ser >= 2.")
        self.period = period
        self.num_std = num_std
        self._values: deque[float] = deque(maxlen=period)
        self._sum = 0.0
        self._sq_sum = 0.0

    @property
    def ready(self) -> bool:
        return len(self._values) == self.period

    @property
    def value(self) -> tuple[float, float, float] | None:
        if not self.ready:
            return None
        return self._bands(self._sum, self._sq_sum)

    def _bands(self, s: float, sq: float) -> tuple[float, float, float]:
        n = self.period
        mean = s / n
        var = max(0.0, (sq / n) - (mean * mean))
        std = math.sqrt(var)
        width = std * self.num_std
        return mean, mean + width, mean - width

    def preview(self, close: float) -> tuple[float, float, float] | None:
        if len(self._values) < self.period - 1:
            return None
        if len(self._values) == self.period:
            oldest = self._values[0]
            s = self._sum - oldest + close
            sq = self._sq_sum - (oldest * oldest) + (close * close)
            return self._bands(s, sq)
        return self._bands(self._sum + close, self._sq_sum + close * close)

    def update(self, close: float) -> tuple[float, float, float] | None:
        if len(self._values) == self.period:
            oldest = self._values[0]
            self._sum -= oldest
            self._sq_sum -= oldest * oldest
        self._values.append(close)
        self._sum += close
        self._sq_sum += close * close
        return self.value


class IncrementalKeltner:
    """Canales de Keltner O(1): EMA(period) +/- mult * ATR(atr_period)."""

    def __init__(
        self,
        ema_period: int = 20,
        atr_period: int = 14,
        atr_mult: float = 1.5,
    ) -> None:
        self._ema = IncrementalEMA(ema_period)
        self._atr = IncrementalATR(atr_period)
        self.atr_mult = atr_mult

    @property
    def ready(self) -> bool:
        return self._ema.ready and self._atr.ready

    @property
    def value(self) -> tuple[float, float, float] | None:
        if not self.ready:
            return None
        mid = self._ema.value
        atr = self._atr.value
        assert mid is not None and atr is not None
        band = atr * self.atr_mult
        return mid, mid + band, mid - band

    def preview(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float, float, float] | None:
        mid = self._ema.preview(close)
        atr = self._atr.preview(high, low, close)
        if mid is None or atr is None:
            return None
        band = atr * self.atr_mult
        return mid, mid + band, mid - band

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float, float, float] | None:
        mid = self._ema.update(close)
        atr = self._atr.update(high, low, close)
        if mid is None or atr is None:
            return None
        band = atr * self.atr_mult
        return mid, mid + band, mid - band


class IncrementalVWAP:
    """VWAP intradía O(1) con reinicio automático diario en UTC."""

    def __init__(self) -> None:
        self._day_bucket: int | None = None
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._value: float | None = None

    @property
    def ready(self) -> bool:
        return self._value is not None

    @property
    def value(self) -> float | None:
        return self._value

    def preview(
        self,
        open_time_ms: int,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> float | None:
        day = open_time_ms // 86_400_000
        tp = (high + low + close) / 3.0
        vol = max(0.0, volume)
        if self._day_bucket != day:
            return tp if vol > 0.0 else None
        tot_vol = self._cum_vol + vol
        if tot_vol <= 0.0:
            return self._value
        return (self._cum_pv + tp * vol) / tot_vol

    def update(
        self,
        open_time_ms: int,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> float | None:
        day = open_time_ms // 86_400_000
        if self._day_bucket != day:
            self._day_bucket = day
            self._cum_pv = 0.0
            self._cum_vol = 0.0
        tp = (high + low + close) / 3.0
        vol = max(0.0, volume)
        if vol > 0.0:
            self._cum_pv += tp * vol
            self._cum_vol += vol
            self._value = self._cum_pv / self._cum_vol
        return self._value
