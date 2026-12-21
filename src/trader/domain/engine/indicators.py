"""Indicadores técnicos incrementales O(1) en Python escalar (sin mutar en preview)."""

from __future__ import annotations

from collections import deque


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
