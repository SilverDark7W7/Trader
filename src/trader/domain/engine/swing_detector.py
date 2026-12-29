"""Detector causal de pivotes (Swing High / Swing Low) y niveles Fibonacci sin look-ahead."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from trader.domain.models import Candle, Side


@dataclass(frozen=True, slots=True)
class SwingPivot:
    price: float
    pivot_time_ms: int
    confirmed_at_ms: int
    is_high: bool


@dataclass(frozen=True, slots=True)
class FibLevels:
    """Retrocesos de Fibonacci calculados estrictamente a partir de pivotes ya confirmados."""

    swing_low: float
    swing_high: float
    direction: Side  # BUY = impulso alcista (retroceso hacia abajo); SELL = impulso bajista
    confirmed_at_ms: int
    r382: float
    r500: float
    r618: float
    r786: float

    @property
    def golden_low(self) -> float:
        return min(self.r500, self.r618)

    @property
    def golden_high(self) -> float:
        return max(self.r500, self.r618)

    def in_golden_zone(self, price: float, tolerance: float = 0.0) -> bool:
        return (self.golden_low - tolerance) <= price <= (self.golden_high + tolerance)


class SwingDetector:
    """Detecta pivotes confirmados con ventana `k` (solo visibles a partir de t + k)."""

    def __init__(self, window_k: int = 3, min_atr_impulse: float = 2.5) -> None:
        if window_k < 1:
            raise ValueError("window_k debe ser >= 1.")
        if min_atr_impulse < 0.0:
            raise ValueError("min_atr_impulse debe ser >= 0.")
        self.window_k = window_k
        self.min_atr_impulse = min_atr_impulse
        self._window: deque[Candle] = deque(maxlen=(2 * window_k) + 1)
        self.last_high: SwingPivot | None = None
        self.last_low: SwingPivot | None = None
        self.fib: FibLevels | None = None

    def update(self, candle: Candle, atr: float | None) -> FibLevels | None:
        """Procesa una vela cerrada y confirma un pivote en `t` únicamente al cierre `t + k`."""
        self._window.append(candle)
        if len(self._window) < (2 * self.window_k) + 1:
            return self.fib

        center_idx = self.window_k
        center = self._window[center_idx]
        confirmed_ms = candle.close_time_ms

        is_swing_high = True
        is_swing_low = True
        for i, c in enumerate(self._window):
            if i == center_idx:
                continue
            if c.high >= center.high:
                is_swing_high = False
            if c.low <= center.low:
                is_swing_low = False
            if not is_swing_high and not is_swing_low:
                break

        changed = False
        if is_swing_high:
            self.last_high = SwingPivot(
                price=center.high,
                pivot_time_ms=center.open_time_ms,
                confirmed_at_ms=confirmed_ms,
                is_high=True,
            )
            changed = True
        if is_swing_low:
            self.last_low = SwingPivot(
                price=center.low,
                pivot_time_ms=center.open_time_ms,
                confirmed_at_ms=confirmed_ms,
                is_high=False,
            )
            changed = True

        if changed and self.last_high is not None and self.last_low is not None:
            hi = self.last_high.price
            lo = self.last_low.price
            span = hi - lo
            min_span = (atr * self.min_atr_impulse) if (atr is not None and atr > 0.0) else 0.0
            if span > 0.0 and span >= min_span:
                if self.last_high.pivot_time_ms >= self.last_low.pivot_time_ms:
                    # Impulso alcista: Low -> High, retrocesos se miden desde High hacia abajo
                    self.fib = FibLevels(
                        swing_low=lo,
                        swing_high=hi,
                        direction=Side.BUY,
                        confirmed_at_ms=confirmed_ms,
                        r382=hi - span * 0.382,
                        r500=hi - span * 0.500,
                        r618=hi - span * 0.618,
                        r786=hi - span * 0.786,
                    )
                else:
                    # Impulso bajista: High -> Low, retrocesos se miden desde Low hacia arriba
                    self.fib = FibLevels(
                        swing_low=lo,
                        swing_high=hi,
                        direction=Side.SELL,
                        confirmed_at_ms=confirmed_ms,
                        r382=lo + span * 0.382,
                        r500=lo + span * 0.500,
                        r618=lo + span * 0.618,
                        r786=lo + span * 0.786,
                    )

        return self.fib
