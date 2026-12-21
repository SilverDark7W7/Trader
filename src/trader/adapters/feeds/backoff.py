"""Cálculo de backoff exponencial con jitter opcional para reconexiones."""

from __future__ import annotations

import random
from collections.abc import Callable


def next_backoff_delay(
    attempt: int,
    base_s: float = 0.5,
    cap_s: float = 30.0,
    jitter_ratio: float = 0.2,
    rand: Callable[[], float] = random.random,
) -> float:
    """Devuelve la espera en segundos para el intento >= 1 con tope y jitter."""
    exponent = max(0, attempt - 1)
    base_delay = min(cap_s, base_s * (2**exponent))
    return base_delay * (1.0 + jitter_ratio * rand())
