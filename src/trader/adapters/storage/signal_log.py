"""Adaptador de registro estructurado JSONL para señales emitidas."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import orjson

from trader.domain.events import SignalCleared, SignalConfirmed, SignalPreparing


def _default_clock_ms() -> int:
    return time.time_ns() // 1_000_000


class JsonlSignalLogger:
    """Persiste eventos SignalPreparing / SignalConfirmed / SignalCleared en JSONL."""

    def __init__(
        self,
        path: Path,
        clock_ms: Callable[[], int] = _default_clock_ms,
    ) -> None:
        self._path = path
        self._clock_ms = clock_ms

    def __call__(self, event: object) -> None:
        record: dict[str, object] | None = None
        if isinstance(event, (SignalPreparing, SignalConfirmed)):
            sig = event.signal
            record = {
                "type": type(event).__name__,
                "symbol": sig.symbol,
                "timeframe": sig.timeframe,
                "stage": sig.stage.value,
                "side": None if sig.side is None else sig.side.value,
                "confluences": sig.confluences,
                "price": sig.price,
                "timestamp_ms": sig.timestamp_ms,
                "indicators": sig.indicators,
                "reason": sig.reason,
                "app_ms": sig.app_ms,
                "logged_at_ms": self._clock_ms(),
            }
        elif isinstance(event, SignalCleared):
            record = {
                "type": type(event).__name__,
                "symbol": event.symbol,
                "timeframe": event.timeframe,
                "stage": "neutral",
                "side": None,
                "confluences": 0,
                "price": None,
                "timestamp_ms": event.timestamp_ms,
                "indicators": {},
                "reason": event.reason,
                "app_ms": 0.0,
                "logged_at_ms": self._clock_ms(),
            }

        if record is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("ab") as fh:
            fh.write(orjson.dumps(record))
            fh.write(b"\n")
