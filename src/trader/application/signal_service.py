"""Caso de uso: enruta velas hacia el SignalEngine correspondiente por (símbolo, tf)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from trader.domain.engine.rules import EngineParams
from trader.domain.engine.signal_engine import SignalEngine
from trader.domain.events import CandleUpdated
from trader.domain.models import Candle, SignalSnapshot


class SignalService:
    """Gestiona un SignalEngine por cada par (símbolo, timeframe)."""

    def __init__(
        self,
        params: EngineParams,
        publish: Callable[[object], None],
        timer: Callable[[], float] | None = None,
        history_capacity: int = 500,
    ) -> None:
        self._params = params
        self._publish = publish
        self._timer = timer
        self._history_capacity = history_capacity
        self._engines: dict[tuple[str, str], SignalEngine] = {}

    def _get_or_create(self, symbol: str, timeframe: str) -> SignalEngine:
        key = (symbol.upper(), timeframe)
        engine = self._engines.get(key)
        if engine is None:
            engine = SignalEngine(
                symbol=key[0],
                timeframe=key[1],
                params=self._params,
                history_capacity=self._history_capacity,
                timer=self._timer,
            )
            self._engines[key] = engine
        return engine

    def warmup(self, symbol: str, timeframe: str, candles: Sequence[Candle]) -> int:
        engine = self._get_or_create(symbol, timeframe)
        return engine.warmup(candles)

    def handle(self, event: object) -> None:
        if not isinstance(event, CandleUpdated):
            return
        candle = event.candle
        engine = self._get_or_create(candle.symbol, candle.timeframe)
        for out_event in engine.on_candle(candle, timestamp_ms=event.received_at_ms):
            self._publish(out_event)

    def snapshot(self, symbol: str, timeframe: str) -> SignalSnapshot | None:
        engine = self._engines.get((symbol.upper(), timeframe))
        return None if engine is None else engine.last_snapshot
