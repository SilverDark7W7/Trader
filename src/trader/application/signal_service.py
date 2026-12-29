"""Caso de uso: enruta velas hacia StrategyComposer (IndicatorHub O(1) + MTF causal)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from trader.domain.engine.hub import MtfContext
from trader.domain.engine.indicators import IncrementalEMA, RollingMean
from trader.domain.engine.rules import EngineParams
from trader.domain.engine.signal_engine import SignalEngine
from trader.domain.events import CandleUpdated
from trader.domain.models import Candle, Side, SignalSnapshot
from trader.domain.strategies.composer import StrategyComposer
from trader.domain.strategies.recommender import GroupMetadata


def compute_causal_mtf_context(timeframe: str, candles: Sequence[Candle]) -> MtfContext:
    """Calcula dirección MTF usando estrictamente velas cerradas (cero look-ahead)."""
    closed = [c for c in candles if c.is_closed]
    if not closed:
        return MtfContext(timeframe=timeframe, direction=None, ready=False)
    ema20 = IncrementalEMA(20)
    ema50 = IncrementalEMA(50)
    sma200 = RollingMean(200)
    for c in closed:
        ema20.update(c.close)
        ema50.update(c.close)
        sma200.update(c.close)
    ef = ema20.value
    es = ema50.value
    s200 = sma200.value
    direction: Side | None = None
    ready = False
    if ef is not None and es is not None:
        ready = True
        if ef > es:
            direction = Side.BUY
        elif ef < es:
            direction = Side.SELL
    return MtfContext(
        timeframe=timeframe,
        direction=direction,
        ema_fast=ef,
        ema_slow=es,
        sma_200=s200,
        ready=ready,
    )


class SignalService:
    """Gestiona StrategyComposer (o SignalEngine legado) por (símbolo, temporalidad)."""

    def __init__(
        self,
        params: EngineParams,
        publish: Callable[[object], None],
        timer: Callable[[], float] | None = None,
        history_capacity: int = 500,
        *,
        group_id: str | None = None,
        groups_metadata: Sequence[GroupMetadata] = (),
    ) -> None:
        self._params = params
        self._publish = publish
        self._timer = timer
        self._history_capacity = history_capacity
        self._use_composer = group_id is not None or bool(groups_metadata)
        self._active_group_id = group_id or "impulso_rapido"
        self._groups_metadata = tuple(groups_metadata)
        self._engines: dict[tuple[str, str], SignalEngine] = {}
        self._composers: dict[tuple[str, str], StrategyComposer] = {}
        self._mtf_by_symbol: dict[str, MtfContext] = {}

    @property
    def active_group_id(self) -> str:
        return self._active_group_id

    def set_active_group(self, group_id: str) -> None:
        self._active_group_id = group_id
        self._use_composer = True
        for composer in self._composers.values():
            composer.set_group(group_id)
            if composer.last_market_snapshot is not None:
                c = composer.last_market_snapshot.candle
                mtf = self._mtf_by_symbol.get(c.symbol.upper())
                for evt in composer.on_candle(c, mtf=mtf):
                    self._publish(evt)

    def update_mtf_candles(self, symbol: str, higher_tf: str, candles: Sequence[Candle]) -> MtfContext:
        ctx = compute_causal_mtf_context(higher_tf, candles)
        sym_u = symbol.upper()
        self._mtf_by_symbol[sym_u] = ctx
        for (c_sym, _tf), composer in self._composers.items():
            if c_sym == sym_u and composer.last_market_snapshot is not None:
                c = composer.last_market_snapshot.candle
                for evt in composer.on_candle(c, mtf=ctx):
                    self._publish(evt)
        return ctx

    def _get_or_create_engine(self, symbol: str, timeframe: str) -> SignalEngine:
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

    def _get_or_create_composer(self, symbol: str, timeframe: str) -> StrategyComposer:
        key = (symbol.upper(), timeframe)
        comp = self._composers.get(key)
        if comp is None:
            comp = StrategyComposer(
                symbol=key[0],
                timeframe=key[1],
                group_id=self._active_group_id,
                engine_params=self._params,
                groups_metadata=self._groups_metadata,
                history_capacity=self._history_capacity,
                timer=self._timer,
            )
            self._composers[key] = comp
        return comp

    def warmup(self, symbol: str, timeframe: str, candles: Sequence[Candle]) -> int:
        if self._use_composer:
            comp = self._get_or_create_composer(symbol, timeframe)
            return comp.warmup(candles)
        engine = self._get_or_create_engine(symbol, timeframe)
        return engine.warmup(candles)

    def handle(self, event: object) -> None:
        if not isinstance(event, CandleUpdated):
            return
        candle = event.candle
        if self._use_composer:
            comp = self._get_or_create_composer(candle.symbol, candle.timeframe)
            mtf = self._mtf_by_symbol.get(candle.symbol.upper())
            for out_event in comp.on_candle(
                candle,
                timestamp_ms=event.received_at_ms,
                mtf=mtf,
            ):
                self._publish(out_event)
            return

        engine = self._get_or_create_engine(candle.symbol, candle.timeframe)
        for out_event in engine.on_candle(candle, timestamp_ms=event.received_at_ms):
            self._publish(out_event)

    def snapshot(self, symbol: str, timeframe: str) -> SignalSnapshot | None:
        key = (symbol.upper(), timeframe)
        if self._use_composer:
            comp = self._composers.get(key)
            return None if comp is None else comp.last_snapshot
        engine = self._engines.get(key)
        return None if engine is None else engine.last_snapshot
