"""Motor incremental de señales en 2 etapas (PREPARANDO / CONFIRMADA) con cooldown."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from trader.domain.engine.indicators import (
    IncrementalATR,
    IncrementalEMA,
    IncrementalRSI,
    RollingMedian,
)
from trader.domain.engine.ring_buffer import CandleSeries, UpdateKind
from trader.domain.engine.rules import (
    MAX_CONFLUENCES,
    EngineParams,
    IndicatorValues,
    decide,
    score_confluences,
)
from trader.domain.events import (
    SignalCleared,
    SignalConfirmed,
    SignalEvaluated,
    SignalPreparing,
)
from trader.domain.models import Candle, Side, SignalSnapshot, SignalStage


def _format_reason(v: IndicatorValues, side: Side | None, p: EngineParams) -> str:
    if side is None:
        return "confluencias insuficientes"
    parts: list[str] = []
    if side is Side.BUY:
        if v.ema_fast > v.ema_slow:
            parts.append(f"EMA{p.ema_fast}>EMA{p.ema_slow}")
        if p.rsi_buy_min <= v.rsi < p.rsi_buy_max:
            parts.append(f"RSI {v.rsi:.1f}")
        if v.close > v.ema_fast:
            parts.append(f"cierre>EMA{p.ema_fast}")
    else:
        if v.ema_fast < v.ema_slow:
            parts.append(f"EMA{p.ema_fast}<EMA{p.ema_slow}")
        if p.rsi_sell_min < v.rsi <= p.rsi_sell_max:
            parts.append(f"RSI {v.rsi:.1f}")
        if v.close < v.ema_fast:
            parts.append(f"cierre<EMA{p.ema_fast}")
    if v.volume_avg > 0.0 and v.volume >= v.volume_avg * p.volume_multiplier:
        parts.append(f"volumen x{v.volume / v.volume_avg:.1f}")
    return ", ".join(parts) if parts else "confluencias insuficientes"


class SignalEngine:
    """Evalúa velas entrantes en O(1) emitiendo eventos puros de señal."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        params: EngineParams | None = None,
        history_capacity: int = 500,
        timer: Callable[[], float] | None = None,
    ) -> None:
        self.symbol = symbol.upper()
        self.timeframe = timeframe
        self.params = params or EngineParams()
        self._timer = timer

        self._series = CandleSeries(self.symbol, self.timeframe, capacity=history_capacity)
        self._ema_fast = IncrementalEMA(self.params.ema_fast)
        self._ema_slow = IncrementalEMA(self.params.ema_slow)
        self._rsi = IncrementalRSI(self.params.rsi_period)
        self._atr = IncrementalATR(self.params.atr_period)
        self._volume = RollingMedian(self.params.volume_period)

        self._cooldown: dict[Side, int] = {Side.BUY: 0, Side.SELL: 0}
        self._last_emitted: tuple[SignalStage, Side | None] = (SignalStage.NEUTRAL, None)
        self.last_snapshot: SignalSnapshot | None = None

    @property
    def ready(self) -> bool:
        return (
            self._ema_fast.ready
            and self._ema_slow.ready
            and self._rsi.ready
            and self._atr.ready
            and self._volume.ready
        )

    def _confirm_indicators(self, candle: Candle) -> None:
        self._ema_fast.update(candle.close)
        self._ema_slow.update(candle.close)
        self._rsi.update(candle.close)
        self._atr.update(candle.high, candle.low, candle.close)
        self._volume.update(candle.volume)

    def warmup(self, candles: Sequence[Candle]) -> int:
        """Precalienta los indicadores con velas históricas cerradas sin emitir señales."""
        used = 0
        for candle in candles:
            kind = self._series.update(candle)
            if kind is UpdateKind.CLOSED:
                self._confirm_indicators(candle)
                used += 1
        return used

    def on_candle(
        self,
        candle: Candle,
        timestamp_ms: int | None = None,
    ) -> list[object]:
        """Procesa una vela (intravela o cerrada) y devuelve eventos de señal."""
        t0 = self._timer() if self._timer is not None else None
        kind = self._series.update(candle)
        if kind is UpdateKind.IGNORED:
            return []

        if kind is UpdateKind.CLOSED:
            self._confirm_indicators(candle)
            ema_fast = self._ema_fast.value
            ema_slow = self._ema_slow.value
            rsi = self._rsi.value
            atr = self._atr.value
            vol_avg = self._volume.value
        else:
            ema_fast = self._ema_fast.preview(candle.close)
            ema_slow = self._ema_slow.preview(candle.close)
            rsi = self._rsi.preview(candle.close)
            atr = self._atr.preview(candle.high, candle.low, candle.close)
            vol_avg = self._volume.value

        if (
            not self.ready
            or ema_fast is None
            or ema_slow is None
            or rsi is None
            or atr is None
            or vol_avg is None
        ):
            return []

        values = IndicatorValues(
            close=candle.close,
            volume=candle.volume,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            rsi=rsi,
            atr=atr,
            volume_avg=vol_avg,
        )
        buy_score, sell_score = score_confluences(values, self.params)
        is_closed = kind is UpdateKind.CLOSED
        stage, side, score = decide(buy_score, sell_score, is_closed, self.params)

        newly_confirmed: Side | None = None
        if stage is SignalStage.CONFIRMED and side is not None:
            if self._cooldown[side] > 0:
                stage = SignalStage.PREPARING
            else:
                newly_confirmed = side

        if kind is UpdateKind.CLOSED:
            for s in (Side.BUY, Side.SELL):
                if s is newly_confirmed:
                    self._cooldown[s] = self.params.cooldown_candles
                elif self._cooldown[s] > 0:
                    self._cooldown[s] -= 1

        vol_ratio = candle.volume / vol_avg if vol_avg > 0.0 else 0.0
        indicators: dict[str, float] = {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "rsi": rsi,
            "atr": atr,
            "volume": candle.volume,
            "volume_avg": vol_avg,
            "volume_ratio": vol_ratio,
            "buy_score": float(buy_score),
            "sell_score": float(sell_score),
        }
        if side is Side.BUY:
            indicators["stop_suggest"] = candle.close - atr * self.params.atr_stop_multiplier
            indicators["target_suggest"] = candle.close + atr * self.params.atr_target_multiplier
        elif side is Side.SELL:
            indicators["stop_suggest"] = candle.close + atr * self.params.atr_stop_multiplier
            indicators["target_suggest"] = candle.close - atr * self.params.atr_target_multiplier

        ts = candle.close_time_ms if timestamp_ms is None else timestamp_ms
        app_ms = (self._timer() - t0) * 1000.0 if (self._timer is not None and t0 is not None) else 0.0
        snapshot = SignalSnapshot(
            symbol=self.symbol,
            timeframe=self.timeframe,
            stage=stage,
            side=side,
            confluences=score,
            max_confluences=MAX_CONFLUENCES,
            price=candle.close,
            timestamp_ms=ts,
            indicators=indicators,
            reason=_format_reason(values, side, self.params),
            app_ms=app_ms,
        )

        events: list[object] = []
        if is_closed:
            events.append(SignalEvaluated(signal=snapshot))

        prev_stage, prev_side = self._last_emitted
        if stage is SignalStage.CONFIRMED:
            events.append(SignalConfirmed(signal=snapshot))
        elif stage is SignalStage.PREPARING:
            if (stage, side) != (prev_stage, prev_side):
                events.append(SignalPreparing(signal=snapshot))
        elif stage is SignalStage.NEUTRAL and prev_stage is SignalStage.PREPARING:
            events.append(
                SignalCleared(
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    timestamp_ms=ts,
                    reason="confluencias insuficientes",
                )
            )

        self._last_emitted = (stage, side)
        self.last_snapshot = snapshot
        return events
