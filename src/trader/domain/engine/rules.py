"""Parámetros y reglas puras de confluencia para señales en 2 etapas."""

from __future__ import annotations

from dataclasses import dataclass

from trader.domain.models import Side, SignalStage

MAX_CONFLUENCES = 4


@dataclass(frozen=True, slots=True)
class EngineParams:
    ema_fast: int = 20
    ema_slow: int = 50
    rsi_period: int = 14
    atr_period: int = 14
    volume_period: int = 20
    volume_multiplier: float = 1.5
    rsi_buy_min: float = 50.0
    rsi_buy_max: float = 70.0
    rsi_sell_min: float = 30.0
    rsi_sell_max: float = 50.0
    cooldown_candles: int = 2
    min_confluences_preparing: int = 3
    min_confluences_confirmed: int = 4
    atr_stop_multiplier: float = 1.5
    atr_target_multiplier: float = 3.0

    def __post_init__(self) -> None:
        if (
            self.ema_fast < 1
            or self.ema_slow < 1
            or self.rsi_period < 1
            or self.atr_period < 1
            or self.volume_period < 1
        ):
            raise ValueError("Todos los periodos deben ser >= 1.")
        if self.ema_fast >= self.ema_slow:
            raise ValueError("ema_fast debe ser menor que ema_slow.")
        if not (1 <= self.min_confluences_preparing <= self.min_confluences_confirmed <= MAX_CONFLUENCES):
            raise ValueError(
                f"Se requiere 1 <= preparing <= confirmed <= {MAX_CONFLUENCES}."
            )
        if self.cooldown_candles < 0:
            raise ValueError("cooldown_candles no puede ser negativo.")


@dataclass(frozen=True, slots=True)
class IndicatorValues:
    close: float
    volume: float
    ema_fast: float
    ema_slow: float
    rsi: float
    atr: float
    volume_avg: float


def score_confluences(v: IndicatorValues, p: EngineParams) -> tuple[int, int]:
    """Calcula el puntaje de confluencias (compra, venta) sobre MAX_CONFLUENCES."""
    volume_ok = v.volume_avg > 0.0 and v.volume >= v.volume_avg * p.volume_multiplier

    buy = 0
    if v.ema_fast > v.ema_slow:
        buy += 1
    if p.rsi_buy_min <= v.rsi < p.rsi_buy_max:
        buy += 1
    if v.close > v.ema_fast:
        buy += 1
    if volume_ok:
        buy += 1

    sell = 0
    if v.ema_fast < v.ema_slow:
        sell += 1
    if p.rsi_sell_min < v.rsi <= p.rsi_sell_max:
        sell += 1
    if v.close < v.ema_fast:
        sell += 1
    if volume_ok:
        sell += 1

    return buy, sell


def decide(
    buy: int,
    sell: int,
    is_closed: bool,
    p: EngineParams,
) -> tuple[SignalStage, Side | None, int]:
    """Determina la etapa de señal según confluencias y si la vela está cerrada."""
    if buy == sell:
        return SignalStage.NEUTRAL, None, buy

    if buy > sell:
        side, score = Side.BUY, buy
    else:
        side, score = Side.SELL, sell

    if is_closed and score >= p.min_confluences_confirmed:
        return SignalStage.CONFIRMED, side, score
    if score >= p.min_confluences_preparing:
        return SignalStage.PREPARING, side, score
    return SignalStage.NEUTRAL, None, score
