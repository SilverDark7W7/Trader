"""Pruebas unitarias de validación de EngineParams y reglas de confluencia."""

from __future__ import annotations

import pytest

from trader.domain.engine.rules import (
    EngineParams,
    IndicatorValues,
    decide,
    score_confluences,
)
from trader.domain.models import Side, SignalStage


def test_engine_params_validation() -> None:
    with pytest.raises(ValueError):
        EngineParams(ema_fast=50, ema_slow=50)
    with pytest.raises(ValueError):
        EngineParams(rsi_period=0)
    with pytest.raises(ValueError):
        EngineParams(min_confluences_preparing=4, min_confluences_confirmed=3)
    with pytest.raises(ValueError):
        EngineParams(min_confluences_confirmed=5)
    with pytest.raises(ValueError):
        EngineParams(cooldown_candles=-1)


def test_score_and_decide_buy_sell_tie_and_intrabar() -> None:
    params = EngineParams()

    buy_vals = IndicatorValues(
        close=105.0,
        volume=20.0,
        ema_fast=102.0,
        ema_slow=100.0,
        rsi=60.0,
        atr=1.5,
        volume_avg=10.0,
    )
    buy, sell = score_confluences(buy_vals, params)
    assert (buy, sell) == (4, 1)  # volumen es compartido
    # Intravela 4/4 solo prepara, nunca confirma
    assert decide(buy, sell, is_closed=False, p=params) == (SignalStage.PREPARING, Side.BUY, 4)
    # Cierre 4/4 confirma
    assert decide(buy, sell, is_closed=True, p=params) == (SignalStage.CONFIRMED, Side.BUY, 4)

    sell_vals = IndicatorValues(
        close=95.0,
        volume=20.0,
        ema_fast=98.0,
        ema_slow=100.0,
        rsi=40.0,
        atr=1.5,
        volume_avg=10.0,
    )
    buy_s, sell_s = score_confluences(sell_vals, params)
    assert (buy_s, sell_s) == (1, 4)
    assert decide(buy_s, sell_s, is_closed=True, p=params) == (SignalStage.CONFIRMED, Side.SELL, 4)

    # Empate -> NEUTRAL
    assert decide(2, 2, is_closed=True, p=params) == (SignalStage.NEUTRAL, None, 2)
    assert decide(3, 3, is_closed=True, p=params) == (SignalStage.NEUTRAL, None, 3)
