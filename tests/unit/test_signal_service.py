"""Pruebas unitarias de SignalService (enrutamiento por símbolo/timeframe)."""

from __future__ import annotations

from trader.application.signal_service import SignalService
from trader.domain.engine.rules import EngineParams
from trader.domain.events import CandleUpdated, SignalEvaluated
from trader.domain.models import Candle, MarketType


def _candle(symbol: str, tf: str, idx: int, close: float, is_closed: bool = True) -> Candle:
    open_ms = 1_700_000_000_000 + idx * 60_000
    return Candle(
        market=MarketType.CRYPTO,
        symbol=symbol,
        timeframe=tf,
        open_time_ms=open_ms,
        close_time_ms=open_ms + 59_999,
        open=close - 0.5,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        volume=10.0,
        is_closed=is_closed,
    )


def test_signal_service_routes_and_tracks_snapshots() -> None:
    published: list[object] = []
    service = SignalService(params=EngineParams(), publish=published.append)

    hist_btc = [_candle("BTCUSDT", "1m", i, 1000.0 + (2.0 if i % 2 == 0 else -1.0)) for i in range(60)]
    hist_eth = [_candle("ETHUSDT", "5m", i, 200.0 + i * 0.1) for i in range(60)]
    assert service.warmup("btcusdt", "1m", hist_btc) == 60
    assert service.warmup("ETHUSDT", "5m", hist_eth) == 60

    service.handle(CandleUpdated(candle=_candle("BTCUSDT", "1m", 60, 1030.0, True), received_at_ms=9_999))
    service.handle(CandleUpdated(candle=_candle("ETHUSDT", "5m", 60, 210.0, True), received_at_ms=9_999))
    service.handle("ignored-event")

    btc_snap = service.snapshot("BTCUSDT", "1m")
    eth_snap = service.snapshot("ETHUSDT", "5m")
    assert btc_snap is not None and btc_snap.symbol == "BTCUSDT"
    assert eth_snap is not None and eth_snap.symbol == "ETHUSDT"
    assert service.snapshot("BTCUSDT", "15m") is None
    assert len([e for e in published if isinstance(e, SignalEvaluated)]) == 2
