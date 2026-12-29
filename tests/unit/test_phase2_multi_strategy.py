"""Pruebas Fase 2: IndicatorHub perezoso O(1), SwingDetector causal, Régimen, MTF 4h y 5 playbooks."""

from __future__ import annotations

from trader.adapters.feeds.resampling import higher_timeframe_for
from trader.application.backtest_service import compare_groups
from trader.application.signal_service import compute_causal_mtf_context
from trader.config import load_settings
from trader.domain.backtest.models import BacktestConfig
from trader.domain.engine.hub import IndicatorHub, MarketSnapshot
from trader.domain.engine.rules import EngineParams
from trader.domain.engine.swing_detector import SwingDetector
from trader.domain.models import Candle, MarketType, Side
from trader.domain.regime.classifier import MarketRegime, classify_regime
from trader.domain.strategies.composer import StrategyComposer
from trader.domain.strategies.playbooks import CORE_GROUP_IDS, get_playbook
from trader.domain.strategies.recommender import (
    GroupMetadata,
    RecommendationStatus,
    StrategyRecommender,
)


def _make_candle(
    idx: int,
    close: float,
    *,
    open_p: float | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 10.0,
    is_closed: bool = True,
    market: MarketType = MarketType.CRYPTO,
    symbol: str = "BTCUSDT",
    timeframe: str = "15m",
    step_ms: int = 900_000,
) -> Candle:
    o = close - 1.0 if open_p is None else open_p
    h = max(o, close) + 1.5 if high is None else high
    lo = min(o, close) - 1.5 if low is None else low
    open_ms = 1_700_000_000_000 + idx * step_ms
    return Candle(
        market=market,
        symbol=symbol,
        timeframe=timeframe,
        open_time_ms=open_ms,
        close_time_ms=open_ms + step_ms - 1,
        open=o,
        high=h,
        low=lo,
        close=close,
        volume=volume,
        is_closed=is_closed,
    )


def test_indicator_hub_is_lazy_and_preview_does_not_mutate_state() -> None:
    hub = IndicatorHub(
        "BTCUSDT",
        "15m",
        required_indicators=("ema_20", "ema_50", "rsi_14", "atr_14"),
    )
    candles = [_make_candle(i, 100.0 + i * 0.5) for i in range(60)]
    hub.warmup(candles)

    # Indicadores inactivos tienen exactamente 0 actualizaciones (0 CPU)
    assert hub.update_counts["ema_20"] == 60
    assert hub.update_counts["sma_200"] == 0
    assert hub.update_counts["bollinger"] == 0
    assert hub.update_counts["vwap"] == 0
    assert hub.update_counts["swing_fib"] == 0

    # preview() intravela no muta el estado confirmado
    ema_before = hub._ema_20.value if hub._ema_20 else None
    rsi_before = hub._rsi_14.value if hub._rsi_14 else None
    intrabar = _make_candle(60, 180.0, is_closed=False)
    snap_preview = hub.on_candle(intrabar)
    assert snap_preview is not None and not snap_preview.is_closed
    assert snap_preview.ema_fast != ema_before
    assert hub._ema_20 is not None and hub._ema_20.value == ema_before
    assert hub._rsi_14 is not None and hub._rsi_14.value == rsi_before

    # Al activar bollinger después, se rellena perezosamente desde el RingBuffer
    hub.set_required_indicators(("ema_20", "bollinger"))
    assert hub.update_counts["bollinger"] == 60
    assert hub._bollinger is not None and hub._bollinger.ready


def test_swing_detector_has_zero_lookahead_bias() -> None:
    detector = SwingDetector(window_k=3, min_atr_impulse=1.0)
    # Pico claro en t=5 (high=120), seguido de velas menores en t=6, 7, 8
    highs = [100, 102, 104, 106, 110, 120, 114, 110, 107, 105]
    candles = [
        _make_candle(i, float(h - 2), high=float(h), low=float(h - 4))
        for i, h in enumerate(highs)
    ]

    for idx in range(8):
        detector.update(candles[idx], atr=2.0)
        # Antes de t + k (= 5 + 3 = 8), el pivote de t=5 JAMÁS puede existir
        assert detector.last_high is None, f"Look-ahead detectado en vela {idx}!"

    # Recién al cierre de t + k = 8 el pivote de t=5 queda confirmado
    detector.update(candles[8], atr=2.0)
    assert detector.last_high is not None
    assert detector.last_high.price == 120.0
    assert detector.last_high.pivot_time_ms == candles[5].open_time_ms
    assert detector.last_high.confirmed_at_ms == candles[8].close_time_ms


def test_mtf_4h_mapping_and_strict_closed_candles_causality() -> None:
    assert higher_timeframe_for("1m") == "15m"
    assert higher_timeframe_for("5m") == "1h"
    assert higher_timeframe_for("15m") == "4h"
    assert higher_timeframe_for("1h") == "4h"

    # 60 velas cerradas alcistas en 4h + 1 vela ABIERTA con crash extremo que debe ignorarse
    closed_4h = [_make_candle(i, 100.0 + i * 2.0, timeframe="4h", step_ms=14_400_000) for i in range(60)]
    open_crash = _make_candle(60, 10.0, is_closed=False, timeframe="4h", step_ms=14_400_000)

    mtf = compute_causal_mtf_context("4h", [*closed_4h, open_crash])
    assert mtf.ready is True
    assert mtf.timeframe == "4h"
    assert mtf.direction is Side.BUY


def test_regime_classifier_covers_all_four_regimes() -> None:
    c = _make_candle(1, 100.0)

    # VOLATILE
    r_vol = classify_regime(MarketSnapshot(candle=c, is_closed=True, has_real_volume=True, atr_pct=2.5, adx=30.0))
    assert r_vol.regime is MarketRegime.VOLATILE

    # SQUEEZE (Bollinger dentro de Keltner)
    r_sq = classify_regime(
        MarketSnapshot(
            candle=c, is_closed=True, has_real_volume=True,
            atr_pct=0.4, adx=15.0,
            bb_upper=101.0, bb_lower=99.0,
            kc_upper=102.0, kc_lower=98.0,
        )
    )
    assert r_sq.regime is MarketRegime.SQUEEZE

    # TRENDING
    r_tr = classify_regime(
        MarketSnapshot(
            candle=c, is_closed=True, has_real_volume=True,
            atr_pct=0.5, adx=28.0, ema_fast=101.0, ema_slow=100.0,
        )
    )
    assert r_tr.regime is MarketRegime.TRENDING

    # RANGING
    r_rg = classify_regime(
        MarketSnapshot(
            candle=c, is_closed=True, has_real_volume=True,
            atr_pct=0.3, adx=14.0, ema_fast=100.05, ema_slow=100.0,
        )
    )
    assert r_rg.regime is MarketRegime.RANGING


def test_strategies_catalog_recommender_forex_vwap_block_and_atr_fallback() -> None:
    settings = load_settings()
    cat = settings.strategies
    assert len(cat.core_groups()) == 5
    assert {g.id for g in cat.core_groups()} == set(CORE_GROUP_IDS)
    for g in cat.core_groups():
        assert g.guide.filter_step and g.guide.zone_step and g.guide.trigger_step
        assert g.guide.reading_tip

    metas = tuple(
        GroupMetadata(
            id=g.id, name=g.name, tier=g.tier,
            target_regimes=g.target_regimes, ideal_markets=g.ideal_markets,
            min_timeframe=g.min_timeframe, ideal_timeframes=g.ideal_timeframes,
            requires_real_volume=g.requires_real_volume,
            volume_fallback_for_forex=g.volume_fallback_for_forex,
        )
        for g in cat.groups
    )
    rec = StrategyRecommender(metas)

    # VWAP bloqueado en Forex
    vwap_meta = next(m for m in metas if m.id == "flujo_intradia_vwap")
    vwap_fx = rec.evaluate_group(
        vwap_meta, market=MarketType.FOREX, has_real_volume=False, timeframe="5m", regime=MarketRegime.TRENDING
    )
    assert vwap_fx.hard_blocked is True
    assert vwap_fx.status is RecommendationStatus.NO_RECOMENDADO

    # Tendencia institucional advertida en 1m (ruido), recomendada en 15m
    inst_meta = next(m for m in metas if m.id == "tendencia_institucional")
    inst_1m = rec.evaluate_group(
        inst_meta, market=MarketType.CRYPTO, has_real_volume=True, timeframe="1m", regime=MarketRegime.TRENDING
    )
    assert inst_1m.status is RecommendationStatus.NO_RECOMENDADO
    inst_15m = rec.evaluate_group(
        inst_meta, market=MarketType.CRYPTO, has_real_volume=True, timeframe="15m", regime=MarketRegime.TRENDING
    )
    assert inst_15m.status is RecommendationStatus.RECOMENDADO

    # Impulso Rápido en Forex usa expansión cuerpo/rango vs ATR
    fx_candle = _make_candle(
        10, 1.0860, open_p=1.0840, high=1.0865, low=1.0838, market=MarketType.FOREX, symbol="EURUSD"
    )
    snap_fx = MarketSnapshot(
        candle=fx_candle,
        is_closed=True,
        has_real_volume=False,
        ema_fast=1.0850,
        ema_slow=1.0830,
        rsi=58.0,
        atr=0.0020,
        body_atr_ratio=1.0,
        range_atr_ratio=1.35,
        adx=26.0,
    )
    ev = get_playbook("impulso_rapido").evaluate(snap_fx, classify_regime(snap_fx))
    assert ev.confluences == 4
    assert "Forex" in ev.volume_mode_note


def test_group_backtest_runs_all_five_core_groups_without_error() -> None:
    candles = []
    price = 100.0
    for i in range(280):
        delta = 0.4 if (i // 20) % 2 == 0 else -0.2
        nxt = max(10.0, price + delta)
        candles.append(_make_candle(i, nxt, open_p=price, volume=10.0 + (i % 5) * 4.0))
        price = nxt

    cfg = BacktestConfig(warmup_candles=210)
    results = compare_groups(candles, CORE_GROUP_IDS, EngineParams(), cfg)
    assert len(results) == 5
    for gid, res in results:
        assert gid in CORE_GROUP_IDS
        assert res.candles_evaluated == 70
