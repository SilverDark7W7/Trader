"""Pruebas unitarias y de integración de la Fase de Percepción Avanzada (Mejoras 1 y 2)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trader.adapters.feeds.futures_context import (
    BinanceFuturesContextProvider,
    compute_oi_change_pct,
    parse_futures_context_snapshot,
    parse_taker_buy_ratio,
)
from trader.adapters.ml.scorer import FEATURE_NAMES, BayesianLogisticScorer, extract_feature_vector
from trader.adapters.ml.trainer import train_walk_forward_logistic
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.brain_sync_service import BrainSyncService
from trader.domain.engine.hub import IndicatorHub
from trader.domain.engine.indicators import (
    RollingMedian,
    compute_price_action_features,
    project_intrabar_volume,
)
from trader.domain.learning.autopilot import evaluate_autopilot_entry
from trader.domain.learning.models import (
    AutoPilotConfig,
    ModelWeights,
    SignalFeatures,
    SignalScore,
    TrainingSample,
)
from trader.domain.models import Candle, FuturesContextSnapshot, MarketType, Side, SignalStage
from trader.domain.strategies.composer import StrategyComposer


def _candle(
    idx: int,
    *,
    o: float = 100.0,
    h: float = 101.0,
    l: float = 99.0,
    c: float = 100.5,
    vol: float = 100.0,
    is_closed: bool = True,
    symbol: str = "BTCUSDT",
    market: MarketType = MarketType.CRYPTO,
    timeframe: str = "15m",
) -> Candle:
    step_ms = 900_000
    open_ms = 1_700_000_000_000 + idx * step_ms
    return Candle(
        market=market,
        symbol=symbol,
        timeframe=timeframe,
        open_time_ms=open_ms,
        close_time_ms=open_ms + step_ms - 1,
        open=o,
        high=h,
        low=l,
        close=c,
        volume=vol,
        is_closed=is_closed,
    )


def test_rolling_median_volume_resists_extreme_spike_and_unblocks_3_of_4() -> None:
    """19 velas de vol=100 + 1 pico de vol=5000 -> mediana sigue en 100 y vela de 160 supera 1.5x."""
    rm = RollingMedian(20)
    for _ in range(19):
        rm.update(100.0)
    med = rm.update(5000.0)
    assert med == pytest.approx(100.0)

    hub = IndicatorHub("BTCUSDT", "15m", required_indicators=("volume_20", "atr_14"))
    for i in range(19):
        hub.on_candle(_candle(i, vol=100.0, is_closed=True))
    snap_spike = hub.on_candle(_candle(19, vol=5000.0, is_closed=True))
    assert snap_spike is not None
    assert snap_spike.volume_median == pytest.approx(100.0)
    assert snap_spike.volume_avg == pytest.approx(345.0)

    # Siguiente vela cerrada con vol=160 -> con promedio daría 0.46x (bloqueado 3/4), con mediana da 1.60x (>= 1.5x)
    snap_next = hub.on_candle(_candle(20, vol=160.0, is_closed=True))
    assert snap_next is not None
    assert snap_next.volume_median == pytest.approx(100.0)
    assert snap_next.volume_ratio == pytest.approx(1.60)
    assert snap_next.projected_volume_ratio == pytest.approx(1.60)


def test_intrabar_volume_projection_is_visual_only_and_zero_repaint_on_close() -> None:
    """En vela abierta proyecta el ritmo visual, pero jamás confirma intravela ni proyecta al cierre."""
    proj = project_intrabar_volume(
        current_volume=40.0,
        open_time_ms=0,
        close_time_ms=900_000,
        now_ms=225_000,  # 25% transcurrido -> 40 / 0.25 = 160
    )
    assert proj == pytest.approx(160.0)

    # Piso de 15% al nacer la vela para evitar explosiones visuales en el segundo 1
    proj_birth = project_intrabar_volume(
        current_volume=15.0,
        open_time_ms=0,
        close_time_ms=900_000,
        now_ms=1_000,
    )
    assert proj_birth == pytest.approx(100.0)

    composer = StrategyComposer(symbol="BTCUSDT", timeframe="15m", group_id="impulso_rapido")
    # Calentar 60 velas cerradas en tendencia alcista
    for i in range(60):
        px = 100.0 + i * 0.5
        composer.hub.on_candle(_candle(i, o=px - 0.2, h=px + 0.4, l=px - 0.4, c=px, vol=100.0, is_closed=True))

    # Vela #60 ABIERTA al 25% con vol=40 (proyección 1.60x mediana, real 0.40x) -> NUNCA CONFIRMED
    c_open = _candle(60, o=129.8, h=130.6, l=129.7, c=130.5, vol=40.0, is_closed=False)
    snap_open = composer.hub.on_candle(c_open, now_ms=c_open.open_time_ms + 225_000)
    assert snap_open is not None
    assert snap_open.volume_ratio == pytest.approx(0.40)
    assert snap_open.projected_volume_ratio == pytest.approx(1.60, abs=1e-4)
    evts_open = composer.on_candle(c_open)
    assert not any(getattr(getattr(e, "signal", None), "stage", None) is SignalStage.CONFIRMED for e in evts_open)

    # Al cierre oficial con el mismo volumen real 40 -> sin proyección (0.40x exacto)
    c_closed = _candle(60, o=129.8, h=130.6, l=129.7, c=130.5, vol=40.0, is_closed=True)
    snap_closed = composer.hub.on_candle(c_closed)
    assert snap_closed is not None
    assert snap_closed.volume_ratio == pytest.approx(0.40)
    assert snap_closed.projected_volume_ratio == pytest.approx(0.40)


def test_price_action_features_are_deterministic_and_causal() -> None:
    """Verifica ema_extension_atr, wick_rejection_ratio y sr_clearance_atr en BUY y SELL."""
    # BUY estirado +2.5 ATR sobre EMA20, mecha superior larga (75% del rango) y resistencia a 1.2 ATR
    ext, wick, clr = compute_price_action_features(
        is_buy=True,
        open_price=100.0,
        high=104.0,
        low=100.0,
        close=101.0,  # rango=4.0, mecha superior=3.0 => 0.75
        atr=2.0,
        ref_ema=96.0,  # (101 - 96) / 2 = +2.5 ATR
        obstacle_price=103.4,  # (103.4 - 101.0) / 2 = 1.2 ATR
    )
    assert ext == pytest.approx(2.5)
    assert wick == pytest.approx(0.75)
    assert clr == pytest.approx(1.2)

    # SELL limpio sin mecha inferior y sin soporte cercano -> clearance acotado a 5.0
    ext_s, wick_s, clr_s = compute_price_action_features(
        is_buy=False,
        open_price=102.0,
        high=102.5,
        low=100.0,
        close=100.0,  # mecha inferior=0.0
        atr=1.0,
        ref_ema=101.5,  # -(100 - 101.5) / 1.0 = +1.5 ATR
        obstacle_price=None,
    )
    assert ext_s == pytest.approx(1.5)
    assert wick_s == pytest.approx(0.0)
    assert clr_s == pytest.approx(5.0)


def test_futures_context_parsing_offline_degradation_and_extreme_funding_block() -> None:
    """Parseo puro sin red, degradación limpia en Forex/offline y bloqueo solo ante funding extremo >= 8 bps."""
    snap = parse_futures_context_snapshot(
        "BTCUSDT",
        premium_payload={"symbol": "BTCUSDT", "lastFundingRate": "0.0009"},  # +9.0 bps
        oi_payload={"symbol": "BTCUSDT", "openInterest": "102500.0"},
        taker_payload=[{"buyVol": "650.0", "sellVol": "350.0"}],
        oi_history=[100_000.0, 101_000.0],
    )
    assert snap.funding_rate == pytest.approx(0.0009)
    assert snap.funding_rate_bps == pytest.approx(9.0)
    assert snap.oi_change_pct == pytest.approx(2.5)
    assert snap.taker_buy_ratio == pytest.approx(0.65)
    assert snap.taker_imbalance_for(Side.BUY) == pytest.approx(0.30)
    assert snap.taker_imbalance_for(Side.SELL) == pytest.approx(-0.30)
    assert snap.is_extreme_crowding_against(Side.BUY, threshold_bps=8.0) is True
    assert snap.is_extreme_crowding_against(Side.SELL, threshold_bps=8.0) is False

    # Fallback kline de Binance (taker_buy_base_asset_volume / volume)
    assert parse_taker_buy_ratio([[0, "1", "2", "1", "2", "200.0", 0, "0", 10, "130.0"]]) == pytest.approx(0.65)
    assert compute_oi_change_pct([100.0, 103.5]) == pytest.approx(3.5)

    # Degradación limpia en Forex y en proveedor offline/deshabilitado (cero excepciones, cero red)
    provider = BinanceFuturesContextProvider(enabled=True)
    assert provider.get_cached_context("EURUSD") is None
    assert provider.get_cached_context("BTCUSDT") is None
    provider.inject_snapshot(snap)
    assert provider.get_cached_context("BTCUSDT") == snap
    provider.enabled = False
    assert provider.get_cached_context("BTCUSDT") is None

    # Filtro en AutoPilot: bloquea BUY con funding +9.0 bps (>= 8 bps), permite BUY con +1.5 bps y permite SELL con +9.0 bps
    cfg = AutoPilotConfig(
        min_probability=0.52,
        futures_context_enabled=True,
        block_extreme_funding_crowding=True,
        extreme_funding_bps_threshold=8.0,
    )
    good_score = SignalScore(
        probability_tp=0.62,
        expected_r=0.86,
        confidence="Calibrado",
        reasons=(),
        suggested_action="OPERAR",
        risk_multiplier=1.0,
        source="bayesian",
        sample_size=25,
    )
    dec_blk = evaluate_autopilot_entry(
        score=good_score,
        stop_loss=99.0,
        take_profit=102.0,
        config=cfg,
        entry_price=100.0,
        market=MarketType.CRYPTO,
        side_label="BUY",
        symbol="BTCUSDT",
        timeframe="15m",
        funding_rate_bps=9.0,
    )
    assert dec_blk.allow_entry is False
    assert dec_blk.skip_category == "futures"
    assert "Funding extremo" in dec_blk.reason

    dec_ok_normal = evaluate_autopilot_entry(
        score=good_score,
        stop_loss=99.0,
        take_profit=102.0,
        config=cfg,
        entry_price=100.0,
        market=MarketType.CRYPTO,
        side_label="BUY",
        symbol="BTCUSDT",
        timeframe="15m",
        funding_rate_bps=1.5,
    )
    assert dec_ok_normal.allow_entry is True

    dec_ok_sell = evaluate_autopilot_entry(
        score=good_score,
        stop_loss=101.0,
        take_profit=98.0,
        config=cfg,
        entry_price=100.0,
        market=MarketType.CRYPTO,
        side_label="SELL",
        symbol="BTCUSDT",
        timeframe="15m",
        funding_rate_bps=9.0,
    )
    assert dec_ok_sell.allow_entry is True


def test_backward_compatibility_old_json_old_10dim_weights_and_criterio_ia_reasons(tmp_path: Path) -> None:
    """Importar .json viejo sin nuevas claves y evaluar/reentrenar sobre pesos viejos de 10 dims sin errores."""
    old_bundle = tmp_path / "old_brain.json"
    now = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
    old_bundle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "exported_at": now.isoformat(),
                "source_host": "old-phone",
                "trades": [],
                "shadow_trades": [
                    {
                        "shadow_id": "legacy-sh-1",
                        "symbol": "AVAXUSDT",
                        "timeframe": "15m",
                        "strategy_group_id": "chartist_flag_pennant",
                        "side": "sell",
                        "entry_price": 10.0,
                        "stop_loss": 10.2,
                        "take_profit": 9.6,
                        "probability_tp": 0.6,
                        "rejection_reason": "cuarentena",
                        "opened_at": now.isoformat(),
                        "resolved_at": (now + timedelta(minutes=30)).isoformat(),
                        "hit_level": "TP",
                        "r_multiple": 1.88,
                        "regime": "trending",
                        "session": "NY",
                        "mtf_aligned": True,
                        # Sin indicators_snapshot!
                    }
                ],
                "trade_autopsies": [],
                "learned_insights": [],
                "tuning_proposals": [],
            }
        ),
        encoding="utf-8",
    )

    with SqliteStorageRepository(tmp_path / "compat.db") as repo:
        sync = BrainSyncService(repo)
        res = sync.import_brain(old_bundle)
        assert res.shadows_added == 1
        loaded_sh = repo.list_shadow_trades(resolved_only=True, limit=10)
        assert len(loaded_sh) == 1
        assert loaded_sh[0].indicators_snapshot == {}

    # Evaluar scorer con pesos antiguos de 10 dimensiones frente al vector nuevo de 16 dimensiones
    assert len(FEATURE_NAMES) == 16
    legacy_w = ModelWeights(
        symbol="BTCUSDT",
        timeframe="15m",
        version=1,
        feature_names=FEATURE_NAMES[:10],
        means=(20.0,) * 10,
        stds=(5.0,) * 10,
        weights=(0.1,) * 10,
        bias=0.2,
        train_samples=50,
        oos_samples=20,
        brier_oos=0.18,
        expectancy_r_oos=0.35,
        trained_at=now,
    )
    feat = SignalFeatures(
        symbol="BTCUSDT",
        timeframe="15m",
        market=MarketType.CRYPTO,
        strategy_group_id="impulso_rapido",
        side=Side.SELL,
        entry_price=50_000.0,
        stop_loss=50_400.0,
        take_profit=49_200.0,
        regime="trending",
        adx=28.0,
        atr=200.0,
        atr_pct=0.4,
        mtf_aligned=True,
        session="NY",
        relative_volume=1.8,
        rr_ratio=2.0,
        funding_rate_bps=1.0,
        oi_change_pct=1.8,
        taker_imbalance=0.34,
        ema_extension_atr=0.6,
        wick_rejection_ratio=0.10,
        sr_clearance_atr=3.5,
    )
    assert len(extract_feature_vector(feat)) == 16

    scorer_legacy = BayesianLogisticScorer(weights=legacy_w)
    sc_leg = scorer_legacy.score(feat)
    assert sc_leg.source == "hybrid_logistic"
    assert 0.05 <= sc_leg.probability_tp <= 0.95

    # En Warmup, Criterio IA muestra razones claras de Futuros (Taker + OI)
    scorer_warm = BayesianLogisticScorer()
    sc_warm = scorer_warm.score(feat)
    labels = " | ".join(r.label for r in sc_warm.reasons)
    assert "Flujo Taker apoya SELL" in labels
    assert "OI subiendo +1.8%" in labels

    # Reentrenar Walk-Forward con 70 muestras nuevas comparando contra legacy_w (10 dims)
    samples = [
        TrainingSample(
            timestamp_iso=(now + timedelta(hours=i)).isoformat(),
            features=SignalFeatures(
                symbol="BTCUSDT",
                timeframe="15m",
                market=MarketType.CRYPTO,
                strategy_group_id="impulso_rapido",
                side=Side.BUY,
                entry_price=50_000.0,
                stop_loss=49_700.0,
                take_profit=50_600.0,
                regime="trending" if i % 2 == 0 else "ranging",
                adx=30.0 if i % 2 == 0 else 12.0,
                mtf_aligned=True if i % 2 == 0 else False,
                taker_imbalance=0.45 if i % 2 == 0 else -0.45,
                wick_rejection_ratio=0.05 if i % 2 == 0 else 0.70,
                sr_clearance_atr=4.0 if i % 2 == 0 else 0.8,
            ),
            won_tp=1 if i % 2 == 0 else 0,
            r_multiple=2.0 if i % 2 == 0 else -1.0,
        )
        for i in range(70)
    ]
    out = train_walk_forward_logistic(
        samples,
        symbol="BTCUSDT",
        timeframe="15m",
        previous_weights=legacy_w,
    )
    assert out.accepted is True
    assert out.weights is not None
    assert len(out.weights.weights) == 16
