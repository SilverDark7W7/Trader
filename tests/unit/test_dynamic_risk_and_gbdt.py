"""Pruebas unitarias y de integración de Mejora 3 (Riesgo Dinámico) y Mejora 5 (Time-Decay, Purged WF, GBDT)."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trader.adapters.ml.scorer import FEATURE_NAMES, BayesianLogisticScorer, extract_feature_vector
from trader.adapters.ml.trainer import build_purged_expanding_folds, train_walk_forward_logistic
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.brain_sync_service import BrainSyncService
from trader.application.journal_service import JournalService
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.domain.events import PositionPriceTick
from trader.domain.learning.gbdt import GBDT_MODEL_TYPE, GBDTDepth2Model
from trader.domain.learning.models import SignalFeatures, TrainingSample
from trader.domain.learning.time_decay import compute_time_decay_weight
from trader.domain.models import MarketType, Side, TradeRecord
from trader.domain.trading.position_sizing import DynamicRiskConfig, compute_dynamic_risk_pct


def test_dynamic_risk_tiers_drawdown_throttle_portfolio_cap_and_autobe_liberation(tmp_path: Path) -> None:
    """Verifica 0.75x en Warmup, 0.50x tras 2 SL, 1.25x solo en alta convicción, techo 4% y liberación en Auto-BE."""
    cfg = DynamicRiskConfig(
        enabled=True,
        min_risk_pct=1.0,
        max_risk_pct=2.5,
        max_total_open_risk_pct=4.0,
    )

    # 1) WARMUP -> 0.75x (1.5% sobre base 2.0%)
    d_warm = compute_dynamic_risk_pct(
        base_risk_pct=2.0,
        is_warmup=True,
        expected_r_net=0.40,
        mtf_aligned=True,
        chartist_alignment="SUPPORT",
        config=cfg,
    )
    assert d_warm.accepted is True
    assert d_warm.effective_risk_pct == pytest.approx(1.5)
    assert d_warm.multiplier == pytest.approx(0.75)

    # 2) 1 SL consecutivo -> 0.75x (1.5%); 2 SL consecutivos -> 0.50x (1.0%)
    d_dd1 = compute_dynamic_risk_pct(
        base_risk_pct=2.0,
        is_warmup=False,
        expected_r_net=0.30,
        consecutive_losses=1,
        config=cfg,
    )
    assert d_dd1.effective_risk_pct == pytest.approx(1.5)
    assert d_dd1.tier == "DRAWDOWN_THROTTLE"

    d_dd2 = compute_dynamic_risk_pct(
        base_risk_pct=2.0,
        is_warmup=False,
        expected_r_net=0.30,
        consecutive_losses=2,
        config=cfg,
    )
    assert d_dd2.effective_risk_pct == pytest.approx(1.0)
    assert d_dd2.multiplier == pytest.approx(0.50)

    # 3) Alta convicción (1.25x = 2.5%) exige TODAS las condiciones (sin refuerzo queda en 2.0%)
    d_no_ref = compute_dynamic_risk_pct(
        base_risk_pct=2.0,
        is_warmup=False,
        expected_r_net=0.30,
        mtf_aligned=True,
        chartist_alignment="NEUTRAL",
        taker_imbalance=0.10,
        consecutive_losses=0,
        config=cfg,
    )
    assert d_no_ref.effective_risk_pct == pytest.approx(2.0)
    assert d_no_ref.tier == "STANDARD"

    d_hi = compute_dynamic_risk_pct(
        base_risk_pct=2.0,
        is_warmup=False,
        expected_r_net=0.30,
        mtf_aligned=True,
        chartist_alignment="SUPPORT",
        taker_imbalance=0.30,
        oi_change_pct=1.5,
        consecutive_losses=0,
        config=cfg,
    )
    assert d_hi.effective_risk_pct == pytest.approx(2.5)
    assert d_hi.multiplier == pytest.approx(1.25)
    assert d_hi.tier == "HIGH_CONVICTION"

    # 4) Techo duro 4.0%: con 2.5% vivo recorta a 1.5%; con 3.7% vivo (< 0.5% restante) bloquea
    d_clip = compute_dynamic_risk_pct(
        base_risk_pct=2.0,
        is_warmup=False,
        expected_r_net=0.30,
        open_live_risk_pct=2.5,
        config=cfg,
    )
    assert d_clip.accepted is True
    assert d_clip.clipped_by_portfolio_cap is True
    assert d_clip.effective_risk_pct == pytest.approx(1.5)

    d_blk = compute_dynamic_risk_pct(
        base_risk_pct=2.0,
        is_warmup=False,
        expected_r_net=0.30,
        open_live_risk_pct=3.7,
        config=cfg,
    )
    assert d_blk.accepted is False
    assert d_blk.tier == "BLOCKED_CAP"

    # 5) Integración PaperTrader: al activarse Auto-BE neto, open_live_risk_pct cae a 0.0%
    with SqliteStorageRepository(tmp_path / "dyn_be.db") as repo:
        journal = JournalService(repo=repo)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=2.0,
                broker_profile="crypto_futures",
                max_leverage=5.0,
                fee_bps_per_side=5.0,
                spread_bps=2.0,
                auto_breakeven_enabled=True,
                auto_breakeven_trigger_r=1.2,
            ),
            market=MarketType.CRYPTO,
        )
        t = paper.open_autopilot_trade(
            symbol="SOLUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.0,
            take_profit=102.2,
            risk_multiplier=1.25,
            sizing_reason="Alta convicción",
        )
        assert t is not None
        assert paper.open_live_risk_pct == pytest.approx(2.5, abs=0.05)

        # Precio sube a +1.3R -> activa Auto-BE neto -> riesgo vivo residual cae a 0.0%!
        paper.handle(PositionPriceTick("SOLUSDT", 101.30, 101.30, 100.50, 1_700_000_050_000))
        assert paper.open_live_risk_pct == pytest.approx(0.0)


def test_time_decay_exact_weights_and_bayesian_recency_dominance(tmp_path: Path) -> None:
    """45d -> 0.50, 90d -> 0.25, muy viejo -> piso 0.15; en Bayesiano lo reciente domina sobre lo antiguo."""
    ref = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)
    assert compute_time_decay_weight(ref, ref, half_life_days=45.0, min_weight=0.15) == pytest.approx(1.0)
    assert compute_time_decay_weight(
        ref - timedelta(days=45), ref, half_life_days=45.0, min_weight=0.15
    ) == pytest.approx(0.50)
    assert compute_time_decay_weight(
        ref - timedelta(days=90), ref, half_life_days=45.0, min_weight=0.15
    ) == pytest.approx(0.25)
    assert compute_time_decay_weight(
        ref - timedelta(days=400), ref, half_life_days=45.0, min_weight=0.15
    ) == pytest.approx(0.15)

    with SqliteStorageRepository(tmp_path / "td.db") as repo:
        # 1 pérdida vieja (hace 135 días -> peso 0.15) vs 1 victoria hoy (peso 1.0)
        old_o = ref - timedelta(days=135, hours=1)
        old_c = ref - timedelta(days=135)
        repo.save_trade(
            TradeRecord(
                trade_id="old-loss",
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="15m",
                side=Side.BUY,
                origin="paper_signal",
                opened_at=old_o,
                closed_at=old_c,
                entry_price=50_000.0,
                stop_loss=49_500.0,
                take_profit=51_000.0,
                exit_price=49_500.0,
                pnl=-2.0,
                r_multiple=-1.0,
                strategy_group_id="impulso_rapido",
                regime="trending",
                mtf_aligned=True,
                session="NY",
            )
        )
        repo.save_trade(
            TradeRecord(
                trade_id="new-win",
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="15m",
                side=Side.BUY,
                origin="paper_signal",
                opened_at=ref - timedelta(hours=1),
                closed_at=ref,
                entry_price=50_000.0,
                stop_loss=49_500.0,
                take_profit=51_000.0,
                exit_price=51_000.0,
                pnl=4.0,
                r_multiple=2.0,
                strategy_group_id="impulso_rapido",
                regime="trending",
                mtf_aligned=True,
                session="NY",
            )
        )
        repo.flush()
        sync = BrainSyncService(repo)
        sync.rebuild_bayesian_stats_from_history(time_decay_enabled=True, half_life_days=45.0, min_sample_weight=0.15)
        repo.flush()
        bks = repo.list_bayesian_buckets(symbol="BTCUSDT", timeframe="15m")
        assert len(bks) == 1
        assert bks[0].wins == pytest.approx(1.0)
        assert bks[0].losses == pytest.approx(0.15)
        assert bks[0].total_r == pytest.approx(2.0 * 1.0 - 1.0 * 0.15)


def test_purged_multi_window_walk_forward_purges_overlap_and_checks_fold_stability() -> None:
    """Purga trades de train que cierren después del inicio de val_fold y rechaza inestabilidad (< 60%)."""
    t0 = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    samples: list[TrainingSample] = []
    for i in range(60):
        open_dt = t0 + timedelta(hours=i * 2)
        # Inyectar fuga deliberada en la muestra #23: abre antes del fold 1 pero cierra MUCHO después
        close_dt = (t0 + timedelta(days=30)) if i == 23 else (open_dt + timedelta(minutes=30))
        feat = SignalFeatures(
            symbol="BTCUSDT",
            timeframe="15m",
            market=MarketType.CRYPTO,
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=50_000.0,
            stop_loss=49_700.0,
            take_profit=50_600.0,
            regime="trending",
            adx=30.0 if i % 2 == 0 else 12.0,
            mtf_aligned=True if i % 2 == 0 else False,
        )
        samples.append(
            TrainingSample(
                timestamp_iso=open_dt.isoformat(),
                features=feat,
                won_tp=1 if i % 2 == 0 else 0,
                r_multiple=2.0 if i % 2 == 0 else -1.0,
                resolved_at_iso=close_dt.isoformat(),
                sample_id=f"p-{i}",
            )
        )

    folds = build_purged_expanding_folds(samples, min_oos_samples=20)
    assert len(folds) == 3
    # La muestra #23 tiene cierre en día 30 -> DEBE ser purgada de train_fold en los 3 folds
    for tr_f, _va_f in folds:
        assert all(s.sample_id != "p-23" for s in tr_f)

    # Estabilidad < 60%: solo gana en 1 de 4 folds (los otros 3 pierden) -> DEBE rechazar
    unstable: list[TrainingSample] = []
    for i in range(100):
        open_dt = t0 + timedelta(hours=i * 2)
        # En train (0..39) y fold 1 (40..54) sigue patrón; en folds 2..4 (55..99) casi todo pierde
        in_good_window = i < 55
        good = (i % 2 == 0) if in_good_window else (i % 10 == 0)
        feat = SignalFeatures(
            symbol="ETHUSDT",
            timeframe="15m",
            market=MarketType.CRYPTO,
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=3_000.0,
            stop_loss=2_970.0,
            take_profit=3_060.0,
            regime="trending" if (i % 2 == 0) else "ranging",
            adx=32.0 if (i % 2 == 0) else 12.0,
            mtf_aligned=True if (i % 2 == 0) else False,
        )
        unstable.append(
            TrainingSample(
                timestamp_iso=open_dt.isoformat(),
                features=feat,
                won_tp=1 if good else 0,
                r_multiple=2.0 if good else -1.0,
                resolved_at_iso=(open_dt + timedelta(minutes=30)).isoformat(),
                sample_id=f"u-{i}",
            )
        )
    out_unstab = train_walk_forward_logistic(unstable, symbol="ETHUSDT", timeframe="15m")
    assert out_unstab.accepted is False
    assert out_unstab.winner_kind == "BAYESIAN_ONLY"


def test_pure_python_gbdt_beats_logistic_on_nonlinear_interaction_fast_explainable_and_gated(
    tmp_path: Path,
) -> None:
    """En problema no lineal (interacción XOR de 2 features), GBDT vence a Logística, infiere < 50 µs y explica Top 3."""
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    samples: list[TrainingSample] = []
    # Problema XOR balanceado: gana cuando (taker_imbalance > 0) == (ema_extension_atr < 1.5)
    # Ninguna de las 2 variables por sí sola predice nada (~50% marginal), solo su interacción de profundidad 2!
    quadrants = (
        (+0.45, 0.5, True),   # taker > 0 y ema baja -> GANA
        (-0.45, 3.0, True),   # taker < 0 y ema alta -> GANA
        (+0.45, 3.0, False),  # taker > 0 y ema alta -> PIERDE
        (-0.45, 0.5, False),  # taker < 0 y ema baja -> PIERDE
    )
    for i in range(240):
        taker_v, ema_v, win = quadrants[i % 4]
        open_dt = t0 + timedelta(hours=i * 2)
        feat = SignalFeatures(
            symbol="BTCUSDT",
            timeframe="15m",
            market=MarketType.CRYPTO,
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=50_000.0,
            stop_loss=49_700.0,
            take_profit=50_600.0,
            regime="trending",
            adx=25.0,
            atr=200.0,
            atr_pct=0.40,
            mtf_aligned=True,
            session="NY",
            relative_volume=1.6,
            rr_ratio=2.0,
            taker_imbalance=taker_v,
            ema_extension_atr=ema_v,
            wick_rejection_ratio=0.10,
            sr_clearance_atr=3.5,
        )
        samples.append(
            TrainingSample(
                timestamp_iso=open_dt.isoformat(),
                features=feat,
                won_tp=1 if win else 0,
                r_multiple=1.90 if win else -1.10,
                resolved_at_iso=(open_dt + timedelta(minutes=30)).isoformat(),
                sample_id=f"xor-{i}",
            )
        )

    # 1) Candado de muestra mínima (< 200): con 120 muestras NO puede promover GBDT
    out_small = train_walk_forward_logistic(
        samples[:120],
        symbol="BTCUSDT",
        timeframe="15m",
        gbdt_min_samples=200,
    )
    assert out_small.winner_kind != "GBDT_D2"

    # 2) Con 240 muestras: GBDT aprende la interacción XOR y vence a Logística L2 en el torneo
    out_full = train_walk_forward_logistic(
        samples,
        symbol="BTCUSDT",
        timeframe="15m",
        gbdt_min_samples=200,
    )
    assert out_full.accepted is True
    assert out_full.winner_kind == "GBDT_D2"
    assert out_full.folds_evaluated == 5
    assert out_full.weights is not None
    assert out_full.weights.model_type == GBDT_MODEL_TYPE
    assert out_full.weights.brier_oos < 0.20
    assert out_full.weights.expectancy_r_oos > 0.5
    assert out_full.weights.model_payload is not None

    # 3) Serialización to_dict -> from_dict idéntica al 1e-9 + inferencia < 50 µs
    gbdt = GBDTDepth2Model.from_dict(out_full.weights.model_payload)
    gbdt_rt = GBDTDepth2Model.from_dict(gbdt.to_dict())
    vec_win = extract_feature_vector(samples[0].features)
    vec_lose = extract_feature_vector(samples[2].features)
    assert gbdt.predict_proba(vec_win) == pytest.approx(gbdt_rt.predict_proba(vec_win), abs=1e-9)
    assert gbdt.predict_proba(vec_win) > 0.70
    assert gbdt.predict_proba(vec_lose) < 0.30

    t_start = time.perf_counter()
    for _ in range(1000):
        gbdt.predict_proba(vec_win)
    avg_us = ((time.perf_counter() - t_start) / 1000.0) * 1_000_000.0
    assert avg_us < 50.0

    # 4) Explicabilidad Saabas identifica taker_imbalance y ema_extension_atr en Top 3 + SQLite round-trip
    saabas = gbdt.explain_prediction(vec_win)
    top_feats = [k for k, _ in sorted(saabas.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]]
    assert "taker_imbalance" in top_feats
    assert "ema_extension_atr" in top_feats

    with SqliteStorageRepository(tmp_path / "gbdt_store.db") as repo:
        repo.save_scorer_weights(out_full.weights)
        repo.flush()
        loaded = repo.load_scorer_weights("BTCUSDT", "15m")
        assert loaded is not None
        assert loaded.model_type == GBDT_MODEL_TYPE
        assert loaded.folds_evaluated == 5
        scorer = BayesianLogisticScorer(weights=loaded)
        sc = scorer.score(samples[0].features)
        assert sc.source == "hybrid_gbdt"
        assert "GBDT" in sc.calibration_origin
        assert sc.probability_tp > 0.60
        assert len(sc.reasons) >= 1
