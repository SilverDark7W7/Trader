"""Pruebas de BrainSyncService (Exportar/Importar .json idempotente) y grupos de criptos AUTO PAR."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from trader.adapters.feeds.opportunity_scanner import build_candidate_pool
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.brain_sync_service import BrainSyncService
from trader.config import UiPreferences, load_ui_preferences, save_ui_preferences
from trader.domain.journal.context import LearnedInsight
from trader.domain.learning.models import ShadowTrade, TradeAutopsy, TuningProposal
from trader.domain.learning.scanner import CRYPTO_ASSET_POOLS, assess_crypto_asset_pools
from trader.domain.models import MarketType, Side, TradeRecord


def test_brain_export_import_merges_deduplicates_and_rebuilds_bayesian_idempotently(tmp_path: Path) -> None:
    """Exportar -> Importar une datos de 2 PCs, deduplica por ID y firma temporal, y recalcula Bayes sin inflar."""
    now = datetime.now(tz=UTC)
    opened_a = now - timedelta(hours=2)
    closed_a = now - timedelta(hours=1, minutes=30)

    db_pc1 = tmp_path / "pc1.db"
    db_pc2 = tmp_path / "pc2.db"
    bundle_path = tmp_path / "brain_export.json"

    with SqliteStorageRepository(db_pc1) as repo1:
        # 1) Operación Paper cerrada + autopsia + Shadow Chartista + Insight + Propuesta
        repo1.save_trade(
            TradeRecord(
                trade_id="pc1-tr-1",
                market=MarketType.CRYPTO,
                symbol="AVAXUSDT",
                timeframe="15m",
                side=Side.BUY,
                origin="paper_signal",
                opened_at=opened_a,
                closed_at=closed_a,
                entry_price=25.0,
                stop_loss=24.5,
                take_profit=26.0,
                exit_price=26.0,
                pnl=1.90,
                r_multiple=1.90,
                strategy_group_id="impulso_rapido",
                regime="trending",
                mtf_aligned=True,
                session="NY",
                estimated_fee_usd=0.10,
            )
        )
        # Operación de Gimnasio NO debe exportarse al cerebro
        repo1.save_trade(
            TradeRecord(
                trade_id="pc1-gym-1",
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="15m",
                side=Side.BUY,
                origin="gym",
                opened_at=opened_a,
                closed_at=closed_a,
                entry_price=95_000.0,
                stop_loss=94_500.0,
                take_profit=96_000.0,
                exit_price=96_000.0,
                pnl=2.0,
                r_multiple=2.0,
            )
        )
        repo1.save_shadow_trade(
            ShadowTrade(
                shadow_id="pc1-sh-1",
                symbol="DOGEUSDT",
                timeframe="15m",
                strategy_group_id="chartist_flag_pennant",
                side=Side.BUY,
                entry_price=0.20,
                stop_loss=0.195,
                take_profit=0.21,
                probability_tp=0.64,
                rejection_reason="cuarentena",
                opened_at=opened_a,
                resolved_at=closed_a,
                hit_level="TP",
                r_multiple=1.85,
                regime="trending",
                session="NY",
                mtf_aligned=True,
            )
        )
        repo1.save_trade_autopsy(
            TradeAutopsy(
                trade_id="pc1-tr-1",
                symbol="AVAXUSDT",
                timeframe="15m",
                strategy_group_id="impulso_rapido",
                origin="paper",
                cause_code="GANANCIA_PLAN",
                summary="Plan respetado",
                severity="info",
                metrics={"r": 1.9},
                created_at=closed_a,
            )
        )
        repo1.save_learned_insights(
            [
                LearnedInsight(
                    symbol="AVAXUSDT",
                    timeframe="15m",
                    strategy_group_id="chartist_double_top_bottom",
                    session="ALL",
                    regime="ALL",
                    verdict="VALIDADO",
                    study_trades=50,
                    oos_trades=30,
                    win_rate_oos=58.0,
                    profit_factor_oos=1.45,
                    expectancy_r_oos=0.31,
                    bayesian_r=0.26,
                    max_dd_oos=4.2,
                    mae_p75_atr=0.9,
                    mfe_p65_atr=2.1,
                    recommended_sl_atr=1.4,
                    recommended_rr=2.0,
                    updated_at=closed_a,
                )
            ]
        )
        repo1.save_tuning_proposal(
            TuningProposal(
                proposal_id="pc1-prop-1",
                symbol="AVAXUSDT",
                timeframe="15m",
                strategy_group_id="impulso_rapido",
                title="Ampliar SL ATR",
                rationale="Mechas frecuentes",
                evidence_count=20,
                suggested_change={"default_sl_atr_mult": 1.75},
                status="PENDING",
                created_at=closed_a,
            )
        )

        sync1 = BrainSyncService(repo1)
        exp = sync1.export_brain(bundle_path)
        assert exp.trades_exported == 1  # gym excluido
        assert exp.shadows_exported == 1
        assert exp.autopsies_exported == 1
        assert exp.insights_exported == 1
        assert exp.proposals_exported == 1

    with SqliteStorageRepository(db_pc2) as repo2:
        # PC 2 ya tiene una operación propia en BTCUSDT 15m + una operación DUPLICADA semánticamente en AVAXUSDT
        repo2.save_trade(
            TradeRecord(
                trade_id="pc2-own-btc",
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="15m",
                side=Side.SELL,
                origin="paper_signal",
                opened_at=now - timedelta(hours=4),
                closed_at=now - timedelta(hours=3),
                entry_price=95_000.0,
                stop_loss=95_500.0,
                take_profit=94_000.0,
                exit_price=94_000.0,
                pnl=1.92,
                r_multiple=1.92,
                strategy_group_id="impulso_rapido",
                regime="trending",
                mtf_aligned=True,
                session="NY",
            )
        )
        # Misma señal AVAXUSDT en el mismo minuto pero distinto trade_id -> debe ser deduplicada!
        repo2.save_trade(
            TradeRecord(
                trade_id="pc2-dup-avax-diff-id",
                market=MarketType.CRYPTO,
                symbol="AVAXUSDT",
                timeframe="15m",
                side=Side.BUY,
                origin="paper_signal",
                opened_at=opened_a + timedelta(seconds=15),
                closed_at=closed_a,
                entry_price=25.0,
                stop_loss=24.5,
                take_profit=26.0,
                exit_price=26.0,
                pnl=1.90,
                r_multiple=1.90,
                strategy_group_id="impulso_rapido",
                regime="trending",
                mtf_aligned=True,
                session="NY",
            )
        )

        sync2 = BrainSyncService(repo2)
        imp1 = sync2.import_brain(bundle_path)
        assert imp1.trades_added == 0
        assert imp1.trades_skipped == 1  # deduplicado por firma semántica!
        assert imp1.shadows_added == 1
        assert imp1.autopsies_added == 1
        assert imp1.insights_merged == 1
        assert imp1.proposals_added == 1
        assert imp1.buckets_rebuilt > 0

        # Verificar que el pool compartido __POOL_CRYPTO__ tiene exactamente 2 wins de impulso_rapido (BTC + AVAX, NO 3!)
        pool_buckets = repo2.list_bayesian_buckets(symbol="__POOL_CRYPTO__", timeframe="15m")
        imp_bucket = [b for b in pool_buckets if b.strategy_group_id == "impulso_rapido"]
        assert len(imp_bucket) == 1
        assert 1.95 <= imp_bucket[0].wins <= 2.0  # Time-Decay exponencial sobre 1.5h (~1.999), nunca 3
        assert imp_bucket[0].losses == 0.0

        # Re-importar el MISMO archivo una 2ª vez -> 100% idempotente, NO infla ningún contador!
        imp2 = sync2.import_brain(bundle_path)
        assert imp2.trades_added == 0
        assert imp2.shadows_added == 0
        pool_buckets_after = repo2.list_bayesian_buckets(symbol="__POOL_CRYPTO__", timeframe="15m")
        imp_bucket_after = [b for b in pool_buckets_after if b.strategy_group_id == "impulso_rapido"]
        assert abs(imp_bucket_after[0].wins - imp_bucket[0].wins) < 1e-6


def test_crypto_asset_pools_assessment_and_scanner_isolation(tmp_path: Path) -> None:
    """Evalúa grupos verde/amarillo/rojo y verifica aislamiento estricto de AUTO PAR entre Grupo A y B."""
    metrics = {
        # Grupo A: movimiento limpio (4.5%) + gran liquidez ($600M) -> VERDE (recomendado)
        "BTCUSDT": (3.2, 4.5, 900_000_000.0),
        "ETHUSDT": (2.8, 4.2, 600_000_000.0),
        "SOLUSDT": (4.0, 5.5, 450_000_000.0),
        "BNBUSDT": (2.1, 3.8, 320_000_000.0),
        # Grupo B: mercado casi muerto (0.4% rango, poca liquidez $8M) -> ROJO (no_recomendado)
        "AVAXUSDT": (0.2, 0.4, 8_000_000.0),
        "ADAUSDT": (0.1, 0.3, 9_000_000.0),
        "DOGEUSDT": (0.3, 0.5, 10_000_000.0),
        "XRPUSDT": (0.2, 0.4, 11_000_000.0),
    }
    assessments = {a.pool_id: a for a in assess_crypto_asset_pools(metrics)}
    assert assessments["group_a"].status == "recomendado"
    assert assessments["group_b"].status == "no_recomendado"
    assert assessments["group_a"].score > assessments["group_b"].score

    # Aislamiento en build_candidate_pool: Grupo A solo contiene pares del Grupo A; Grupo B solo del Grupo B
    pool_a = build_candidate_pool(
        market=MarketType.CRYPTO,
        current_symbol="BTCUSDT",
        asset_pool="group_a",
    )
    pool_b = build_candidate_pool(
        market=MarketType.CRYPTO,
        current_symbol="AVAXUSDT",
        asset_pool="group_b",
    )
    assert set(pool_a) == set(CRYPTO_ASSET_POOLS["group_a"])
    assert set(pool_b) == set(CRYPTO_ASSET_POOLS["group_b"])
    assert set(pool_a).isdisjoint(set(pool_b))

    # Persistencia de auto_asset_pool en config.py
    p_path = tmp_path / "prefs_pool.json"
    save_ui_preferences(UiPreferences(auto_asset_pool="group_b"), p_path)
    loaded = load_ui_preferences(p_path)
    assert loaded.auto_asset_pool == "group_b"


def test_settings_widget_asset_pool_colors_and_brain_buttons_offscreen() -> None:
    """UI offscreen: combo coloreado verde/amarillo/rojo para grupos AUTO PAR + botones cerebro + minSize."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QBrush
    from PySide6.QtWidgets import QApplication

    from trader.adapters.ui.dashboard_window import DashboardWindow
    from trader.adapters.ui.theme import COLOR_GREEN, COLOR_RED
    from trader.adapters.ui.view_model import MarketViewModel

    app = QApplication.instance() or QApplication([])
    assert app is not None

    vm = MarketViewModel("BTCUSDT", "15m")
    dash = DashboardWindow(vm, ["BTCUSDT", "AVAXUSDT"], ["5m", "15m"])
    sw = dash._settings_widget

    metrics = {
        "BTCUSDT": (3.0, 4.5, 800_000_000.0),
        "ETHUSDT": (2.5, 4.0, 600_000_000.0),
        "SOLUSDT": (3.5, 5.0, 400_000_000.0),
        "BNBUSDT": (2.0, 3.5, 300_000_000.0),
        "AVAXUSDT": (0.1, 0.3, 5_000_000.0),
        "ADAUSDT": (0.1, 0.3, 5_000_000.0),
        "DOGEUSDT": (0.2, 0.4, 5_000_000.0),
        "XRPUSDT": (0.1, 0.3, 5_000_000.0),
    }
    assessments = assess_crypto_asset_pools(metrics)
    sw.apply_asset_pool_assessments(assessments)

    idx_a = sw._cmb_auto_asset_pool.findData("group_a")
    idx_b = sw._cmb_auto_asset_pool.findData("group_b")
    assert idx_a >= 0 and idx_b >= 0
    fg_a = sw._cmb_auto_asset_pool.itemData(idx_a, Qt.ItemDataRole.ForegroundRole)
    fg_b = sw._cmb_auto_asset_pool.itemData(idx_b, Qt.ItemDataRole.ForegroundRole)
    assert isinstance(fg_a, QBrush) and fg_a.color().name().lower() == COLOR_GREEN.lower()
    assert isinstance(fg_b, QBrush) and fg_b.color().name().lower() == COLOR_RED.lower()
    assert "Recomendado" in sw._cmb_auto_asset_pool.itemText(idx_a)
    assert "Poco favorable" in sw._cmb_auto_asset_pool.itemText(idx_b)

    sw._cmb_auto_asset_pool.setCurrentIndex(idx_b)
    assert sw.current_preferences().auto_asset_pool == "group_b"

    dash.apply_preferences(UiPreferences(font_size=22))
    ms = dash.minimumSizeHint()
    assert ms.width() <= 1150 and ms.height() <= 600
    dash.close()


def test_autopilot_blocks_counter_mtf_in_trending_and_brain_ignores_extreme_outliers(tmp_path: Path) -> None:
    """Bloqueo CONTRA MTF en TRENDING envía a Sombra, y BrainSyncService ignora outliers |R| > 10."""
    from trader.domain.learning.autopilot import evaluate_autopilot_entry
    from trader.domain.learning.models import AutoPilotConfig, SignalScore

    score_ok = SignalScore(
        probability_tp=0.65,
        expected_r=0.45,
        confidence="Calibrado",
        reasons=(),
        suggested_action="OPERAR",
        risk_multiplier=1.0,
        source="bayesian",
        sample_size=25,
    )
    cfg = AutoPilotConfig(block_counter_mtf_trending=True)
    # 1) TRENDING + mtf_aligned=False -> bloqueado con skip_category='mtf'
    dec_block = evaluate_autopilot_entry(
        score=score_ok,
        stop_loss=99.0,
        take_profit=102.0,
        config=cfg,
        entry_price=100.0,
        market=MarketType.CRYPTO,
        side_label="BUY",
        symbol="AVAXUSDT",
        timeframe="15m",
        regime="trending",
        mtf_aligned=False,
    )
    assert dec_block.allow_entry is False
    assert dec_block.action == "SEND_TO_SHADOW"
    assert dec_block.skip_category == "mtf"

    # 2) TRENDING + mtf_aligned=True -> permitido
    dec_ok = evaluate_autopilot_entry(
        score=score_ok,
        stop_loss=99.0,
        take_profit=102.0,
        config=cfg,
        entry_price=100.0,
        market=MarketType.CRYPTO,
        side_label="SELL",
        symbol="AVAXUSDT",
        timeframe="15m",
        regime="trending",
        mtf_aligned=True,
    )
    assert dec_ok.allow_entry is True
    assert dec_ok.action == "EXECUTE_PAPER"

    # 3) Outlier extremo (-199.99R) ignorado al exportar y reconstruir bayesian_stats
    now = datetime.now(tz=UTC)
    db_p = tmp_path / "outlier.db"
    out_j = tmp_path / "clean.json"
    with SqliteStorageRepository(db_p) as repo:
        repo.save_trade(
            TradeRecord(
                trade_id="glitch-outlier",
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="15m",
                side=Side.BUY,
                origin="hotkey",
                opened_at=now - timedelta(hours=2),
                closed_at=now - timedelta(hours=1),
                entry_price=50_000.0,
                stop_loss=49_999.9,
                take_profit=50_100.0,
                exit_price=48_000.0,
                pnl=-19_999.56,
                r_multiple=-199.996,
                strategy_group_id="impulso_rapido",
                regime="trending",
                session="NY",
            )
        )
        sync = BrainSyncService(repo)
        exp = sync.export_brain(out_j)
        assert exp.trades_exported == 0
        assert sync.rebuild_bayesian_stats_from_history() == 0


def test_overlapping_shadows_collapse_in_pool_trainer_and_live_learning(tmp_path: Path) -> None:
    """Señales solapadas del mismo (símbolo, TF, lado) NO inflan el pool compartido ni el Walk-Forward."""
    from trader.adapters.ml.scorer import BayesianLogisticScorer
    from trader.adapters.ml.trainer import SpawnTrainerRunner
    from trader.application.learning_service import LearningService
    from trader.domain.events import ShadowTradeResolved
    from trader.domain.learning.overlap import summarize_shadow_events

    db_path = tmp_path / "overlap_audit.db"
    t0 = datetime(2026, 12, 31, 1, 44, 59, tzinfo=UTC)
    t_close = datetime(2026, 12, 31, 14, 59, 59, tzinfo=UTC)

    # 5 sombras solapadas del mismo movimiento bajista en AVAXUSDT 15m SELL
    avax_cluster = [
        ShadowTrade(
            shadow_id="ov-avax-1",
            symbol="AVAXUSDT",
            timeframe="15m",
            strategy_group_id="chartist_engulfing",
            side=Side.SELL,
            entry_price=5.77,
            stop_loss=5.85,
            take_profit=5.61,
            probability_tp=0.55,
            rejection_reason="cuarentena",
            opened_at=t0,
            resolved_at=t_close,
            hit_level="TP",
            r_multiple=1.90,
            regime="trending",
            session="ASIA",
            mtf_aligned=True,
        ),
        ShadowTrade(
            shadow_id="ov-avax-2",
            symbol="AVAXUSDT",
            timeframe="15m",
            strategy_group_id="chartist_inside_breakout",
            side=Side.SELL,
            entry_price=5.77,
            stop_loss=5.85,
            take_profit=5.61,
            probability_tp=0.55,
            rejection_reason="cuarentena",
            opened_at=t0,
            resolved_at=t_close,
            hit_level="TP",
            r_multiple=1.90,
            regime="trending",
            session="ASIA",
            mtf_aligned=True,
        ),
        ShadowTrade(
            shadow_id="ov-avax-3",
            symbol="AVAXUSDT",
            timeframe="15m",
            strategy_group_id="chartist_morning_evening_star",
            side=Side.SELL,
            entry_price=5.77,
            stop_loss=5.85,
            take_profit=5.61,
            probability_tp=0.55,
            rejection_reason="cuarentena",
            opened_at=t0,
            resolved_at=t_close,
            hit_level="TP",
            r_multiple=1.90,
            regime="trending",
            session="ASIA",
            mtf_aligned=True,
        ),
        ShadowTrade(
            shadow_id="ov-avax-4",
            symbol="AVAXUSDT",
            timeframe="15m",
            strategy_group_id="chartist_engulfing",  # mismo patrón repetido dentro del mismo movimiento
            side=Side.SELL,
            entry_price=5.75,
            stop_loss=5.83,
            take_profit=5.59,
            probability_tp=0.55,
            rejection_reason="cuarentena",
            opened_at=t0 + timedelta(minutes=90),
            resolved_at=t_close,
            hit_level="TP",
            r_multiple=1.86,
            regime="trending",
            session="ASIA",
            mtf_aligned=True,
        ),
        ShadowTrade(
            shadow_id="ov-avax-5",
            symbol="AVAXUSDT",
            timeframe="15m",
            strategy_group_id="chartist_triangle_breakout",
            side=Side.SELL,
            entry_price=5.75,
            stop_loss=5.83,
            take_profit=5.59,
            probability_tp=0.55,
            rejection_reason="cuarentena",
            opened_at=t0 + timedelta(minutes=90),
            resolved_at=t_close,
            hit_level="TP",
            r_multiple=1.89,
            regime="trending",
            session="ASIA",
            mtf_aligned=True,
        ),
    ]

    summary = summarize_shadow_events(avax_cluster)
    assert summary.raw_count == 5
    assert summary.event_count == 1
    assert summary.wins == 1
    assert summary.total_r == 1.90

    with SqliteStorageRepository(db_path) as repo:
        for sh in avax_cluster:
            repo.save_shadow_trade(sh)
        # Añadir 16 sombras independientes en otra moneda (total crudo = 21 >= 20, pero físico = 1 + 16 = 17 < 20)
        for i in range(16):
            o_dt = t0 + timedelta(days=1, hours=i * 2)
            r_dt = o_dt + timedelta(minutes=30)
            repo.save_shadow_trade(
                ShadowTrade(
                    shadow_id=f"ind-btc-{i}",
                    symbol="BTCUSDT",
                    timeframe="15m",
                    strategy_group_id="chartist_pinbar",
                    side=Side.SELL,
                    entry_price=50_000.0,
                    stop_loss=50_200.0,
                    take_profit=49_600.0,
                    probability_tp=0.55,
                    rejection_reason="cuarentena",
                    opened_at=o_dt,
                    resolved_at=r_dt,
                    hit_level="TP" if i % 2 == 0 else "SL",
                    r_multiple=1.80 if i % 2 == 0 else -1.15,
                    regime="trending",
                    session="NY",
                    mtf_aligned=True,
                )
            )
        repo.flush()

        # 1) BrainSyncService reconstruye pool compartido con 17 eventos físicos (NO 21)
        #    y por patrón en AVAXUSDT guarda 4 patrones distintos (engulfing colapsado de 2 -> 1)
        sync = BrainSyncService(repo)
        sync.rebuild_bayesian_stats_from_history()
        repo.flush()

        pool_buckets = repo.list_bayesian_buckets(symbol="__POOL_CRYPTO__", timeframe="15m")
        pool_total = sum(b.total for b in pool_buckets)
        assert 16.5 <= pool_total <= 17.0  # 17 eventos físicos con Time-Decay (jamás 21)

        avax_buckets = repo.list_bayesian_buckets(symbol="AVAXUSDT", timeframe="15m")
        avax_eng = [b for b in avax_buckets if b.strategy_group_id == "chartist_engulfing"]
        assert len(avax_eng) == 1
        assert 0.90 <= avax_eng[0].total <= 1.0  # 2 fires del mismo patrón en el mismo movimiento -> 1
        assert 3.60 <= sum(b.total for b in avax_buckets) <= 4.0  # 4 patrones distintos evaluados 1 vez cada uno

        # 2) Entrenador Walk-Forward colapsa el bloque AVAX (5 -> 1): solo 17 muestras < 20 -> RECHAZA
        runner = SpawnTrainerRunner()
        outcome = runner.run_sync(
            db_path=db_path,
            symbol="BTCUSDT",
            timeframe="15m",
            min_total_samples=20,
            min_oos_samples=6,
            timeout_s=20.0,
            market=MarketType.CRYPTO,
        )
        assert outcome.accepted is False
        assert "17/20" in outcome.reason

    # 3) En vivo (ShadowTradeResolved): LearningService usa update_bayesian_observation sin inflar el pool
    db_live = tmp_path / "live_overlap.db"
    with SqliteStorageRepository(db_live) as repo_live:
        scorer = BayesianLogisticScorer(min_samples_calibrated=15)
        learning = LearningService(repo=repo_live, scorer=scorer, db_path=db_live, market=MarketType.CRYPTO)
        for sh in avax_cluster[:3]:  # 3 patrones distintos en la misma vela
            repo_live.save_shadow_trade(sh)
            repo_live.flush()
            learning.handle(ShadowTradeResolved(shadow_trade=sh))
        repo_live.flush()

        live_pool = repo_live.list_bayesian_buckets(symbol="__POOL_CRYPTO__", timeframe="15m")
        assert sum(b.total for b in live_pool) == 1.0
        live_pair = repo_live.list_bayesian_buckets(symbol="AVAXUSDT", timeframe="15m")
        assert sum(b.total for b in live_pair) == 3.0


def test_shadow_only_and_contra_mtf_do_not_poison_market_pool(tmp_path: Path) -> None:
    """Sombras SHADOW_ONLY y CONTRA MTF actualizan su patrón pero NO contaminan __POOL_CRYPTO__."""
    from trader.adapters.ml.scorer import BayesianLogisticScorer
    from trader.application.learning_service import LearningService
    from trader.domain.events import ShadowTradeResolved
    from trader.domain.learning.overlap import shadow_qualifies_for_market_pool

    assert shadow_qualifies_for_market_pool("[Auxiliar Chartista] SHADOW_ONLY: Pin Bar") is False
    assert shadow_qualifies_for_market_pool("AUTO MTF · BTCUSDT 15m: SELL bloqueada por ir CONTRA MTF") is False
    assert shadow_qualifies_for_market_pool("cupo global 2/2 posiciones abiertas") is True

    t0 = datetime(2027, 1, 1, 10, 0, tzinfo=UTC)
    shadows = [
        ShadowTrade(
            shadow_id="sh-quarantine-loss",
            symbol="ADAUSDT",
            timeframe="15m",
            strategy_group_id="chartist_pinbar",
            side=Side.SELL,
            entry_price=0.125,
            stop_loss=0.126,
            take_profit=0.123,
            probability_tp=0.42,
            rejection_reason="[Auxiliar Chartista] SHADOW_ONLY: Pin Bar bajista.",
            opened_at=t0,
            resolved_at=t0 + timedelta(minutes=30),
            hit_level="SL",
            r_multiple=-1.15,
            regime="trending",
            session="NY",
            mtf_aligned=True,
        ),
        ShadowTrade(
            shadow_id="sh-contra-mtf-loss",
            symbol="BTCUSDT",
            timeframe="15m",
            strategy_group_id="chartist_inside_breakout",
            side=Side.SELL,
            entry_price=50_000.0,
            stop_loss=50_300.0,
            take_profit=49_400.0,
            probability_tp=0.45,
            rejection_reason="[Auxiliar Chartista] BTCUSDT 15m: SELL bloqueada por ir CONTRA MTF en régimen TRENDING",
            opened_at=t0 + timedelta(hours=2),
            resolved_at=t0 + timedelta(hours=3),
            hit_level="SL",
            r_multiple=-1.18,
            regime="trending",
            session="NY",
            mtf_aligned=False,
        ),
        ShadowTrade(
            shadow_id="sh-clean-cap-win",
            symbol="ETHUSDT",
            timeframe="15m",
            strategy_group_id="chartist_flag_pennant",
            side=Side.BUY,
            entry_price=1600.0,
            stop_loss=1585.0,
            take_profit=1630.0,
            probability_tp=0.50,
            rejection_reason="[Auxiliar Chartista] cupo global 2/2 posiciones abiertas",
            opened_at=t0 + timedelta(hours=4),
            resolved_at=t0 + timedelta(hours=5),
            hit_level="TP",
            r_multiple=1.88,
            regime="trending",
            session="NY",
            mtf_aligned=True,
        ),
    ]

    # 1) Rebuild vía BrainSyncService
    db_path = tmp_path / "pool_isolation.db"
    with SqliteStorageRepository(db_path) as repo:
        for sh in shadows:
            repo.save_shadow_trade(sh)
        repo.flush()
        BrainSyncService(repo).rebuild_bayesian_stats_from_history()
        repo.flush()

        # Pool solo recibe la sombra limpia (ETHUSDT flag_pennant win), NO las 2 pérdidas basura
        pool_b = repo.list_bayesian_buckets(symbol="__POOL_CRYPTO__", timeframe="15m")
        assert len(pool_b) == 1
        assert pool_b[0].strategy_group_id == "chartist_flag_pennant"
        assert pool_b[0].wins > 0.9 and pool_b[0].losses == 0.0

        # Pero cada patrón individual SÍ conserva su pérdida real para cuarentena
        ada_b = repo.list_bayesian_buckets(symbol="ADAUSDT", timeframe="15m")
        assert len(ada_b) == 1 and ada_b[0].losses > 0.9

    # 2) En vivo (ShadowTradeResolved)
    db_live = tmp_path / "pool_isolation_live.db"
    with SqliteStorageRepository(db_live) as repo_live:
        scorer = BayesianLogisticScorer(min_samples_calibrated=15)
        learning = LearningService(repo=repo_live, scorer=scorer, db_path=db_live, market=MarketType.CRYPTO)
        for sh in shadows:
            repo_live.save_shadow_trade(sh)
            repo_live.flush()
            learning.handle(ShadowTradeResolved(shadow_trade=sh))
        repo_live.flush()

        pool_live = repo_live.list_bayesian_buckets(symbol="__POOL_CRYPTO__", timeframe="15m")
        assert len(pool_live) == 1
        assert pool_live[0].strategy_group_id == "chartist_flag_pennant"
        assert pool_live[0].wins == 1.0 and pool_live[0].losses == 0.0


def test_autopilot_default_min_probability_coherent_with_2r_targets() -> None:
    """Con TP=2.0R el default 40% deja ejecutar ventaja neta real (43%, +0.30R) y bloquea 1.0R negativo."""
    from trader.domain.learning.autopilot import evaluate_autopilot_entry
    from trader.domain.learning.models import AutoPilotConfig, SignalScore

    prefs = UiPreferences()
    cfg = AutoPilotConfig()
    assert prefs.auto_min_probability == 0.40
    assert cfg.min_probability == 0.40

    # Con 2.0R: P=43% -> E[R] bruto = 0.43*2 - 0.57 = +0.29R (neto ~+0.17R > 0) -> EJECUTA
    score_2r = SignalScore(
        probability_tp=0.43,
        expected_r=0.29,
        confidence="Calibrado",
        reasons=(),
        suggested_action="OPERAR",
        risk_multiplier=1.0,
        source="bayesian",
        sample_size=25,
    )
    dec_ok = evaluate_autopilot_entry(
        score=score_2r,
        stop_loss=99.0,
        take_profit=102.0,
        config=cfg,
        entry_price=100.0,
        market=MarketType.CRYPTO,
        side_label="BUY",
        symbol="BTCUSDT",
        timeframe="15m",
        regime="trending",
        mtf_aligned=True,
    )
    assert dec_ok.allow_entry is True
    assert dec_ok.action == "EXECUTE_PAPER"

    # Con 1.0R: P=43% -> E[R] bruto = -0.14R <= 0 -> BLOQUEA aunque supere 40%
    score_1r = SignalScore(
        probability_tp=0.43,
        expected_r=-0.14,
        confidence="Calibrado",
        reasons=(),
        suggested_action="SALTAR",
        risk_multiplier=0.5,
        source="bayesian",
        sample_size=25,
    )
    dec_bad = evaluate_autopilot_entry(
        score=score_1r,
        stop_loss=99.0,
        take_profit=101.0,
        config=cfg,
        entry_price=100.0,
        market=MarketType.CRYPTO,
        side_label="BUY",
        symbol="BTCUSDT",
        timeframe="15m",
        regime="trending",
        mtf_aligned=True,
    )
    assert dec_bad.allow_entry is False
    assert dec_bad.action == "SEND_TO_SHADOW"


