"""Pruebas unitarias e integración de Fase 4: Membrana Adaptativa, Autopsia, Sombra, Drift y AutoPilot."""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from trader.adapters.ml.scorer import BayesianLogisticScorer
from trader.adapters.ml.trainer import SpawnTrainerRunner, train_walk_forward_logistic
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.autopilot_service import AutoPilotService
from trader.application.journal_service import JournalService
from trader.application.learning_service import LearningService
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.application.shadow_tracker import ShadowTracker
from trader.config import load_settings
from trader.domain.events import (
    CandleUpdated,
    DriftStatusUpdated,
    SignalConfirmed,
    StrategyContextUpdated,
)
from trader.domain.learning.autopsy import diagnose_trade
from trader.domain.learning.drift import evaluate_drift
from trader.domain.learning.models import (
    AutoPilotConfig,
    ModelWeights,
    SignalFeatures,
    TrainingSample,
)
from trader.domain.learning.proposals import generate_tuning_proposals
from trader.domain.models import (
    Candle,
    MarketType,
    Side,
    SignalSnapshot,
    SignalStage,
    TradeRecord,
)
from trader.domain.strategies.recommender import GroupMetadata


def _make_closed_trade(
    idx: int,
    *,
    symbol: str = "BTCUSDT",
    timeframe: str = "15m",
    side: Side = Side.BUY,
    origin: str = "paper_signal",
    entry: float = 50_000.0,
    sl: float = 49_700.0,
    tp: float = 50_600.0,
    r_mult: float = -1.0,
    mae_r: float = 1.0,
    mfe_r: float = 0.2,
    mae_atr: float = 1.1,
    mfe_atr: float = 0.2,
    atr: float = 200.0,
    adx: float = 26.0,
    regime: str = "trending",
    mtf_aligned: bool | None = True,
    session: str = "NY",
    group_id: str = "impulso_rapido",
) -> TradeRecord:
    t0 = datetime(2026, 12, 1, 14, 0, tzinfo=UTC) + timedelta(hours=idx)
    return TradeRecord(
        trade_id=f"tr_{idx:03d}",
        market=MarketType.CRYPTO,
        symbol=symbol,
        timeframe=timeframe,
        side=side,
        origin=origin,
        opened_at=t0,
        closed_at=t0 + timedelta(minutes=30),
        entry_price=entry,
        stop_loss=sl,
        take_profit=tp,
        exit_price=tp if r_mult > 0 else sl,
        pnl=100.0 * r_mult,
        r_multiple=r_mult,
        indicators_snapshot={"atr": atr, "adx": adx, "volume_ratio": 1.6},
        strategy_group_id=group_id,
        regime=regime,
        adx=adx,
        atr_pct=(atr / entry) * 100.0,
        mtf_trend="alcista",
        mtf_aligned=mtf_aligned,
        session=session,
        hour_utc=t0.hour,
        has_real_volume=True,
        mae_atr=mae_atr,
        mfe_atr=mfe_atr,
        mae_r=mae_r,
        mfe_r=mfe_r,
    )


def test_autopsy_diagnoses_all_structural_causes() -> None:
    # 1) BARRIDA_MECHA: SL ajustado (<0.85 ATR) con rebote/mecha
    t_mecha = _make_closed_trade(1, entry=50_000.0, sl=49_860.0, atr=200.0, r_mult=-1.0, mfe_r=0.7, mae_atr=0.75)
    assert diagnose_trade(t_mecha).cause_code == "BARRIDA_MECHA"

    # 2) CONTRA_MTF: SL normal pero contra temporalidad mayor
    t_mtf = _make_closed_trade(2, entry=50_000.0, sl=49_600.0, atr=200.0, r_mult=-1.0, mtf_aligned=False, mfe_r=0.35)
    assert diagnose_trade(t_mtf).cause_code == "CONTRA_MTF"

    # 3) REGIMEN_INADECUADO: Playbook tendencial en RANGING
    t_reg = _make_closed_trade(3, entry=50_000.0, sl=49_600.0, atr=200.0, r_mult=-1.0, regime="ranging", group_id="impulso_rapido")
    assert diagnose_trade(t_reg).cause_code == "REGIMEN_INADECUADO"

    # 4) SESION_DEBIL: pérdida en sesión con historial negativo validado
    t_sess = _make_closed_trade(4, entry=50_000.0, sl=49_600.0, atr=200.0, r_mult=-1.0, session="ASIA", mfe_r=0.4)
    assert diagnose_trade(t_sess, session_expectancy_r=-0.25, session_samples=15).cause_code == "SESION_DEBIL"

    # 5) FALSA_RUPTURA: nunca tomó impulso (MFE < 0.25R)
    t_fake = _make_closed_trade(5, entry=50_000.0, sl=49_600.0, atr=200.0, r_mult=-1.0, mfe_r=0.10)
    assert diagnose_trade(t_fake).cause_code == "FALSA_RUPTURA"

    # 6) PERDIDA_NORMAL: pérdida dentro de varianza normal
    t_norm = _make_closed_trade(6, entry=50_000.0, sl=49_600.0, atr=200.0, r_mult=-1.0, mfe_r=0.60)
    assert diagnose_trade(t_norm).cause_code == "PERDIDA_NORMAL"

    # 7) GANANCIA_PLAN: ganadora
    t_win = _make_closed_trade(7, r_mult=2.0, mfe_r=2.1, mae_r=0.3)
    assert diagnose_trade(t_win).cause_code == "GANANCIA_PLAN"


def test_bayesian_logistic_scorer_warmup_o1_update_reasons_and_speed() -> None:
    scorer = BayesianLogisticScorer(min_samples_calibrated=15)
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
        adx=29.0,
        atr=200.0,
        atr_pct=0.40,
        mtf_aligned=True,
        session="NY",
        relative_volume=1.9,
        has_real_volume=True,
        rr_ratio=2.0,
    )

    # 1) Con muestra insuficiente -> Warmup sin bloquear
    s0 = scorer.score(feat)
    assert s0.source == "warmup"
    assert s0.suggested_action == "WARMUP"
    assert len(s0.reasons) >= 1

    # 2) Alimentar 20 observaciones en O(1) con 80% acierto en contexto bueno
    for i in range(20):
        scorer.update_bayesian_observation(
            symbol="BTCUSDT",
            timeframe="15m",
            strategy_group_id="impulso_rapido",
            regime="trending",
            mtf_aligned=True,
            session="NY",
            r_multiple=2.0 if i % 5 != 0 else -1.0,
        )

    t_start = time.perf_counter()
    for _ in range(200):
        s_cal = scorer.score(feat)
    avg_us = ((time.perf_counter() - t_start) / 200.0) * 1_000_000.0

    assert avg_us < 1_000.0, f"Inferencia demasiado lenta: {avg_us:.1f} µs"
    assert s_cal.source == "bayesian"
    assert s_cal.confidence == "Calibrado"
    assert s_cal.probability_tp > 0.60
    assert s_cal.expected_r > 0.50
    assert 1 <= len(s_cal.reasons) <= 3
    assert any(r.direction == "+" for r in s_cal.reasons)


def test_walk_forward_trainer_accepts_improvement_rejects_degradation_and_runs_in_spawn(
    tmp_path: Path,
) -> None:
    # Construir 40 muestras sintéticas claramente separables (mtf_aligned + adx alto + NY -> gana)
    samples: list[TrainingSample] = []
    t0 = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)
    for i in range(40):
        good = (i % 2 == 0)
        feat = SignalFeatures(
            symbol="BTCUSDT",
            timeframe="15m",
            market=MarketType.CRYPTO,
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=50_000.0,
            stop_loss=49_700.0,
            take_profit=50_600.0,
            regime="trending" if good else "ranging",
            adx=32.0 if good else 13.0,
            atr=200.0,
            atr_pct=0.40,
            mtf_aligned=True if good else False,
            session="NY" if good else "ASIA",
            relative_volume=2.1 if good else 0.8,
            rr_ratio=2.0,
        )
        samples.append(
            TrainingSample(
                timestamp_iso=(t0 + timedelta(hours=i)).isoformat(),
                features=feat,
                won_tp=1 if good else 0,
                r_multiple=2.0 if good else -1.0,
            )
        )

    out1 = train_walk_forward_logistic(samples, symbol="BTCUSDT", timeframe="15m")
    assert out1.accepted is True
    assert out1.weights is not None
    assert out1.weights.brier_oos < 0.15
    assert out1.weights.expectancy_r_oos > 1.0

    # Si entrenamos con etiquetas invertidas frente a un modelo anterior perfecto en OOS, debe RECHAZAR
    noisy_train = [
        TrainingSample(
            timestamp_iso=s.timestamp_iso,
            features=s.features,
            won_tp=(1 - s.won_tp) if idx < 28 else s.won_tp,
            r_multiple=(-1.0 if s.won_tp else 2.0) if idx < 28 else s.r_multiple,
        )
        for idx, s in enumerate(samples)
    ]
    out_rej = train_walk_forward_logistic(
        noisy_train,
        symbol="BTCUSDT",
        timeframe="15m",
        previous_weights=out1.weights,
    )
    assert out_rej.accepted is False
    assert out_rej.weights == out1.weights

    # Prueba real de subproceso spawn leyendo SQLite en mode=ro (0 llamadas a red)
    db_path = tmp_path / "phase4_train.db"
    with SqliteStorageRepository(db_path) as repo:
        for i in range(30):
            good = (i % 2 == 0)
            repo.save_trade(
                _make_closed_trade(
                    i,
                    r_mult=2.0 if good else -1.0,
                    regime="trending" if good else "ranging",
                    adx=31.0 if good else 12.0,
                    mtf_aligned=True if good else False,
                    session="NY" if good else "ASIA",
                )
            )
        repo.flush()

        runner = SpawnTrainerRunner()
        outcome = runner.run_sync(db_path=db_path, symbol="BTCUSDT", timeframe="15m", min_total_samples=20)
        assert outcome.accepted is True
        assert outcome.weights is not None
        assert outcome.weights.oos_samples >= 6
        repo.save_scorer_weights(outcome.weights)
        loaded = repo.load_scorer_weights("BTCUSDT", "15m")
        assert loaded is not None and loaded.version == 1


def test_shadow_tracker_and_drift_detection(tmp_path: Path) -> None:
    resolved_events: list[object] = []
    with SqliteStorageRepository(tmp_path / "shadow.db") as repo:
        tracker = ShadowTracker(repo=repo, publish=resolved_events.append)
        tracker.record_rejected(
            symbol="BTCUSDT",
            timeframe="15m",
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=50_000.0,
            stop_loss=49_800.0,
            take_profit=50_400.0,
            probability_tp=0.42,
            rejection_reason="Debajo de umbral",
        )
        assert tracker.open_count("BTCUSDT") == 1

        # Vela que toca TP en Modo Sombra -> se resuelve como +2.0R
        c_tp = Candle(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="15m",
            open_time_ms=1_700_000_000_000,
            close_time_ms=1_700_000_899_999,
            open=50_050.0,
            high=50_450.0,
            low=49_950.0,
            close=50_380.0,
            volume=100.0,
            is_closed=True,
        )
        tracker.handle(CandleUpdated(candle=c_tp, received_at_ms=1_700_000_900_000))
        assert tracker.open_count("BTCUSDT") == 0
        assert len(resolved_events) == 1
        saved = repo.list_shadow_trades(symbol="BTCUSDT", timeframe="15m", resolved_only=True)
        assert len(saved) == 1
        assert saved[0].hit_level == "TP"
        assert saved[0].r_multiple == 2.0

    # Drift detection: cuando las operaciones aceptadas rinden peor que las filtradas en Sombra
    drift = evaluate_drift(
        adaptive_rs=[-1.0] * 14 + [1.5] * 6,  # promedio -0.25R
        shadow_rs=[2.0] * 10,                # las rechazadas ganaban +2.0R
        min_samples=20,
    )
    assert drift.state == "DRIFT_DETECTED"


def test_autopilot_hysteresis_forex_protection_paper_only_and_safety_brakes(tmp_path: Path) -> None:
    settings = load_settings()
    metas = tuple(
        GroupMetadata(
            id=g.id,
            name=g.name,
            tier=g.tier,
            target_regimes=g.target_regimes,
            ideal_markets=g.ideal_markets,
            min_timeframe=g.min_timeframe,
            ideal_timeframes=g.ideal_timeframes,
            requires_real_volume=g.requires_real_volume,
            volume_fallback_for_forex=g.volume_fallback_for_forex,
        )
        for g in settings.strategies.groups
    )

    with SqliteStorageRepository(tmp_path / "auto.db") as repo:
        events: list[object] = []
        switched_groups: list[str] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=10_000.0, risk_per_trade_pct=1.0),
            market=MarketType.FOREX,
            publish=events.append,
        )
        paper.enabled = False
        scorer = BayesianLogisticScorer(min_samples_calibrated=15)
        learning = LearningService(
            repo=repo,
            scorer=scorer,
            db_path=tmp_path / "auto.db",
            publish=events.append,
            market=MarketType.FOREX,
        )
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            groups_metadata=metas,
            config=AutoPilotConfig(
                min_probability=0.55,
                max_consecutive_losses=3,
                allow_playbook_switch=True,
                hysteresis_candles=3,
            ),
            publish=events.append,
            on_switch_group=switched_groups.append,
        )

        # Apagado por defecto
        assert not auto.enabled
        # Encender Auto activa Paper Trading automáticamente
        auto.set_enabled(True)
        assert auto.enabled
        assert paper.enabled
        assert paper.delegated_to_autopilot

        # Histéresis de 3 velas cerradas en RANGING (en Forex: jamás elige VWAP, elige cazador_rangos)
        def _ctx(regime: str, gid: str = "impulso_rapido", closed: bool = True) -> StrategyContextUpdated:
            return StrategyContextUpdated(
                symbol="EURUSD",
                timeframe="15m",
                group_id=gid,
                regime=regime,
                regime_reason=regime,
                mtf_timeframe="4h",
                mtf_direction="alcista",
                mtf_aligned=True,
                recommendation_status="cautela",
                recommendation_reason="",
                recommended_group_id="cazador_rangos",
                mentor_message="",
                is_candle_closed=closed,
            )

        # Velas intravela (is_candle_closed=False) NO cuentan para histéresis
        auto.handle(_ctx("ranging", closed=False))
        auto.handle(_ctx("ranging", closed=True))
        auto.handle(_ctx("ranging", closed=True))
        assert switched_groups == []  # solo 2 velas cerradas -> aún no cambia
        auto.handle(_ctx("ranging", closed=True))
        assert len(switched_groups) == 1
        assert switched_groups[0] == "cazador_rangos"
        assert switched_groups[0] != "flujo_intradia_vwap"

        # Señal 4/4 en Warmup abre SOLO en PaperTrader (origin='paper_signal') sin cambiar TF
        sig = SignalSnapshot(
            symbol="EURUSD",
            timeframe="15m",
            stage=SignalStage.CONFIRMED,
            side=Side.BUY,
            confluences=4,
            max_confluences=4,
            price=1.0800,
            timestamp_ms=1_700_000_000_000,
            indicators={"atr": 0.0010, "adx": 16.0, "stop_suggest": 1.0785, "target_suggest": 1.0830},
        )
        auto.handle(SignalConfirmed(signal=sig))
        assert "EURUSD" in paper.open_positions
        assert paper.open_positions["EURUSD"].origin == "paper_signal"
        assert paper.open_positions["EURUSD"].timeframe == "15m"

        # Mientras hay operación abierta, JAMÁS cambia de Playbook aunque pasen 3 velas en TRENDING
        switched_groups.clear()
        for _ in range(4):
            auto.handle(_ctx("trending", gid="cazador_rangos", closed=True))
        assert switched_groups == []

        # Cerrar 3 pérdidas seguidas en Paper -> dispara freno automático
        for i in range(3):
            if "EURUSD" not in paper.open_positions:
                paper.open_autopilot_trade(
                    symbol="EURUSD",
                    timeframe="15m",
                    side=Side.BUY,
                    entry_price=1.0800,
                    stop_loss=1.0785,
                    take_profit=1.0830,
                )
            closed = paper.close_position("EURUSD", 1.0785)
            assert closed is not None
            # Propagar el último PaperTradeClosed al AutoPilot
            auto.handle(events[-1])
        assert not auto.enabled
        assert auto.braked
        assert "3 pérdidas seguidas" in auto.brake_reason

        # Reactivar y probar freno por DRIFT_DETECTED
        auto.set_enabled(True)
        assert auto.enabled and not auto.braked
        drift_bad = evaluate_drift(adaptive_rs=[-1.0] * 20, shadow_rs=[2.0] * 8)
        assert drift_bad.state == "DRIFT_DETECTED"
        auto.handle(DriftStatusUpdated(symbol="EURUSD", timeframe="15m", drift=drift_bad))
        assert not auto.enabled
        assert auto.braked
        assert "Drift" in auto.brake_reason


def test_supervised_proposals_do_not_mutate_yaml_files(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    settings_yaml = root / "config" / "settings.yaml"
    strategies_yaml = root / "config" / "strategies.yaml"
    h_settings_before = hashlib.sha256(settings_yaml.read_bytes()).hexdigest()
    h_strategies_before = hashlib.sha256(strategies_yaml.read_bytes()).hexdigest()

    autopsies = [
        diagnose_trade(
            _make_closed_trade(
                i,
                entry=50_000.0,
                sl=49_860.0 if i < 10 else 49_600.0,
                atr=200.0,
                r_mult=-1.0 if i < 12 else 2.0,
                mfe_r=0.7 if i < 10 else 2.0,
                mae_atr=0.8,
            )
        )
        for i in range(18)
    ]
    props = generate_tuning_proposals(autopsies, symbol="BTCUSDT", timeframe="15m")
    assert any("sl_atr" in p.proposal_id for p in props)

    with SqliteStorageRepository(tmp_path / "props.db") as repo:
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "props.db")
        for p in props:
            repo.save_tuning_proposal(p)
        pending = learning.list_proposals(symbol="BTCUSDT", timeframe="15m", status="PENDING")
        assert len(pending) >= 1

        approved = learning.approve_proposal(pending[0].proposal_id)
        assert approved is not None
        assert learning.list_proposals(symbol="BTCUSDT", timeframe="15m", status="APPROVED")

        if len(pending) > 1:
            learning.dismiss_proposal(pending[1].proposal_id)
            assert learning.list_proposals(symbol="BTCUSDT", timeframe="15m", status="DISMISSED")

    assert hashlib.sha256(settings_yaml.read_bytes()).hexdigest() == h_settings_before
    assert hashlib.sha256(strategies_yaml.read_bytes()).hexdigest() == h_strategies_before
