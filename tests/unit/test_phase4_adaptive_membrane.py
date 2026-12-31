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
    PositionPriceTick,
    SignalConfirmed,
    StrategyContextUpdated,
    TradeClosed,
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
    # Construir 70 muestras sintéticas claramente separables (permite >= 20 OOS con split 70/30)
    samples: list[TrainingSample] = []
    t0 = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)
    for i in range(70):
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

    # Candado estricto: con menos de 20 OOS (ej. 30 totales -> 9 OOS) debe RECHAZAR por defecto
    out_small = train_walk_forward_logistic(samples[:30], symbol="BTCUSDT", timeframe="15m")
    assert out_small.accepted is False

    out1 = train_walk_forward_logistic(samples, symbol="BTCUSDT", timeframe="15m")
    assert out1.accepted is True
    assert out1.weights is not None
    assert out1.weights.oos_samples >= 20
    assert out1.weights.brier_oos < 0.15
    assert out1.weights.expectancy_r_oos > 1.0

    # Si entrenamos con etiquetas invertidas frente a un modelo anterior perfecto en OOS, debe RECHAZAR
    noisy_train = [
        TrainingSample(
            timestamp_iso=s.timestamp_iso,
            features=s.features,
            won_tp=(1 - s.won_tp) if idx < 49 else s.won_tp,
            r_multiple=(-1.0 if s.won_tp else 2.0) if idx < 49 else s.r_multiple,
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

    # Prueba real de subproceso spawn leyendo SQLite en mode=ro (0 llamadas a red, >= 20 OOS)
    db_path = tmp_path / "phase4_train.db"
    with SqliteStorageRepository(db_path) as repo:
        for i in range(68):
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
        assert outcome.weights.oos_samples >= 20
        assert outcome.weights.brier_oos < 0.25
        assert outcome.weights.expectancy_r_oos > 0.0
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


def test_fix1_shadow_tracker_rehydration_and_poller_background_resolution(tmp_path: Path) -> None:
    """Fix 1: ShadowTracker restaura sombras abiertas al reiniciar y las cierra en 2º plano vía poller."""
    from trader.adapters.feeds.open_positions_poller import OpenPositionsPricePoller
    from trader.domain.events import DriftStatusUpdated, ShadowTradeResolved

    db_path = tmp_path / "fix1_shadow.db"
    opened_ts = datetime.now(tz=UTC) - timedelta(minutes=20)

    # 1) Sesión 1: registrar sombra abierta en ETHUSDT y cerrar repositorio (simula reinicio)
    with SqliteStorageRepository(db_path) as repo1:
        st1 = ShadowTracker(repo=repo1)
        sh = st1.record_rejected(
            symbol="ETHUSDT",
            timeframe="15m",
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=2_000.0,
            stop_loss=1_980.0,
            take_profit=2_040.0,
            probability_tp=0.40,
            rejection_reason="Probabilidad baja",
            opened_at=opened_ts,
        )
        assert st1.open_count("ETHUSDT") == 1
        repo1.flush()

    # 2) Sesión 2: re-hidratar sin perder la sombra abierta y vigilar con OpenPositionsPricePoller
    with SqliteStorageRepository(db_path) as repo2:
        events: list[object] = []
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo2, scorer=scorer, db_path=db_path, publish=events.append)
        st2 = ShadowTracker(repo=repo2, publish=events.append)

        restored = [s for s in repo2.list_shadow_trades(resolved_only=False) if s.resolved_at is None]
        assert len(restored) == 1 and restored[0].shadow_id == sh.shadow_id
        st2.track_existing(restored)
        assert st2.open_count("ETHUSDT") == 1

        fetcher_calls: list[list[str]] = []

        def fake_crypto_fetcher(_base: str, symbols: list[str] | tuple[str, ...]) -> dict[str, float]:
            fetcher_calls.append(list(symbols))
            return {"ETHUSDT": 2_045.0}

        def dispatch(evt: object) -> None:
            events.append(evt)
            st2.handle(evt)
            learning.handle(evt)

        poller = OpenPositionsPricePoller(
            get_open_trades=lambda: [],
            get_open_shadows=st2.open_shadows,
            get_active_symbol=lambda: "BTCUSDT",  # ETHUSDT NO está visible en gráfico
            publish=dispatch,
            binance_rest_base_url="https://api.binance.com",
            crypto_fetcher=fake_crypto_fetcher,
        )
        # Primer ciclo: consulta ETHUSDT y resuelve la sombra en TP (+2.0R)
        emitted = poller.poll_once()
        assert emitted == 1
        assert fetcher_calls == [["ETHUSDT"]]
        assert st2.open_count("ETHUSDT") == 0

        resolved_evts = [e for e in events if isinstance(e, ShadowTradeResolved)]
        assert len(resolved_evts) == 1
        assert resolved_evts[0].shadow_trade.hit_level == "TP"
        assert resolved_evts[0].shadow_trade.r_multiple == 2.0

        # Al resolverse la sombra en 2º plano, LearningService refresca Drift automáticamente
        # (propagamos ShadowTradeResolved a learning si no se reenvió desde st2.publish)
        learning.handle(resolved_evts[0])
        assert any(isinstance(e, DriftStatusUpdated) for e in events)

        # Segundo ciclo: con 0 posiciones y 0 sombras abiertas -> 0 peticiones de red
        emitted2 = poller.poll_once()
        assert emitted2 == 0
        assert len(fetcher_calls) == 1


def test_fix2_offline_high_low_catchup_for_paper_manual_and_shadow(tmp_path: Path) -> None:
    """Fix 2: Catch-up offline con velas High/Low cierra en SL aunque luego rebote y actualiza MAE/MFE."""
    from trader.application.position_watcher import ManualPositionWatcher

    db_path = tmp_path / "fix2_catchup.db"
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
    t0_ms = int(t0.timestamp() * 1000)

    def _c(idx: int, o: float, h: float, low: float, c: float) -> Candle:
        open_ms = t0_ms + (idx + 1) * 900_000
        return Candle(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="15m",
            open_time_ms=open_ms,
            close_time_ms=open_ms + 899_999,
            open=o,
            high=h,
            low=low,
            close=c,
            volume=100.0,
            is_closed=True,
        )

    # Caso A: Vela 1 sube un poco (MFE), Vela 2 baja y toca SL (49_800), Vela 3 rebota arriba de TP (50_600)
    # Debe cerrarse en SL (conservador) en Vela 2 con MAE/MFE reales y nota de cierre offline.
    candles_hit_sl_then_bounce = [
        _c(0, 50_000.0, 50_150.0, 49_950.0, 50_100.0),
        _c(1, 50_100.0, 50_120.0, 49_750.0, 49_900.0),  # cruzó SL=49_800
        _c(2, 49_900.0, 50_650.0, 49_880.0, 50_600.0),  # rebotó por encima de TP=50_400
    ]

    with SqliteStorageRepository(db_path) as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)

        # 1) Paper trade abierto antes del apagado
        paper_open = journal.open_trade(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=50_000.0,
            stop_loss=49_800.0,
            take_profit=50_400.0,
            origin="paper_signal",
            indicators_snapshot={"atr": 200.0},
            opened_at=t0,
        )
        # 2) Manual trade abierto antes del apagado (en ETHUSDT, sin tocar SL/TP, solo excursión MAE/MFE)
        manual_open = journal.open_trade(
            market=MarketType.CRYPTO,
            symbol="ETHUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=2_000.0,
            stop_loss=1_960.0,
            take_profit=2_080.0,
            origin="manual",
            indicators_snapshot={"atr": 20.0},
            opened_at=t0,
        )
        # 3) Shadow trade abierto antes del apagado en BTCUSDT
        shadow_open = ShadowTracker(repo=repo).record_rejected(
            symbol="BTCUSDT",
            timeframe="15m",
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=50_000.0,
            stop_loss=49_800.0,
            take_profit=50_400.0,
            probability_tp=0.45,
            rejection_reason="Test catch-up",
            opened_at=t0,
        )
        repo.flush()

        # Caso B para ETHUSDT: no toca SL (1960) ni TP (2080), pero baja a 1970 (MAE=0.75R) y sube a 2060 (MFE=1.5R)
        eth_candles_no_hit = [
            Candle(
                market=MarketType.CRYPTO,
                symbol="ETHUSDT",
                timeframe="15m",
                open_time_ms=t0_ms + 900_000,
                close_time_ms=t0_ms + 1_799_999,
                open=2_000.0,
                high=2_060.0,
                low=1_970.0,
                close=2_020.0,
                volume=50.0,
                is_closed=True,
            )
        ]

        def loader(sym: str, _tf: str, _start_ms: int) -> list[Candle]:
            if sym == "BTCUSDT":
                return candles_hit_sl_then_bounce
            if sym == "ETHUSDT":
                return eth_candles_no_hit
            return []

        # Re-hidratar PaperTrader -> cierra BTCUSDT en SL aunque la vela 3 haya superado TP
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=10_000.0, risk_per_trade_pct=1.0),
            publish=events.append,
        )
        closed_paper = paper.track_existing([paper_open], candles_loader=loader)
        assert len(closed_paper) == 1
        cp = closed_paper[0]
        assert cp.exit_price == 49_800.0
        assert cp.r_multiple == -1.0
        assert "Cierre offline" in cp.notes
        # MAE capturó el low de vela 2 (49_750 -> 250 / 200 = 1.25R) y MFE el high de vela 1 (50_150 -> 0.75R)
        assert cp.mae_r is not None and abs(cp.mae_r - 1.25) < 1e-3
        assert cp.mfe_r is not None and abs(cp.mfe_r - 0.75) < 1e-3
        assert "BTCUSDT" not in paper.open_positions

        # Re-hidratar ShadowTracker -> resuelve BTCUSDT en SL (ignora rebote posterior de vela 3)
        st = ShadowTracker(repo=repo, publish=events.append)
        resolved_sh = st.track_existing([shadow_open], candles_loader=loader)
        assert len(resolved_sh) == 1
        assert resolved_sh[0].hit_level == "SL"
        assert resolved_sh[0].r_multiple == -1.0
        assert st.open_count("BTCUSDT") == 0

        # Re-hidratar ManualPositionWatcher -> ETHUSDT sigue abierta pero conserva worst=1970 y best=2060
        watcher = ManualPositionWatcher(journal=journal, publish=events.append, auto_close_enabled=True)
        closed_manual = watcher.track_existing([manual_open], candles_loader=loader)
        assert closed_manual == []
        assert len(watcher._open_manual) == 1
        # Al cerrar después por TP (2080), los MAE/MFE reflejan lo ocurrido offline (MAE=0.75R, MFE=2.0R)
        watcher.handle(
            CandleUpdated(
                candle=Candle(
                    market=MarketType.CRYPTO,
                    symbol="ETHUSDT",
                    timeframe="15m",
                    open_time_ms=t0_ms + 1_800_000,
                    close_time_ms=t0_ms + 2_699_999,
                    open=2_020.0,
                    high=2_085.0,
                    low=2_015.0,
                    close=2_080.0,
                    volume=60.0,
                    is_closed=True,
                ),
                received_at_ms=t0_ms + 2_700_000,
            )
        )
        repo.flush()
        closed_eth = repo.get_trade(manual_open.trade_id)
        assert closed_eth is not None and closed_eth.closed_at is not None
        assert closed_eth.mae_r is not None and abs(closed_eth.mae_r - 0.75) < 1e-3
        assert closed_eth.mfe_r is not None and closed_eth.mfe_r >= 2.0


def test_fix3_autopilot_global_max_open_positions_blocks_alerts_and_sends_to_shadow(tmp_path: Path) -> None:
    """Fix 3: Tope global max_open_positions bloquea nuevas entradas en Auto, alerta y registra en Sombra."""
    from trader.domain.events import AutoPilotSignalSkipped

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

    with SqliteStorageRepository(tmp_path / "fix3_cap.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=1_000.0, risk_per_trade_pct=1.0),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "fix3_cap.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            groups_metadata=metas,
            config=AutoPilotConfig(max_open_positions=2),
            publish=events.append,
        )
        auto.set_enabled(True)

        def _sig(sym: str, price: float, sl: float, tp: float) -> SignalConfirmed:
            return SignalConfirmed(
                signal=SignalSnapshot(
                    symbol=sym,
                    timeframe="5m",
                    stage=SignalStage.CONFIRMED,
                    side=Side.BUY,
                    confluences=4,
                    max_confluences=4,
                    price=price,
                    timestamp_ms=1_700_000_000_000,
                    indicators={"atr": price * 0.005, "stop_suggest": sl, "target_suggest": tp},
                )
            )

        # Abrir 2 posiciones distintas (BTCUSDT y ETHUSDT) -> permitido (2/2)
        auto.handle(_sig("BTCUSDT", 50_000.0, 49_700.0, 50_600.0))
        auto.handle(_sig("ETHUSDT", 2_000.0, 1_980.0, 2_040.0))
        assert len(paper.open_positions) == 2

        # 3ª señal en SOLUSDT -> BLOQUEADA por cupo global 2/2, alerta emitida y enviada a ShadowTracker
        auto.handle(_sig("SOLUSDT", 100.0, 99.0, 102.0))
        assert len(paper.open_positions) == 2
        assert "SOLUSDT" not in paper.open_positions
        assert shadow.open_count("SOLUSDT") == 1

        skipped = [e for e in events if isinstance(e, AutoPilotSignalSkipped)]
        assert len(skipped) == 1
        assert skipped[0].symbol == "SOLUSDT"
        assert skipped[0].open_count == 2 and skipped[0].max_open == 2
        assert "2/2" in skipped[0].reason


def test_fix4_clean_rearm_resets_loss_streak_and_validated_insights_exit_warmup(tmp_path: Path) -> None:
    """Fix 4: Rearmar Auto resetea racha sin tocar Drift; insights VALIDADO sacan al scorer de WARMUP."""
    from trader.domain.journal.context import LearnedInsight

    # Parte A: Rearme limpio tras Auto: FRENADO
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

    with SqliteStorageRepository(tmp_path / "fix4_rearm.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=1_000.0, risk_per_trade_pct=1.0),
            publish=events.append,
        )
        scorer = BayesianLogisticScorer(min_samples_calibrated=15)
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "fix4_rearm.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            groups_metadata=metas,
            config=AutoPilotConfig(max_consecutive_losses=3),
            publish=events.append,
        )
        auto.set_enabled(True)

        # Simular 3 pérdidas seguidas -> Auto: FRENADO
        for _ in range(3):
            paper.open_autopilot_trade(
                symbol="BTCUSDT",
                timeframe="15m",
                side=Side.BUY,
                entry_price=50_000.0,
                stop_loss=49_700.0,
                take_profit=50_600.0,
            )
            paper.close_position("BTCUSDT", 49_700.0)
            auto.handle(events[-1])
        assert auto.braked and not auto.enabled and auto.consecutive_losses == 3

        # Rearmar manualmente -> consecutive_losses vuelve a 0 (1 nueva pérdida NO vuelve a frenar)
        auto.set_enabled(True)
        assert auto.enabled and not auto.braked and auto.consecutive_losses == 0
        paper.open_autopilot_trade(
            symbol="BTCUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=50_000.0,
            stop_loss=49_700.0,
            take_profit=50_600.0,
        )
        paper.close_position("BTCUSDT", 49_700.0)
        auto.handle(events[-1])
        assert auto.enabled and not auto.braked and auto.consecutive_losses == 1

    # Parte B: Semilla desde learned_insights VALIDADO sale de WARMUP; sin evidencia suficiente mantiene WARMUP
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
        adx=28.0,
        atr=200.0,
        atr_pct=0.40,
        mtf_aligned=True,
        session="NY",
        relative_volume=1.8,
        rr_ratio=2.0,
    )

    # 1) Sin insights -> WARMUP
    scorer_empty = BayesianLogisticScorer(min_samples_calibrated=15)
    assert scorer_empty.score(feat).source == "warmup"

    # 2) Con insight de muestra baja (oos_trades < 8) -> sigue en WARMUP
    weak_insight = LearnedInsight(
        symbol="BTCUSDT",
        timeframe="15m",
        strategy_group_id="impulso_rapido",
        session="ALL",
        regime="ALL",
        verdict="VALIDADO",
        study_trades=10,
        oos_trades=5,
        win_rate_oos=65.0,
        profit_factor_oos=1.8,
        expectancy_r_oos=0.45,
        bayesian_r=0.30,
        max_dd_oos=2.0,
        mae_p75_atr=1.1,
        mfe_p65_atr=2.0,
        recommended_sl_atr=1.3,
        recommended_rr=2.0,
        updated_at=datetime.now(tz=UTC),
    )
    scorer_weak = BayesianLogisticScorer(min_samples_calibrated=15, insights=[weak_insight])
    assert scorer_weak.score(feat).source == "warmup"

    # 3) Con insight VALIDADO con evidencia real (study+oos >= 20 y oos >= 8) -> sale de WARMUP
    strong_insight = LearnedInsight(
        symbol="BTCUSDT",
        timeframe="15m",
        strategy_group_id="impulso_rapido",
        session="ALL",
        regime="ALL",
        verdict="VALIDADO",
        study_trades=32,
        oos_trades=14,
        win_rate_oos=64.0,
        profit_factor_oos=1.9,
        expectancy_r_oos=0.52,
        bayesian_r=0.40,
        max_dd_oos=2.5,
        mae_p75_atr=1.15,
        mfe_p65_atr=2.1,
        recommended_sl_atr=1.35,
        recommended_rr=2.0,
        updated_at=datetime.now(tz=UTC),
    )
    scorer_seeded = BayesianLogisticScorer(min_samples_calibrated=15, insights=[strong_insight])
    scored = scorer_seeded.score(feat)
    assert scored.source == "bayesian"
    assert scored.confidence == "Calibrado"
    assert scored.sample_size >= 15
    assert scored.suggested_action == "OPERAR"


def test_auto_confirm_candles_config_persistence_progress_and_playbook_rotation(tmp_path: Path) -> None:
    """Cambios 1–3: persistencia 1..5 de confirm_candles, progreso vela X/Y, bloqueo por posición abierta y AUTO CAMBIO."""
    from trader.config import UiPreferences, load_ui_preferences, save_ui_preferences
    from trader.domain.events import AutoPilotGroupSwitched, AutoPilotSwitchProgress

    # 1) Validación 1..5 y persistencia en JSON (sin tocar YAML)
    prefs_path = tmp_path / "ui_prefs.json"
    assert UiPreferences().auto_playbook_confirm_candles == 2
    assert UiPreferences(auto_playbook_confirm_candles=0).normalized().auto_playbook_confirm_candles == 1
    assert UiPreferences(auto_playbook_confirm_candles=99).normalized().auto_playbook_confirm_candles == 5
    save_ui_preferences(UiPreferences(auto_playbook_confirm_candles=4), prefs_path)
    loaded = load_ui_preferences(prefs_path)
    assert loaded.auto_playbook_confirm_candles == 4

    # 2) Efecto real en AutoPilotService con hysteresis_candles=2 + eventos AutoPilotSwitchProgress y AutoPilotGroupSwitched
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

    with SqliteStorageRepository(tmp_path / "confirm_candles.db") as repo:
        events: list[object] = []
        notes: list[str] = []
        switched: list[str] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=1_000.0, risk_per_trade_pct=1.0),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "confirm_candles.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            groups_metadata=metas,
            config=AutoPilotConfig(allow_playbook_switch=True, hysteresis_candles=2),
            publish=events.append,
            on_switch_group=switched.append,
            on_note=notes.append,
        )
        auto.set_enabled(True)

        def _ctx_ranging(gid: str = "impulso_rapido") -> StrategyContextUpdated:
            return StrategyContextUpdated(
                symbol="ETHUSDT",
                timeframe="15m",
                group_id=gid,
                regime="ranging",
                regime_reason="Mercado lateral",
                mtf_timeframe="4h",
                mtf_direction="alcista",
                mtf_aligned=False,
                recommendation_status="no_recomendado",
                recommendation_reason="Rango detectado",
                recommended_group_id="cazador_rangos",
                mentor_message="",
                is_candle_closed=True,
            )

        # Vela cerrada 1/2 -> emite progreso (streak=1, required=2), aún no cambia
        auto.handle(_ctx_ranging())
        assert switched == []
        prog_evts = [e for e in events if isinstance(e, AutoPilotSwitchProgress)]
        assert len(prog_evts) == 1
        assert prog_evts[-1].target_group_id == "cazador_rangos"
        assert prog_evts[-1].streak == 1 and prog_evts[-1].required_candles == 2
        assert not prog_evts[-1].blocked_by_open_position

        # Vela cerrada 2/2 -> rota automáticamente a cazador_rangos y publica AUTO CAMBIO con nombre legible
        auto.handle(_ctx_ranging())
        assert switched == ["cazador_rangos"]
        sw_evts = [e for e in events if isinstance(e, AutoPilotGroupSwitched)]
        assert len(sw_evts) == 1
        assert sw_evts[0].new_group_id == "cazador_rangos"
        assert "Cazador de Rangos" in sw_evts[0].new_group_name
        assert any("AUTO CAMBIO · Cazador de Rangos" in n for n in notes)

        # Con posición abierta en ETHUSDT, bloquea la rotación y reporta blocked_by_open_position=True
        paper.open_autopilot_trade(
            symbol="ETHUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=1_500.0,
            stop_loss=1_480.0,
            take_profit=1_540.0,
        )
        events.clear()
        auto.handle(
            StrategyContextUpdated(
                symbol="ETHUSDT",
                timeframe="15m",
                group_id="cazador_rangos",
                regime="trending",
                regime_reason="Tendencia fuerte",
                mtf_timeframe="4h",
                mtf_direction="alcista",
                mtf_aligned=True,
                recommendation_status="no_recomendado",
                recommendation_reason="Tendencia fuerte",
                recommended_group_id="impulso_rapido",
                mentor_message="",
                is_candle_closed=True,
            )
        )
        assert len(switched) == 1  # no rotó con posición abierta
        prog_blocked = [e for e in events if isinstance(e, AutoPilotSwitchProgress)]
        assert len(prog_blocked) == 1
        assert prog_blocked[0].blocked_by_open_position is True
        assert prog_blocked[0].target_group_id != ""


def test_auto_asset_opportunity_scanner_rotation_guards_and_idle_trigger(tmp_path: Path) -> None:
    """Auto-Rotación de activo: cambia a par más activo cuando el actual está muerto, respetando posiciones abiertas y cupo."""
    from trader.adapters.feeds.opportunity_scanner import scan_best_asset_opportunity
    from trader.config import UiPreferences, load_ui_preferences, save_ui_preferences
    from trader.domain.events import AutoPilotAssetSwitched

    # 1) Preferencias centralizadas en UiPreferences (2..20)
    prefs_p = tmp_path / "asset_rot_prefs.json"
    assert UiPreferences().auto_allow_asset_rotation is True
    assert UiPreferences().auto_asset_idle_candles == 4
    assert UiPreferences(auto_asset_idle_candles=1).normalized().auto_asset_idle_candles == 2
    assert UiPreferences(auto_asset_idle_candles=99).normalized().auto_asset_idle_candles == 20
    save_ui_preferences(UiPreferences(auto_allow_asset_rotation=False, auto_asset_idle_candles=6), prefs_p)
    loaded = load_ui_preferences(prefs_p)
    assert loaded.auto_allow_asset_rotation is False and loaded.auto_asset_idle_candles == 6

    # 2) Construir velas sintéticas: ETHUSDT plano sin volumen vs SOLUSDT con impulso limpio y volumen alto (2.0x)
    def _dead_candles(sym: str) -> list[Candle]:
        out: list[Candle] = []
        for i in range(60):
            base = 1_500.0 + (0.05 if i % 2 == 0 else -0.05)
            out.append(
                Candle(
                    MarketType.CRYPTO,
                    sym,
                    "5m",
                    1_700_000_000_000 + i * 300_000,
                    1_700_000_000_000 + i * 300_000 + 299_999,
                    base,
                    base + 0.15,
                    base - 0.15,
                    base,
                    100.0 if i < 55 else 30.0,  # volumen muriendo (<0.35x)
                    True,
                )
            )
        return out

    def _active_candles(sym: str) -> list[Candle]:
        out: list[Candle] = []
        p = 100.0
        for i in range(60):
            step = 0.25 if i >= 25 else 0.05
            o = p
            c = p + step
            h = c + 0.12
            lo = o - 0.08
            p = c
            out.append(
                Candle(
                    MarketType.CRYPTO,
                    sym,
                    "5m",
                    1_700_000_000_000 + i * 300_000,
                    1_700_000_000_000 + i * 300_000 + 299_999,
                    o,
                    h,
                    lo,
                    c,
                    100.0 if i < 57 else 240.0,  # volumen fuerte (>2.0x)
                    True,
                )
            )
        return out

    def _fake_fetcher(_mkt: MarketType, sym: str, _tf: str) -> list[Candle]:
        return _active_candles(sym) if sym == "SOLUSDT" else _dead_candles(sym)

    # Escaneo normal sin posiciones abiertas -> decide rotar de ETHUSDT a SOLUSDT
    dec = scan_best_asset_opportunity(
        market=MarketType.CRYPTO,
        current_symbol="ETHUSDT",
        timeframe="5m",
        open_symbols=frozenset(),
        max_open_positions=3,
        binance_rest_base_url="https://api.binance.com",
        watchlist=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        max_candidates=3,
        candles_fetcher=_fake_fetcher,
    )
    assert dec.should_switch is True
    assert dec.target_symbol == "SOLUSDT"
    assert dec.target_score > dec.current_score + 12.0

    # Si ETHUSDT tiene posición abierta y aún queda cupo (1/3) -> SÍ rota a SOLUSDT (ETHUSDT sigue vigilada en 2º plano)
    dec_open = scan_best_asset_opportunity(
        market=MarketType.CRYPTO,
        current_symbol="ETHUSDT",
        timeframe="5m",
        open_symbols=frozenset({"ETHUSDT"}),
        max_open_positions=3,
        binance_rest_base_url="https://api.binance.com",
        watchlist=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        max_candidates=3,
        candles_fetcher=_fake_fetcher,
    )
    assert dec_open.should_switch is True
    assert dec_open.target_symbol == "SOLUSDT"
    assert "vigilada en 2º plano" in dec_open.reason

    # Si el cupo global está lleno (3/3) -> NO rota
    dec_full = scan_best_asset_opportunity(
        market=MarketType.CRYPTO,
        current_symbol="ETHUSDT",
        timeframe="5m",
        open_symbols=frozenset({"ETHUSDT", "BTCUSDT", "BNBUSDT"}),
        max_open_positions=3,
        binance_rest_base_url="https://api.binance.com",
        watchlist=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        max_candidates=3,
        candles_fetcher=_fake_fetcher,
    )
    assert dec_full.should_switch is False

    # Si SOLUSDT ya tiene posición abierta -> no vuelve a rotar a SOLUSDT
    dec_dup = scan_best_asset_opportunity(
        market=MarketType.CRYPTO,
        current_symbol="ETHUSDT",
        timeframe="5m",
        open_symbols=frozenset({"SOLUSDT"}),
        max_open_positions=3,
        binance_rest_base_url="https://api.binance.com",
        watchlist=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        max_candidates=3,
        candles_fetcher=_fake_fetcher,
    )
    assert dec_dup.should_switch is False

    # 3) AutoPilotService dispara on_request_asset_scan tras idle_candles Y al instante tras abrir un trade si queda cupo
    with SqliteStorageRepository(tmp_path / "auto_scan.db") as repo:
        events: list[object] = []
        scan_calls: list[tuple[str, str, MarketType]] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(journal=journal, config=PaperAccountConfig(), publish=events.append)
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "auto_scan.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(
                allow_playbook_switch=False,
                allow_asset_rotation=True,
                asset_idle_candles=3,
                max_open_positions=3,
            ),
            publish=events.append,
            on_request_asset_scan=lambda s, tf, m, _o: scan_calls.append((s, tf, m)),
        )
        auto.set_enabled(True)

        ctx = StrategyContextUpdated(
            symbol="ETHUSDT",
            timeframe="5m",
            group_id="impulso_rapido",
            regime="ranging",
            regime_reason="Sin volumen",
            mtf_timeframe="1h",
            mtf_direction="neutral",
            mtf_aligned=None,
            recommendation_status="recomendado",
            recommendation_reason="Ok",
            recommended_group_id="impulso_rapido",
            mentor_message="",
            is_candle_closed=True,
        )
        auto.handle(ctx)
        auto.handle(ctx)
        assert scan_calls == []
        auto.handle(ctx)
        assert scan_calls == [("ETHUSDT", "5m", MarketType.CRYPTO)]

        # Al abrir una operación en ETHUSDT (cupo 1/3), dispara de inmediato escaneo para pasar a otro par libre
        scan_calls.clear()
        sig = SignalSnapshot(
            symbol="ETHUSDT",
            timeframe="5m",
            stage=SignalStage.CONFIRMED,
            side=Side.BUY,
            confluences=4,
            max_confluences=4,
            price=1_550.0,
            timestamp_ms=1_700_000_000_000,
            indicators={"atr": 12.0, "stop_suggest": 1_532.0, "target_suggest": 1_586.0},
        )
        auto.handle(SignalConfirmed(signal=sig))
        assert "ETHUSDT" in paper.open_positions
        assert scan_calls == [("ETHUSDT", "5m", MarketType.CRYPTO)]

        auto.notify_asset_rotated(
            previous_symbol="ETHUSDT",
            new_symbol="SOLUSDT",
            timeframe="5m",
            reason=dec_open.reason,
            previous_score=dec_open.current_score,
            new_score=dec_open.target_score,
        )
        assert any(isinstance(e, AutoPilotAssetSwitched) and e.new_symbol == "SOLUSDT" for e in events)

        # Al aterrizar en SOLUSDT (en TRENDING) trayendo una estrategia vieja (cazador_rangos),
        # Auto alinea DE INMEDIATO al Playbook óptimo sin esperar N velas cerradas
        settings = load_settings()
        metas_all = tuple(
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
        switched_landing: list[str] = []
        auto_land = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            groups_metadata=metas_all,
            config=AutoPilotConfig(allow_playbook_switch=True, hysteresis_candles=2),
            publish=events.append,
            on_switch_group=switched_landing.append,
        )
        auto_land.set_enabled(True)
        auto_land.notify_asset_rotated(
            previous_symbol="XRPUSDT",
            new_symbol="AVAXUSDT",
            timeframe="5m",
            reason="AVAXUSDT más activo",
        )
        # Primer tick intravela (is_candle_closed=False) ya debe alinear de cazador_rangos -> impulso_rapido
        auto_land.handle(
            StrategyContextUpdated(
                symbol="AVAXUSDT",
                timeframe="5m",
                group_id="cazador_rangos",
                regime="trending",
                regime_reason="Tendencia alcista",
                mtf_timeframe="1h",
                mtf_direction="alcista",
                mtf_aligned=True,
                recommendation_status="no_recomendado",
                recommendation_reason="Cazador de Rangos no recomendado en TRENDING",
                recommended_group_id="impulso_rapido",
                mentor_message="",
                is_candle_closed=False,
            )
        )
        assert switched_landing == ["impulso_rapido"]

        # También al encender Auto sobre un par cuya estrategia actual ya está en rojo ('no_recomendado'),
        # alinea DE INMEDIATO sin esperar velas cerradas
        switched_on_enable: list[str] = []
        auto_en = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            groups_metadata=metas_all,
            config=AutoPilotConfig(allow_playbook_switch=True, hysteresis_candles=2),
            publish=events.append,
            on_switch_group=switched_on_enable.append,
        )
        auto_en.handle(
            StrategyContextUpdated(
                symbol="AVAXUSDT",
                timeframe="5m",
                group_id="cazador_rangos",
                regime="trending",
                regime_reason="Tendencia alcista",
                mtf_timeframe="1h",
                mtf_direction="alcista",
                mtf_aligned=True,
                recommendation_status="no_recomendado",
                recommendation_reason="Cazador de Rangos no recomendado en TRENDING",
                recommended_group_id="impulso_rapido",
                mentor_message="",
                is_candle_closed=False,
            )
        )
        auto_en.set_enabled(True)
        assert switched_on_enable == ["impulso_rapido"]

        # Regresión: repo.load_favorites() (no list_favorites) alimenta el pool de candidatos sin AttributeError
        repo.save_favorites([("SOLUSDT", "crypto"), ("EURUSD", "forex")])
        repo.flush()
        fav_crypto = [s for s, m in repo.load_favorites() if m.lower() == "crypto"]
        assert fav_crypto == ["SOLUSDT"]
        app_ctrl_src = (
            Path(__file__).resolve().parents[2] / "src" / "trader" / "adapters" / "ui" / "app_controller.py"
        ).read_text(encoding="utf-8")
        assert "list_favorites(" not in app_ctrl_src


def test_bloque1_mejora0_net_friction_live_offline_shadow_and_antifriction_filter(tmp_path: Path) -> None:
    """Bloque 1 · Mejora 0: comisiones+spread netos en Paper (vivo y offline), Shadow y filtro Anti-Fricción."""
    from trader.config import UiPreferences, load_ui_preferences, save_ui_preferences
    from trader.domain.events import AutoPilotSignalSkipped, TradeClosed
    from trader.domain.journal.metrics import compute_friction_r

    # 1) Validación y persistencia en UiPreferences
    prefs_p = tmp_path / "b1_m0_prefs.json"
    default_p = UiPreferences()
    assert default_p.paper_fee_bps_per_side == 5.0
    assert default_p.paper_spread_bps == 2.0
    assert default_p.auto_max_friction_r == 0.35
    clamped = UiPreferences(
        paper_fee_bps_per_side=99.0,
        paper_spread_bps=-5.0,
        auto_max_friction_r=0.01,
    ).normalized()
    assert clamped.paper_fee_bps_per_side == 50.0
    assert clamped.paper_spread_bps == 0.0
    assert clamped.auto_max_friction_r == 0.05
    save_ui_preferences(UiPreferences(paper_fee_bps_per_side=4.0, paper_spread_bps=2.0, auto_max_friction_r=0.30), prefs_p)
    loaded_p = load_ui_preferences(prefs_p)
    assert loaded_p.paper_fee_bps_per_side == 4.0 and loaded_p.auto_max_friction_r == 0.30

    # 2) Contabilidad neta exacta en PaperTrader (vivo + offline catch-up) y ShadowTracker
    # Entrada 100.0, SL 99.0 (1.0% dist), TP 102.0 (+2.0R bruto). Spot 10+10+2 = 22 bps (0.22%) => friction_r = 0.22R
    fp, fr = compute_friction_r(100.0, 99.0, fee_bps_per_side=10.0, spread_bps=2.0)
    assert abs(fp - 0.0022) < 1e-9
    assert abs(fr - 0.22) < 1e-9

    with SqliteStorageRepository(tmp_path / "b1_m0.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,  # $10 riesgo base
                fee_bps_per_side=10.0,
                spread_bps=2.0,
                auto_breakeven_enabled=False,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        paper.open_autopilot_trade(
            symbol="SOLUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.0,
            take_profit=102.0,
        )
        # Toca TP en vivo -> neto = +2.00R - 0.22R = +1.78R; PnL = +$17.80
        paper.handle(PositionPriceTick("SOLUSDT", 102.0, 102.0, 100.0, 1_700_000_060_000))
        closed_evts = [e for e in events if isinstance(e, TradeClosed) and e.trade.symbol == "SOLUSDT"]
        assert len(closed_evts) == 1
        closed_live = closed_evts[-1].trade
        assert closed_live.r_multiple is not None
        assert abs(closed_live.r_multiple - 1.78) < 0.01
        assert closed_live.pnl is not None and abs(closed_live.pnl - 17.80) < 0.05
        assert "Fricción neta" in closed_live.notes

        # Cierre offline (catch_up_candles) también descuenta fricción neta en SL (-1.00R - 0.22R = -1.22R)
        opened_off = paper.open_autopilot_trade(
            symbol="ETHUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.0,
            take_profit=102.0,
        )
        assert opened_off is not None
        off_candle = Candle(
            MarketType.CRYPTO,
            "ETHUSDT",
            "15m",
            int(opened_off.opened_at.timestamp() * 1000) + 60_000,
            int(opened_off.opened_at.timestamp() * 1000) + 960_000,
            99.8,
            100.1,
            98.9,  # cruza SL 99.0 offline
            99.5,
            100.0,
            True,
        )
        closed_off = paper.catch_up_candles("ETHUSDT", "15m", [off_candle])
        assert closed_off is not None
        assert closed_off.r_multiple is not None and abs(closed_off.r_multiple - (-1.22)) < 0.01

        # ShadowTracker también descuenta fricción neta
        from trader.domain.events import ShadowTradeResolved

        shadow = ShadowTracker(repo=repo, publish=events.append, fee_bps_per_side=10.0, spread_bps=2.0)
        shadow.record_rejected(
            symbol="ADAUSDT",
            timeframe="15m",
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.0,
            take_profit=102.0,
            probability_tp=0.45,
            rejection_reason="test",
        )
        shadow.handle(PositionPriceTick("ADAUSDT", 102.0, 102.1, 99.9, 1_700_000_060_000))
        res_evts = [e for e in events if isinstance(e, ShadowTradeResolved) and e.shadow_trade.symbol == "ADAUSDT"]
        assert len(res_evts) == 1 and res_evts[-1].shadow_trade.hit_level == "TP"
        assert res_evts[-1].shadow_trade.r_multiple is not None
        assert abs(res_evts[-1].shadow_trade.r_multiple - 1.78) < 0.01

        # 3) Filtro Anti-Fricción en AutoPilotService: bloquea SL angosto de 1m (0.25% -> 0.88R > 0.35R)
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "b1_m0.db", publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(
                fee_bps_per_side=10.0,
                spread_bps=2.0,
                max_friction_r=0.35,
            ),
            publish=events.append,
        )
        auto.set_enabled(True)
        tight_sig = SignalConfirmed(
            signal=SignalSnapshot(
                symbol="BTCUSDT",
                timeframe="1m",
                stage=SignalStage.CONFIRMED,
                side=Side.BUY,
                confluences=4,
                max_confluences=4,
                price=50_000.0,
                timestamp_ms=1_700_000_000_000,
                # SL a 0.25% ($125) => 22bps / 25bps = 0.88R > 0.35R
                indicators={"atr": 80.0, "stop_suggest": 49_875.0, "target_suggest": 50_250.0},
            )
        )
        auto.handle(tight_sig)
        assert "BTCUSDT" not in paper.open_positions
        assert shadow.open_count("BTCUSDT") == 1
        fr_skips = [e for e in events if isinstance(e, AutoPilotSignalSkipped) and e.category == "friction"]
        assert len(fr_skips) == 1
        assert "comisiones consumen" in fr_skips[0].reason
        assert any(isinstance(e, TradeClosed) for e in events)


def test_bloque1_mejora4_hierarchical_bayesian_pooling_isolation_and_spawn_pool_trainer(tmp_path: Path) -> None:
    """Bloque 1 · Mejora 4: pooling Bayesiano jerárquico por (mercado, TF), aislamiento estricto y pool en trainer."""
    from trader.adapters.ml.trainer import SpawnTrainerRunner
    from trader.domain.models import TradeRecord

    db_path = tmp_path / "b1_m4.db"
    with SqliteStorageRepository(db_path) as repo:
        scorer = BayesianLogisticScorer(min_samples_calibrated=15)
        learning = LearningService(repo=repo, scorer=scorer, db_path=db_path, market=MarketType.CRYPTO)

        # Sembrar 24 cierres repartidos en BTCUSDT, ETHUSDT y SOLUSDT en Cripto 15m (8 por par)
        base_dt = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
        syms = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
        for i in range(24):
            sym = syms[i % 3]
            won = i % 3 != 0  # ~67% win rate con MTF alineado
            r_val = 1.78 if won else -1.22
            tr = TradeRecord(
                trade_id=f"pool-{i}",
                market=MarketType.CRYPTO,
                symbol=sym,
                timeframe="15m",
                side=Side.BUY,
                origin="paper_signal",
                opened_at=base_dt + timedelta(hours=i),
                closed_at=base_dt + timedelta(hours=i, minutes=30),
                entry_price=100.0,
                stop_loss=99.0,
                take_profit=102.0,
                exit_price=102.0 if won else 99.0,
                pnl=17.8 if won else -12.2,
                r_multiple=r_val,
                strategy_group_id="impulso_rapido",
                regime="trending",
                adx=28.0 if won else 14.0,
                atr_pct=0.80,
                mtf_aligned=True if won else False,
                session="NY",
                has_real_volume=True,
                indicators_snapshot={"adx": 28.0 if won else 14.0, "atr": 0.7, "volume_ratio": 2.0 if won else 0.7},
            )
            repo.save_trade(tr)
            learning.process_closed_trade(tr)
        repo.flush()

        # 1) Nuevo par Cripto 15m (AVAXUSDT, 0 operaciones propias) carga pool Cripto 15m y sale de WARMUP
        learning.load_pair_state("AVAXUSDT", "15m")
        avax_15m = SignalFeatures(
            symbol="AVAXUSDT",
            timeframe="15m",
            market=MarketType.CRYPTO,
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=20.0,
            stop_loss=19.7,
            take_profit=20.6,
            regime="trending",
            adx=28.0,
            atr=0.2,
            atr_pct=1.0,
            mtf_aligned=True,
            session="NY",
            relative_volume=1.9,
            rr_ratio=2.0,
        )
        sc_avax_15m = scorer.score(avax_15m)
        assert sc_avax_15m.source == "bayesian"
        assert sc_avax_15m.confidence == "Calibrado"
        assert "pool Cripto 15m" in sc_avax_15m.calibration_origin

        # 2) Aislamiento estricto: Cripto 1m NO mezcla con 15m -> sigue en WARMUP
        avax_1m = SignalFeatures(
            symbol="AVAXUSDT",
            timeframe="1m",
            market=MarketType.CRYPTO,
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=20.0,
            stop_loss=19.7,
            take_profit=20.6,
            regime="trending",
            adx=28.0,
            atr=0.2,
            atr_pct=1.0,
            mtf_aligned=True,
            session="NY",
            relative_volume=1.9,
            rr_ratio=2.0,
        )
        assert scorer.score(avax_1m).source == "warmup"

        # 3) Aislamiento estricto: Forex 15m NO mezcla con Cripto 15m -> sigue en WARMUP
        eur_15m = SignalFeatures(
            symbol="EURUSD",
            timeframe="15m",
            market=MarketType.FOREX,
            strategy_group_id="impulso_rapido",
            side=Side.BUY,
            entry_price=1.10,
            stop_loss=1.095,
            take_profit=1.11,
            regime="trending",
            adx=28.0,
            atr=0.003,
            atr_pct=0.27,
            mtf_aligned=True,
            session="NY",
            relative_volume=1.0,
            has_real_volume=False,
            rr_ratio=2.0,
        )
        assert scorer.score(eur_15m).source == "warmup"

        # 4) Entrenador Walk-Forward en subproceso spawn usa el pool combinado (crypto, 15m) para AVAXUSDT (0 ops propias)
        runner = SpawnTrainerRunner()
        outcome = runner.run_sync(
            db_path=db_path,
            symbol="AVAXUSDT",
            timeframe="15m",
            min_total_samples=20,
            min_oos_samples=6,
            timeout_s=20.0,
            market=MarketType.CRYPTO,
        )
        assert "pool" in outcome.reason.lower()
        assert outcome.weights is not None
        assert outcome.weights.train_samples + outcome.weights.oos_samples == 24


def test_bloque1_mejora5_same_side_correlation_cap_and_sl_cooldown(tmp_path: Path) -> None:
    """Bloque 1 · Mejora 5: tope de operaciones del mismo lado (correlación) y cooldown en velas tras SL."""
    from trader.domain.events import AutoPilotSignalSkipped

    with SqliteStorageRepository(tmp_path / "b1_m5.db") as repo:
        events: list[object] = []
        scan_calls: list[str] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                auto_breakeven_enabled=False,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "b1_m5.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(
                max_open_positions=4,
                max_same_side_positions=2,
                sl_cooldown_candles=3,
                allow_asset_rotation=True,
                allow_playbook_switch=False,
            ),
            publish=events.append,
            on_request_asset_scan=lambda sym, _tf, _mkt, _o: scan_calls.append(sym),
        )
        auto.set_enabled(True)

        def _sig(sym: str, side: Side, price: float = 100.0) -> SignalConfirmed:
            sl = price * (0.99 if side is Side.BUY else 1.01)
            tp = price * (1.02 if side is Side.BUY else 0.98)
            return SignalConfirmed(
                signal=SignalSnapshot(
                    symbol=sym,
                    timeframe="15m",
                    stage=SignalStage.CONFIRMED,
                    side=side,
                    confluences=4,
                    max_confluences=4,
                    price=price,
                    timestamp_ms=1_700_000_000_000,
                    indicators={"atr": price * 0.007, "stop_suggest": sl, "target_suggest": tp},
                )
            )

        # Abrir 2 BUY en Cripto (BTCUSDT, ETHUSDT) -> permitido
        auto.handle(_sig("BTCUSDT", Side.BUY))
        auto.handle(_sig("ETHUSDT", Side.BUY))
        assert set(paper.open_positions.keys()) == {"BTCUSDT", "ETHUSDT"}

        # 3ª BUY en SOLUSDT -> BLOQUEADA por correlación (máx 2 BUY en Cripto) + enviada a ShadowTracker
        auto.handle(_sig("SOLUSDT", Side.BUY))
        assert "SOLUSDT" not in paper.open_positions
        assert shadow.open_count("SOLUSDT") == 1
        corr_evts = [e for e in events if isinstance(e, AutoPilotSignalSkipped) and e.category == "correlation"]
        assert len(corr_evts) == 1 and "Máx. 2 BUY" in corr_evts[0].reason

        # Pero una SELL en ADAUSDT SÍ se permite (dirección opuesta y cupo global 3/4)
        auto.handle(_sig("ADAUSDT", Side.SELL))
        assert "ADAUSDT" in paper.open_positions

        # Cerrar BTCUSDT en SL -> activa cooldown de 3 velas cerradas en BTCUSDT
        from trader.domain.events import PaperTradeClosed

        btc_sl = paper.open_positions["BTCUSDT"].stop_loss
        paper.handle(PositionPriceTick("BTCUSDT", btc_sl - 0.1, 100.0, btc_sl - 0.1, 1_700_000_060_000))
        btc_closed = [e for e in events if isinstance(e, PaperTradeClosed) and e.trade.symbol == "BTCUSDT"]
        assert len(btc_closed) == 1
        auto.handle(btc_closed[-1])  # PaperTradeClosed

        # Señal inmediata en BTCUSDT -> BLOQUEADA por cooldown (3/3) + Shadow + dispara AUTO PAR scan
        scan_calls.clear()
        auto.handle(_sig("BTCUSDT", Side.SELL))
        assert "BTCUSDT" not in paper.open_positions
        assert shadow.open_count("BTCUSDT") == 1
        cd_evts = [e for e in events if isinstance(e, AutoPilotSignalSkipped) and e.category == "cooldown"]
        assert len(cd_evts) == 1 and "3/3 velas tras SL" in cd_evts[0].reason
        assert "BTCUSDT" in scan_calls

        # Cerrar 3 velas en BTCUSDT -> cooldown baja 3 -> 2 -> 1 -> 0 y ya vuelve a permitir entrada
        ctx_btc = StrategyContextUpdated(
            symbol="BTCUSDT",
            timeframe="15m",
            group_id="impulso_rapido",
            regime="trending",
            regime_reason="Ok",
            mtf_timeframe="1h",
            mtf_direction="alcista",
            mtf_aligned=True,
            recommendation_status="recomendado",
            recommendation_reason="Ok",
            recommended_group_id="impulso_rapido",
            mentor_message="",
            is_candle_closed=True,
        )
        for _ in range(3):
            auto.handle(ctx_btc)
        auto.handle(_sig("BTCUSDT", Side.SELL))
        assert "BTCUSDT" in paper.open_positions


def test_bloque1_mejora3_net_auto_breakeven_never_widens_and_optional_trailing(tmp_path: Path) -> None:
    """Bloque 1 · Mejora 3: Auto-BE neto a +1.2R cubre comisiones sin retroceder nunca; Trailing apagado por defecto y activo cuando se habilita."""
    from trader.domain.events import TradeLevelsUpdated

    with SqliteStorageRepository(tmp_path / "b1_m3.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        # Caso A: Auto-BE activo (+1.2R), Trailing APAGADO por defecto
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                fee_bps_per_side=10.0,
                spread_bps=2.0,
                auto_breakeven_enabled=True,
                auto_breakeven_trigger_r=1.2,
                auto_trailing_enabled=False,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        # BUY entrada 100.0, SL 99.0 (riesgo = 1.0), TP 102.5 (+2.5R)
        paper.open_autopilot_trade(
            symbol="SOLUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.0,
            take_profit=102.5,
            indicators_snapshot={"atr": 0.5},
        )
        # A +1.0R (101.0) todavía NO activa BE (trigger 1.2R)
        paper.handle(PositionPriceTick("SOLUSDT", 101.0, 101.0, 100.0, 1_700_000_010_000))
        assert paper.open_positions["SOLUSDT"].stop_loss == 99.0

        # A +1.25R (101.25) -> activa Auto-BE neto = 100.0 * (1 + 0.0022) = 100.22
        paper.handle(PositionPriceTick("SOLUSDT", 101.25, 101.25, 100.5, 1_700_000_020_000))
        be_sl = paper.open_positions["SOLUSDT"].stop_loss
        assert abs(be_sl - 100.22) < 1e-6
        assert any(isinstance(e, TradeLevelsUpdated) and e.trade.symbol == "SOLUSDT" for e in events)

        # Aunque suba a +2.0R (102.0), con auto_trailing_enabled=False NO mueve el SL más allá del BE
        paper.handle(PositionPriceTick("SOLUSDT", 102.0, 102.0, 101.0, 1_700_000_030_000))
        assert abs(paper.open_positions["SOLUSDT"].stop_loss - 100.22) < 1e-6

        # Si el precio retrocede y toca el BE neto (100.22) -> cierra en ~0.00R neto (cubriendo comisiones reales!)
        paper.handle(PositionPriceTick("SOLUSDT", 100.22, 101.0, 100.22, 1_700_000_040_000))
        be_closed_evts = [e for e in events if isinstance(e, TradeClosed) and e.trade.symbol == "SOLUSDT"]
        assert len(be_closed_evts) == 1
        closed_be = be_closed_evts[-1].trade
        assert closed_be.r_multiple is not None
        assert abs(closed_be.r_multiple) < 0.02, f"BE neto debió cerrar cerca de 0.00R, fue {closed_be.r_multiple}"
        assert closed_be.pnl is not None and abs(closed_be.pnl) < 0.25

        # Caso B: Auto-Trailing ENCENDIDO (trigger 1.5R, atr_mult=1.0, orig_rr >= 2.0R)
        paper_tr = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                fee_bps_per_side=10.0,
                spread_bps=2.0,
                auto_breakeven_enabled=True,
                auto_breakeven_trigger_r=1.2,
                auto_trailing_enabled=True,
                auto_trailing_trigger_r=1.5,
                auto_trailing_atr_mult=1.0,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        paper_tr.open_autopilot_trade(
            symbol="ETHUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.0,
            take_profit=103.0,  # 3.0R >= 2.0R
            indicators_snapshot={"atr": 0.6},
        )
        # Sube a +1.8R (101.8) -> trailing SL = 101.8 - 0.6 = 101.20 (estrictamente > BE 100.22)
        paper_tr.handle(PositionPriceTick("ETHUSDT", 101.8, 101.8, 101.0, 1_700_000_050_000))
        sl_after_trail = paper_tr.open_positions["ETHUSDT"].stop_loss
        assert abs(sl_after_trail - 101.20) < 1e-6

        # Retroceso parcial a 101.4 -> SL JAMÁS retrocede (monótono a favor)
        paper_tr.handle(PositionPriceTick("ETHUSDT", 101.4, 101.6, 101.4, 1_700_000_060_000))
        assert abs(paper_tr.open_positions["ETHUSDT"].stop_loss - 101.20) < 1e-6

        # Nuevo máximo a 102.4 -> trailing SL avanza a 101.80
        paper_tr.handle(PositionPriceTick("ETHUSDT", 102.4, 102.4, 101.8, 1_700_000_070_000))
        assert abs(paper_tr.open_positions["ETHUSDT"].stop_loss - 101.80) < 1e-6

