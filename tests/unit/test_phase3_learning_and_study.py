"""Pruebas de Fase 3: Migración SQLite, MAE/MFE, Auto-Estudio Walk-Forward (spawn), Gimnasio y Duelo."""

from __future__ import annotations

import math
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.adapters.study.worker import SpawnStudyRunner
from trader.application.gym_service import GymService
from trader.application.journal_service import JournalService
from trader.application.self_study_service import SelfStudyService
from trader.domain.backtest.models import BacktestConfig
from trader.domain.engine.rules import EngineParams
from trader.domain.journal.context import (
    LearnedInsight,
    build_historical_risk_hint,
    classify_market_session,
    compute_excursions,
)
from trader.domain.journal.duel import compute_human_vs_system_duel, detect_behavioral_biases
from trader.domain.models import Candle, MarketType, Side, TradeRecord
from trader.domain.study.walk_forward import (
    StudyVariant,
    StudyVerdict,
    WalkForwardEvaluator,
    bayesian_shrink_expectancy,
    bayesian_shrink_win_rate,
)


def _synthetic_candles(
    count: int = 360,
    *,
    market: MarketType = MarketType.CRYPTO,
    symbol: str = "BTCUSDT",
    timeframe: str = "15m",
) -> list[Candle]:
    base_ms = 1_700_000_000_000
    step_ms = 900_000
    price = 40_000.0 if market is MarketType.CRYPTO else 1.0800
    scale = 120.0 if market is MarketType.CRYPTO else 0.0012
    out: list[Candle] = []
    for i in range(count):
        # Ondas con tendencias alternadas y volumen periódico para disparar señales
        drift = math.sin(i / 22.0) * scale * 0.8 + (scale * 0.15 if (i % 60) < 35 else -scale * 0.12)
        o = price
        c = max(0.01, o + drift)
        h = max(o, c) + scale * 0.55
        lo = min(o, c) - scale * 0.55
        vol = 30.0 if (i % 5 == 0) else 10.0
        out.append(
            Candle(
                market=market,
                symbol=symbol,
                timeframe=timeframe,
                open_time_ms=base_ms + i * step_ms,
                close_time_ms=base_ms + (i + 1) * step_ms - 1,
                open=o,
                high=h,
                low=lo,
                close=c,
                volume=vol,
                is_closed=True,
            )
        )
        price = c
    return out


def test_sqlite_idempotent_migration_origin_isolation_and_mae_mfe(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # 1) Crear tabla `trades` con esquema legacy (sin columnas Fase 3) y un trade previo
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE trades (
            trade_id TEXT PRIMARY KEY,
            market TEXT NOT NULL,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            side TEXT NOT NULL,
            origin TEXT NOT NULL,
            opened_at TEXT NOT NULL,
            closed_at TEXT,
            entry_price REAL NOT NULL,
            stop_loss REAL NOT NULL,
            take_profit REAL NOT NULL,
            exit_price REAL,
            pnl REAL,
            r_multiple REAL,
            execution_score INTEGER,
            notes TEXT NOT NULL DEFAULT '',
            before_screenshot TEXT,
            after_screenshot TEXT,
            indicators_json TEXT NOT NULL DEFAULT '{}'
        );
        INSERT INTO trades (
            trade_id, market, symbol, timeframe, side, origin, opened_at,
            entry_price, stop_loss, take_profit
        ) VALUES (
            'legacy-1', 'crypto', 'BTCUSDT', '15m', 'buy', 'manual',
            '2026-12-20T14:00:00+00:00', 50000.0, 49500.0, 51000.0
        );
        """
    )
    conn.commit()
    conn.close()

    # 2) Abrir SqliteStorageRepository dos veces: migración idempotente sin perder 'legacy-1'
    with SqliteStorageRepository(db_path) as repo:
        legacy = repo.get_trade("legacy-1")
        assert legacy is not None
        assert legacy.entry_price == 50_000.0

    with SqliteStorageRepository(db_path) as repo:
        svc = JournalService(repo=repo)
        # Trade manual BUY en sesión NY (14:00 UTC) con MAE/MFE exactos
        t_man = svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=98.0,
            take_profit=104.0,
            origin="manual",
            opened_at=datetime(2026, 12, 29, 14, 0, tzinfo=UTC),
            indicators_snapshot={"atr": 1.0, "adx": 28.5},
            strategy_group_id="impulso_rapido",
            regime="trending",
            mtf_trend="alcista",
            mtf_aligned=True,
        )
        assert t_man.session == "NY"
        assert t_man.hour_utc == 14
        closed_man = svc.close_trade(
            t_man.trade_id,
            exit_price=104.0,
            worst_price=99.0,  # retroceso 1.0 = 1.0 ATR = 0.5 R
            best_price=105.0,  # máximo favor 5.0 = 5.0 ATR = 2.5 R
        )
        assert closed_man.mae_atr == pytest.approx(1.0)
        assert closed_man.mfe_atr == pytest.approx(5.0)
        assert closed_man.mae_r == pytest.approx(0.5)
        assert closed_man.mfe_r == pytest.approx(2.5)

        # Trade SELL MAE/MFE exacto
        exc_sell = compute_excursions(
            side=Side.SELL,
            entry_price=100.0,
            stop_loss=102.0,
            worst_price=101.0,
            best_price=96.0,
            atr=2.0,
        )
        assert exc_sell.mae_atr == pytest.approx(0.5)
        assert exc_sell.mfe_atr == pytest.approx(2.0)
        assert exc_sell.mae_r == pytest.approx(0.5)
        assert exc_sell.mfe_r == pytest.approx(2.0)

        # Trade de Gimnasio (origin='gym') NO debe contaminar evaluate_day del Diario manual
        t_gym = svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=98.0,
            take_profit=104.0,
            origin="gym",
            opened_at=datetime(2026, 12, 29, 15, 0, tzinfo=UTC),
        )
        svc.close_trade(t_gym.trade_id, exit_price=98.0)

        day_review = svc.evaluate_day(date(2026, 12, 29))
        assert day_review.total_trades == 1
        assert day_review.win_rate == pytest.approx(100.0)
        assert len(svc.list_day_trades(date(2026, 12, 29), origin_filter="gym")) == 1
        assert classify_market_session(datetime(2026, 12, 29, 8, 0, tzinfo=UTC)) == "LONDRES"


def test_walk_forward_evaluator_bayesian_verdicts_and_forex_vwap_exclusion() -> None:
    # Suavizado Bayesiano: con pocas muestras encoge fuertemente hacia 0R / 50% WR
    assert bayesian_shrink_expectancy(1.0, 2, prior_weight=10.0) == pytest.approx(2.0 / 12.0)
    assert bayesian_shrink_expectancy(1.0, 100, prior_weight=10.0) > 0.90
    assert bayesian_shrink_win_rate(2, 2) < 65.0
    assert bayesian_shrink_win_rate(80, 100) > 75.0

    # Forex excluye flujo_intradia_vwap y separa 70% estudio / 30% examen a ciegas sin look-ahead
    fx_candles = _synthetic_candles(320, market=MarketType.FOREX, symbol="EURUSD", timeframe="15m")
    evaluator = WalkForwardEvaluator()
    report = evaluator.evaluate(
        fx_candles,
        market=MarketType.FOREX,
        engine_params=EngineParams(),
        backtest_config=BacktestConfig(warmup_candles=60),
        variants=(StudyVariant(1.5, 2.0),),
        min_study_trades=25,
        min_oos_trades=8,
    )
    assert report.total_candles == 320
    assert report.study_candles == int(320 * 0.70)
    assert report.oos_candles == 320 - report.study_candles
    assert all(r.strategy_group_id != "flujo_intradia_vwap" for r in report.results)
    assert all(
        r.verdict in (StudyVerdict.VALIDADO, StudyVerdict.SOBREAJUSTADO, StudyVerdict.MUESTRA_INSUFICIENTE)
        for r in report.results
    )


def test_spawn_subprocess_self_study_readonly_and_historical_risk_hint(tmp_path: Path) -> None:
    db_path = tmp_path / "study_spawn.db"
    candles = _synthetic_candles(260, market=MarketType.CRYPTO, symbol="BTCUSDT", timeframe="15m")

    with SqliteStorageRepository(db_path) as repo:
        repo.save_candles(candles)
        repo.flush()

        service = SelfStudyService(repo=repo, runner=SpawnStudyRunner(), db_path=db_path)
        progress_seen: list[int] = []
        report = service.run_and_persist(
            symbol="BTCUSDT",
            timeframe="15m",
            market=MarketType.CRYPTO,
            group_ids=("impulso_rapido", "cazador_rangos"),
            backtest_config=BacktestConfig(warmup_candles=50),
            variants=(StudyVariant(1.5, 2.0),),
            min_study_trades=1,
            min_oos_trades=1,
            on_progress=lambda pct, _msg: progress_seen.append(pct),
        )
        repo.flush()

        assert report.total_candles == 260
        assert len(report.results) == 2
        assert progress_seen and max(progress_seen) >= 50
        saved = repo.list_learned_insights(symbol="BTCUSDT", timeframe="15m")
        assert len(saved) >= 2

        # Guardar una ficha VALIDADO con >= 25 trades -> conecta HistoricalRiskHint y badge
        repo.save_learned_insights(
            [
                LearnedInsight(
                    symbol="BTCUSDT",
                    timeframe="15m",
                    strategy_group_id="impulso_rapido",
                    session="ALL",
                    regime="ALL",
                    verdict="VALIDADO",
                    study_trades=30,
                    oos_trades=12,
                    win_rate_oos=58.0,
                    profit_factor_oos=1.65,
                    expectancy_r_oos=0.38,
                    bayesian_r=0.29,
                    max_dd_oos=4.2,
                    mae_p75_atr=1.15,
                    mfe_p65_atr=2.60,
                    recommended_sl_atr=1.25,
                    recommended_rr=2.1,
                    updated_at=datetime.now(tz=UTC),
                    summary="Validado en NY",
                )
            ]
        )
        repo.flush()

        journal = JournalService(repo=repo)
        hint = journal.historical_risk_hint_for(
            symbol="BTCUSDT",
            timeframe="15m",
            strategy_group_id="impulso_rapido",
        )
        assert hint is not None
        assert hint.sample_size == 42
        assert hint.sl_atr_mult == pytest.approx(1.25)
        assert "Auto-Estudio" in hint.note

        badge = service.validated_badge_for("BTCUSDT", "15m", "impulso_rapido")
        assert badge is not None
        assert "Validado por Auto-Estudio" in badge

        # Constructor puro build_historical_risk_hint exige mínimo 20 muestras
        assert build_historical_risk_hint(winner_mae_atrs=[1.0] * 10, winner_mfe_atrs=[2.0] * 10, total_samples=10) is None
        h_man = build_historical_risk_hint(winner_mae_atrs=[1.1] * 25, winner_mfe_atrs=[2.5] * 25, total_samples=25)
        assert h_man is not None and h_man.sample_size == 25


def test_gym_service_hides_future_candles_auto_closes_and_isolates_origin(tmp_path: Path) -> None:
    candles = _synthetic_candles(120, market=MarketType.CRYPTO, symbol="BTCUSDT", timeframe="5m")
    with SqliteStorageRepository(tmp_path / "gym.db") as repo:
        repo.save_candles(candles)
        repo.flush()
        journal = JournalService(repo=repo)
        gym = GymService(repo=repo, journal=journal, engine_params=EngineParams())

        remaining = gym.start_session(
            symbol="BTCUSDT",
            timeframe="5m",
            group_id="impulso_rapido",
            warmup_bars=40,
        )
        assert remaining == 80
        # Estrictamente ocultas las 80 velas futuras
        assert len(gym.visible_candles()) == 40
        assert gym.visible_candles()[-1].open_time_ms == candles[39].open_time_ms

        # Abrir operación de práctica con TP muy cercano para probar auto-cierre y origin='gym'
        cur = gym.current_candle()
        assert cur is not None
        t = gym.enter_trade(
            Side.BUY,
            stop_loss=cur.close - 5000.0,
            take_profit=cur.close + 0.01,
        )
        assert t.origin == "gym"

        step = gym.step_one()
        assert len(gym.visible_candles()) == 41
        # Si la siguiente vela superó +0.01 se auto-cierra; si bajó, avanzamos hasta cierre
        tries = 0
        while gym.open_trade is not None and not step.finished and tries < 30:
            step = gym.step_one()
            tries += 1
        if gym.open_trade is not None:
            gym.close_open_trade()

        note = gym.pass_signal("Poco volumen")
        assert note.reason == "Poco volumen"

        summary = gym.session_summary()
        assert summary.total_trades == 1
        assert summary.passes_count == 1

        # Verificar que el trade gym NO contamina evaluate_day manual
        t_day = t.opened_at.date()
        assert journal.evaluate_day(t_day).total_trades == 0
        assert len(journal.list_day_trades(t_day, origin_filter="gym")) == 1

        # Verificar reset seguro del Modo Gimnasio: borra solo origin='gym' y deja manual intacto
        t_man = journal.open_trade(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="5m",
            side=Side.BUY,
            entry_price=40_000.0,
            stop_loss=39_500.0,
            take_profit=41_000.0,
            origin="manual",
            opened_at=t.opened_at,
        )
        deleted = journal.reset_gym_history()
        gym.reset_session()
        assert deleted == 1
        assert not gym.active
        assert len(journal.list_day_trades(t_day, origin_filter="gym")) == 0
        assert repo.get_trade(t_man.trade_id) is not None


def test_human_vs_system_duel_and_behavioral_bias_detector() -> None:
    def _mk_trade(
        tid: str,
        origin: str,
        r_mult: float,
        *,
        session: str = "LONDRES",
        hour_utc: int = 9,
        regime: str = "trending",
        mtf_aligned: bool = True,
        tags: tuple[str, ...] = (),
        mae_r: float = 0.4,
        mfe_r: float = 1.8,
    ) -> TradeRecord:
        dt = datetime(2026, 12, 28, hour_utc, 0, tzinfo=UTC)
        return TradeRecord(
            trade_id=tid,
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="15m",
            side=Side.BUY,
            origin=origin,
            opened_at=dt,
            closed_at=dt,
            entry_price=100.0,
            stop_loss=98.0,
            take_profit=104.0,
            exit_price=100.0 + r_mult * 2.0,
            pnl=r_mult * 100.0,
            r_multiple=r_mult,
            execution_score=4 if not tags else 2,
            error_tags=tags,
            session=session,
            hour_utc=hour_utc,
            regime=regime,
            mtf_aligned=mtf_aligned,
            mae_r=mae_r,
            mfe_r=mfe_r,
        )

    trades = [
        # Manual gana fuerte en LONDRES (+1.5R, +1.0R)
        _mk_trade("m1", "manual", 1.5, session="LONDRES", hour_utc=9),
        _mk_trade("m2", "manual", 1.0, session="LONDRES", hour_utc=10),
        # Manual pierde en NY entrando contra MTF / RANGING y con FOMO + Moví el SL
        _mk_trade("m3", "manual", -1.0, session="NY", hour_utc=15, regime="ranging", mtf_aligned=False, tags=("FOMO", "Moví el SL")),
        _mk_trade("m4", "manual", -1.0, session="NY", hour_utc=15, regime="ranging", mtf_aligned=False, tags=("Sobreoperar", "Moví el SL")),
        # Sistema Paper en LONDRES rinde menos que humano (+0.2R, +0.2R)
        _mk_trade("p1", "paper_signal", 0.2, session="LONDRES", hour_utc=9),
        _mk_trade("p2", "paper_signal", 0.2, session="LONDRES", hour_utc=10),
        # Trade de Gimnasio debe ser ignorado en el duelo
        _mk_trade("g1", "gym", -5.0, session="LONDRES", hour_utc=9),
    ]

    duel = compute_human_vs_system_duel(trades)
    assert duel.manual.closed_trades == 4
    assert duel.system.closed_trades == 2
    assert any("LONDRES" in d for d in duel.diagnostics)
    assert any("contra MTF" in d or "RANGING" in d for d in duel.diagnostics)

    biases = detect_behavioral_biases(trades, current_hour_utc=15)
    codes = {b.code for b in biases}
    assert "revenge_fomo_streak" in codes
    assert "repeated_sl_widening" in codes
    assert "vulnerable_hour" in codes
