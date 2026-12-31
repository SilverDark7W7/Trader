"""Pruebas unitarias e integración del Auxiliar Chartista (detectores causales, cero look-ahead,
paridad de broker, aislamiento, cuarentena/ascenso/descenso y Auto-Estudio Walk-Forward)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trader.adapters.ml.scorer import BayesianLogisticScorer
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.autopilot_service import AutoPilotService
from trader.application.chartist_assistant import ChartistAssistantService
from trader.application.journal_service import JournalService
from trader.application.learning_service import LearningService
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.application.shadow_tracker import ShadowTracker
from trader.config import UiPreferences, load_ui_preferences, save_ui_preferences
from trader.domain.analysis.chartist import (
    CHARTIST_PATTERN_IDS,
    ChartistDetectorEngine,
    ChartistSignal,
)
from trader.domain.backtest.models import BacktestConfig
from trader.domain.backtest.simulator import run_chartist_backtest
from trader.domain.events import (
    CandleUpdated,
    ChartistNotice,
    SignalConfirmed,
)
from trader.domain.learning.chartist_lifecycle import (
    ChartistLifecycleConfig,
    evaluate_chartist_lifecycle,
)
from trader.domain.learning.models import AutoPilotConfig, ShadowTrade
from trader.domain.models import Candle, MarketType, Side, SignalSnapshot, SignalStage
from trader.domain.study.walk_forward import WalkForwardEvaluator


def _c(
    idx: int,
    o: float,
    h: float,
    lo: float,
    c: float,
    vol: float = 100.0,
    *,
    symbol: str = "SOLUSDT",
    timeframe: str = "15m",
    market: MarketType = MarketType.CRYPTO,
    is_closed: bool = True,
) -> Candle:
    t0 = 1_700_000_000_000 + idx * 900_000
    return Candle(
        market=market,
        symbol=symbol,
        timeframe=timeframe,
        open_time_ms=t0,
        close_time_ms=t0 + 899_999,
        open=o,
        high=h,
        low=lo,
        close=c,
        volume=vol,
        is_closed=is_closed,
    )


def _warmup_candles(n: int = 20, base: float = 100.0, step_rng: float = 1.0) -> list[Candle]:
    """Velas neutras para calentar ATR ~ 1.0 sin disparar patrones."""
    out: list[Candle] = []
    for i in range(n):
        d = 0.2 if i % 2 == 0 else -0.2
        o = base
        c = base + d
        h = max(o, c) + step_rng * 0.4
        lo = min(o, c) - step_rng * 0.4
        out.append(_c(i, o, h, lo, c, 100.0))
    return out


def test_six_chartist_detectors_positive_negative_and_zero_intrabar_repaint() -> None:
    """Los 6 detectores reconocen sus patrones sintéticos claros, ignoran is_closed=False y no dan falsos positivos en plano."""
    # 0) Vela abierta (is_closed=False) -> siempre [] (0 µs / 0 repaint)
    det0 = ChartistDetectorEngine()
    for wc in _warmup_candles(20):
        det0.on_closed_candle(wc)
    assert det0.on_closed_candle(_c(20, 99.0, 105.0, 98.0, 104.0, is_closed=False)) == []

    # 1) chartist_engulfing (alcista)
    det1 = ChartistDetectorEngine()
    for wc in _warmup_candles(20):
        det1.on_closed_candle(wc)
    det1.on_closed_candle(_c(20, 100.3, 100.5, 99.7, 99.8))  # bajista pequeña
    sigs1 = det1.on_closed_candle(_c(21, 99.7, 101.2, 99.6, 101.1), allowed_patterns=frozenset({"chartist_engulfing"}))
    assert len(sigs1) == 1 and sigs1[0].pattern_id == "chartist_engulfing" and sigs1[0].direction is Side.BUY
    # Negativo: cuerpo pequeño < 0.6*ATR no dispara
    assert det1.on_closed_candle(_c(22, 101.1, 101.2, 100.9, 101.0), allowed_patterns=frozenset({"chartist_engulfing"})) == []

    # 2) chartist_pinbar (Martillo alcista y Shooting Star bajista)
    det2 = ChartistDetectorEngine()
    for wc in _warmup_candles(20):
        det2.on_closed_candle(wc)
    # Martillo: rango 2.0, mecha inferior 1.7, cuerpo 0.2, cierre cerca del techo
    sigs2_buy = det2.on_closed_candle(_c(20, 99.8, 100.0, 98.0, 99.95), allowed_patterns=frozenset({"chartist_pinbar"}))
    assert len(sigs2_buy) == 1 and sigs2_buy[0].direction is Side.BUY
    # Shooting Star: mecha superior 1.8, cuerpo 0.2, cierre cerca del fondo
    sigs2_sell = det2.on_closed_candle(_c(21, 100.2, 102.0, 100.0, 100.05), allowed_patterns=frozenset({"chartist_pinbar"}))
    assert len(sigs2_sell) == 1 and sigs2_sell[0].direction is Side.SELL

    # 3) chartist_inside_breakout
    det3 = ChartistDetectorEngine()
    for wc in _warmup_candles(20):
        det3.on_closed_candle(wc)
    det3.on_closed_candle(_c(20, 100.0, 101.5, 99.0, 100.5))  # vela madre amplia (rng 2.5)
    det3.on_closed_candle(_c(21, 100.2, 100.8, 99.9, 100.4))  # inside bar comprimida
    sigs3 = det3.on_closed_candle(_c(22, 100.5, 102.2, 100.4, 102.0), allowed_patterns=frozenset({"chartist_inside_breakout"}))
    assert len(sigs3) == 1 and sigs3[0].pattern_id == "chartist_inside_breakout" and sigs3[0].direction is Side.BUY

    # 4) chartist_three_drive (Tres Soldados Blancos)
    det4 = ChartistDetectorEngine()
    for wc in _warmup_candles(20):
        det4.on_closed_candle(wc)
    det4.on_closed_candle(_c(20, 100.0, 101.05, 99.9, 101.0))
    det4.on_closed_candle(_c(21, 100.7, 101.85, 100.6, 101.8))
    sigs4 = det4.on_closed_candle(_c(22, 101.5, 102.75, 101.4, 102.7), allowed_patterns=frozenset({"chartist_three_drive"}))
    assert len(sigs4) == 1 and sigs4[0].pattern_id == "chartist_three_drive" and sigs4[0].direction is Side.BUY

    # 5) chartist_flag_pennant (mástil alcista >= 2.5×ATR en 6 velas + pausa comprimida 6 velas vol bajo + ruptura)
    det5 = ChartistDetectorEngine()
    idx = 0
    for wc in _warmup_candles(20):
        det5.on_closed_candle(wc)
        idx += 1
    # Mástil: sube de 100 -> 106 en 6 velas con volumen 220 y rango ~1.3
    p = 100.0
    for _ in range(6):
        det5.on_closed_candle(_c(idx, p, p + 1.2, p - 0.1, p + 1.0, vol=220.0))
        p += 1.0
        idx += 1
    # Pausa ordenada: 6 velas retrocediendo suavemente (106 -> 104.8, ~20% del mástil) con rango 0.45 y vol 70
    for _ in range(6):
        det5.on_closed_candle(_c(idx, p, p + 0.15, p - 0.30, p - 0.20, vol=70.0))
        p -= 0.20
        idx += 1
    # Vela de ruptura al cierre por encima del máximo de la pausa (~106.15)
    sigs5 = det5.on_closed_candle(_c(idx, p, 106.8, p - 0.1, 106.6, vol=260.0), allowed_patterns=frozenset({"chartist_flag_pennant"}))
    assert len(sigs5) == 1 and sigs5[0].pattern_id == "chartist_flag_pennant" and sigs5[0].direction is Side.BUY

    # 6) chartist_double_top_bottom (Doble Techo causal con pivotes SwingDetector t+k y ruptura de neckline)
    det6 = ChartistDetectorEngine(swing_k=2)
    idx = 0
    for wc in _warmup_candles(20, base=100.0, step_rng=0.8):
        det6.on_closed_candle(wc)
        idx += 1
    # Secuencia explícita: subida -> Pico 1 (105.0) -> Valle/Neckline (101.5) -> Pico 2 (104.95) -> baja y rompe 101.5
    path_prices = [
        101.0, 102.5, 104.0, 105.0, 103.8, 102.6, 101.5, 102.7, 104.0, 104.95, 103.8, 102.6, 101.9, 100.8
    ]
    found_dt: list[ChartistSignal] = []
    for pr in path_prices:
        c = _c(idx, pr - 0.1, pr + 0.2, pr - 0.2, pr, vol=120.0)
        found_dt.extend(det6.on_closed_candle(c, allowed_patterns=frozenset({"chartist_double_top_bottom"})))
        idx += 1
    assert len(found_dt) == 1
    assert found_dt[0].pattern_id == "chartist_double_top_bottom"
    assert found_dt[0].direction is Side.SELL


def test_chartist_zero_lookahead_future_candles_never_alter_past_detections() -> None:
    """Prueba estricta de cero look-ahead: agregar 30 velas futuras salvajes jamás altera detecciones previas."""
    series: list[Candle] = list(_warmup_candles(20))
    # Mezcla de impulsos, pinbar, engulfing, doble techo
    extra_specs = [
        (100.3, 100.5, 99.7, 99.8),
        (99.7, 101.3, 99.6, 101.2),  # engulfing
        (101.2, 102.5, 101.1, 102.4),
        (102.0, 103.4, 101.9, 103.3),
        (103.0, 104.4, 102.9, 104.3),  # three drive
        (104.2, 104.4, 102.1, 104.35),  # pinbar
        (104.3, 105.0, 103.5, 104.0),
        (104.0, 104.5, 102.5, 103.0),
        (103.0, 103.6, 102.0, 102.2),
        (102.2, 104.8, 102.1, 104.7),
    ]
    for k, (o, h, lo, cl) in enumerate(extra_specs, start=20):
        series.append(_c(k, o, h, lo, cl, vol=140.0))

    det_short = ChartistDetectorEngine()
    res_short: list[tuple[int, list[ChartistSignal]]] = []
    for i, c in enumerate(series):
        res_short.append((i, det_short.on_closed_candle(c)))

    # Ahora construimos una serie extendida con 30 velas futuras extremas
    extended = list(series)
    for j in range(30):
        base = 105.0 + (20.0 if j % 2 == 0 else -25.0)
        extended.append(_c(len(series) + j, base, base + 8.0, base - 8.0, base + 3.0, vol=900.0))

    det_long = ChartistDetectorEngine()
    res_long_prefix: list[tuple[int, list[ChartistSignal]]] = []
    for i, c in enumerate(extended):
        sigs = det_long.on_closed_candle(c)
        if i < len(series):
            res_long_prefix.append((i, sigs))

    assert res_short == res_long_prefix


def test_chartist_broker_parity_spot_blocks_sell_and_futures_produces_sized_order(tmp_path: Path) -> None:
    """Paridad de broker: SELL del Auxiliar se rechaza en crypto_spot y genera SizedOrder exacto en crypto_futures."""
    with SqliteStorageRepository(tmp_path / "ch_broker.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "ch_broker.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append, fee_bps_per_side=10.0, spread_bps=2.0)

        # 1) Perfil Crypto Spot (allow_short=False) -> bloquea SELL chartista y emite ChartistNotice(blocked)
        paper_spot = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                fee_bps_per_side=10.0,
                spread_bps=2.0,
                broker_profile="crypto_spot",
                max_leverage=1.0,
                allow_short=False,
                min_notional_usd=10.0,
                min_sl_pct=0.15,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        auto_spot = AutoPilotService(
            paper_trader=paper_spot,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(allow_playbook_switch=False),
            publish=events.append,
        )
        ch_spot = ChartistAssistantService(
            paper_trader=paper_spot,
            autopilot=auto_spot,
            learning=learning,
            shadow_tracker=shadow,
            repo=repo,
            publish=events.append,
            enabled=True,
            allow_execution=False,
        )
        for wc in _warmup_candles(20):
            ch_spot.handle(CandleUpdated(wc, wc.close_time_ms))
        # Shooting Star bajista (SELL)
        bear_pin = _c(20, 100.2, 102.0, 100.0, 100.05)
        ch_spot.handle(CandleUpdated(bear_pin, bear_pin.close_time_ms))
        blocked = [e for e in events if isinstance(e, ChartistNotice) and e.kind == "blocked"]
        assert len(blocked) >= 1
        assert "Cortos (SELL) no permitidos en Spot" in blocked[-1].message
        assert "SOLUSDT" not in paper_spot.open_positions

        # 2) Perfil Crypto Futuros (allow_short=True, 5x, min $5) -> acepta SELL y manda a Sombra en cuarentena
        events.clear()
        paper_fut = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                fee_bps_per_side=5.0,
                spread_bps=2.0,
                broker_profile="crypto_futures",
                max_leverage=5.0,
                allow_short=True,
                min_notional_usd=5.0,
                min_sl_pct=0.15,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        auto_fut = AutoPilotService(
            paper_trader=paper_fut,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(allow_playbook_switch=False),
            publish=events.append,
        )
        ch_fut = ChartistAssistantService(
            paper_trader=paper_fut,
            autopilot=auto_fut,
            learning=learning,
            shadow_tracker=shadow,
            repo=repo,
            publish=events.append,
            enabled=True,
            allow_execution=False,
        )
        for wc in _warmup_candles(20):
            ch_fut.handle(CandleUpdated(wc, wc.close_time_ms))
        ch_fut.handle(CandleUpdated(bear_pin, bear_pin.close_time_ms))
        sh_notices = [e for e in events if isinstance(e, ChartistNotice) and e.kind == "shadow"]
        assert len(sh_notices) >= 1
        assert shadow.open_count("SOLUSDT") >= 1
        assert "SOLUSDT" not in paper_fut.open_positions  # Cuarentena jamás abre Paper


def test_chartist_full_lifecycle_quarantine_promotion_isolation_risk_guards_and_demotion(tmp_path: Path) -> None:
    """Ciclo completo: SHADOW_ONLY -> ascenso VALIDADO_ACTIVO -> respeta candados Bloque 1 y sistema principal -> descenso por Drift/racha."""
    # Preferencias centralizadas (enabled=True, allow_execution=True solo para patrones VALIDADO)
    p_path = tmp_path / "ch_prefs.json"
    d_prefs = UiPreferences()
    assert d_prefs.chartist_assistant_enabled is True
    assert d_prefs.chartist_assistant_allow_execution is True
    save_ui_preferences(UiPreferences(chartist_assistant_enabled=True, chartist_assistant_allow_execution=True), p_path)
    assert load_ui_preferences(p_path).chartist_assistant_allow_execution is True

    # Verificación pura de evaluate_chartist_lifecycle
    st0 = evaluate_chartist_lifecycle(
        market=MarketType.CRYPTO,
        timeframe="15m",
        pattern_id="chartist_engulfing",
        previous_state="SHADOW_ONLY",
        sample_size=12,
        net_expectancy_r=0.40,
        probability_tp=0.65,
    )
    assert st0.state == "SHADOW_ONLY"

    st1 = evaluate_chartist_lifecycle(
        market=MarketType.CRYPTO,
        timeframe="15m",
        pattern_id="chartist_engulfing",
        previous_state="SHADOW_ONLY",
        sample_size=22,
        net_expectancy_r=0.35,
        probability_tp=0.60,
        drift_state="HEALTHY",
    )
    assert st1.state == "VALIDADO_ACTIVO" and st1.changed_from == "SHADOW_ONLY"

    st2 = evaluate_chartist_lifecycle(
        market=MarketType.CRYPTO,
        timeframe="15m",
        pattern_id="chartist_engulfing",
        previous_state="VALIDADO_ACTIVO",
        sample_size=27,
        net_expectancy_r=0.25,
        probability_tp=0.58,
        drift_state="DRIFT_DETECTED",
    )
    assert st2.state == "SHADOW_ONLY" and st2.changed_from == "VALIDADO_ACTIVO"
    assert "degradado a Modo Sombra por Drift" in st2.reason

    # Integración completa con AutoPilotService + PaperTrader + aislamiento de Impulso Rápido
    with SqliteStorageRepository(tmp_path / "ch_life.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                fee_bps_per_side=5.0,
                spread_bps=2.0,
                broker_profile="crypto_futures",
                max_leverage=5.0,
                allow_short=True,
                min_notional_usd=5.0,
                min_sl_pct=0.15,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "ch_life.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append, fee_bps_per_side=5.0, spread_bps=2.0)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(
                allow_playbook_switch=False,
                fee_bps_per_side=5.0,
                spread_bps=2.0,
                max_friction_r=0.35,
            ),
            publish=events.append,
        )
        auto.set_enabled(True)
        chartist = ChartistAssistantService(
            paper_trader=paper,
            autopilot=auto,
            learning=learning,
            shadow_tracker=shadow,
            repo=repo,
            publish=events.append,
            enabled=True,
            allow_execution=True,
            lifecycle_config=ChartistLifecycleConfig(min_samples_promote=20, min_net_expectancy_r=0.05, min_probability_tp=0.52),
        )

        # Sembrar 22 sombras netas ganadoras (~64% WR, +0.85R neto) de chartist_engulfing en Cripto 15m
        base_dt = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
        for i in range(22):
            won = i % 3 != 0
            repo.save_shadow_trade(
                ShadowTrade(
                    shadow_id=f"sh-eng-{i}",
                    symbol="SOLUSDT",
                    timeframe="15m",
                    strategy_group_id="chartist_engulfing",
                    side=Side.BUY,
                    entry_price=100.0,
                    stop_loss=99.0,
                    take_profit=102.0,
                    probability_tp=0.60,
                    rejection_reason="cuarentena",
                    opened_at=base_dt + timedelta(hours=i),
                    resolved_at=base_dt + timedelta(hours=i, minutes=30),
                    hit_level="TP" if won else "SL",
                    r_multiple=1.88 if won else -1.12,
                    regime="trending",
                    session="NY",
                    mtf_aligned=True,
                )
            )
        repo.flush()

        # 1) Aislamiento: si Impulso Rápido ya abrió en SOLUSDT, el Auxiliar JAMÁS pisa esa operación (pasa a Sombra)
        main_sig = SignalConfirmed(
            signal=SignalSnapshot(
                symbol="SOLUSDT",
                timeframe="15m",
                stage=SignalStage.CONFIRMED,
                side=Side.BUY,
                confluences=4,
                max_confluences=4,
                price=100.0,
                timestamp_ms=1_700_000_000_000,
                indicators={"atr": 1.0, "stop_suggest": 98.5, "target_suggest": 103.0},
            )
        )
        auto.handle(main_sig)
        assert "SOLUSDT" in paper.open_positions
        main_trade_id = paper.open_positions["SOLUSDT"].trade_id

        for wc in _warmup_candles(20):
            chartist.handle(CandleUpdated(wc, wc.close_time_ms))
        chartist.handle(CandleUpdated(_c(20, 100.3, 100.5, 99.7, 99.8), _c(20, 100.3, 100.5, 99.7, 99.8).close_time_ms))
        eng = _c(21, 99.7, 101.2, 99.6, 101.1)
        chartist.handle(CandleUpdated(eng, eng.close_time_ms))
        # Ascendió a VALIDADO_ACTIVO, pero respetó la posición del sistema principal en SOLUSDT
        assert chartist.pattern_state(MarketType.CRYPTO, "15m", "chartist_engulfing") == "VALIDADO_ACTIVO"
        assert paper.open_positions["SOLUSDT"].trade_id == main_trade_id
        assert any(isinstance(e, ChartistNotice) and e.kind == "promoted" for e in events)
        assert any(isinstance(e, ChartistNotice) and e.kind == "blocked" and "máx. 1 por símbolo" in e.message for e in events)

        # 2) En otro par libre (ETHUSDT), estando VALIDADO_ACTIVO y allow_execution=True -> ejecuta SizedOrder en Paper!
        for wc in _warmup_candles(20):
            wc_eth = _c(
                int((wc.open_time_ms - 1_700_000_000_000) / 900_000),
                wc.open,
                wc.high,
                wc.low,
                wc.close,
                symbol="ETHUSDT",
            )
            chartist.handle(CandleUpdated(wc_eth, wc_eth.close_time_ms))
        prev_eth = _c(20, 100.3, 100.5, 99.7, 99.8, symbol="ETHUSDT")
        eng_eth = _c(21, 99.7, 101.2, 99.6, 101.1, symbol="ETHUSDT")
        chartist.handle(CandleUpdated(prev_eth, prev_eth.close_time_ms))
        chartist.handle(CandleUpdated(eng_eth, eng_eth.close_time_ms))
        assert "ETHUSDT" in paper.open_positions
        assert paper.open_positions["ETHUSDT"].strategy_group_id == "chartist_engulfing"
        assert any(isinstance(e, ChartistNotice) and e.kind == "executed" and e.symbol == "ETHUSDT" for e in events)

        # 3) Degradación automática al inyectar Drift -> vuelve a SHADOW_ONLY con aviso claro
        chartist.set_pattern_drift_state(MarketType.CRYPTO, "15m", "chartist_engulfing", "DRIFT_DETECTED")
        assert chartist.pattern_state(MarketType.CRYPTO, "15m", "chartist_engulfing") == "SHADOW_ONLY"
        demoted = [e for e in events if isinstance(e, ChartistNotice) and e.kind == "demoted"]
        assert len(demoted) == 1
        assert "degradado a Modo Sombra por Drift" in demoted[0].message


def test_chartist_walk_forward_auto_study_with_broker_rules() -> None:
    """Auto-Estudio evalúa los 6 patrones del Auxiliar con comisiones reales y reglas de broker."""
    # Generar 260 velas sintéticas variadas para ejercitar todos los detectores en Walk-Forward
    candles: list[Candle] = []
    p = 100.0
    for i in range(260):
        cyc = i % 16
        if cyc in (0, 1, 2):
            o, c = p, p + 0.9
            h, lo = c + 0.15, o - 0.1
        elif cyc == 3:
            o, c = p, p - 0.4
            h, lo = o + 0.2, c - 0.2
        elif cyc == 4:
            o, c = p - 0.45, p + 1.1  # engulfing
            h, lo = c + 0.1, o - 0.1
        elif cyc == 8:
            o, c = p, p + 0.1  # martillo
            h, lo = c + 0.1, o - 2.2
        elif cyc in (11, 12, 13):
            o, c = p, p - 0.85
            h, lo = o + 0.1, c - 0.15
        else:
            o, c = p, p + (0.25 if i % 2 == 0 else -0.25)
            h, lo = max(o, c) + 0.4, min(o, c) - 0.4
        candles.append(_c(i, o, h, lo, c, vol=100.0 + (i % 5) * 20.0))
        p = max(50.0, c)

    # En crypto_spot (allow_short=False), ningún trade simulado puede ser SELL
    res_spot = run_chartist_backtest(
        candles,
        "chartist_engulfing",
        config=BacktestConfig(initial_capital=1_000.0, commission_bps=10.0, spread_bps=2.0, warmup_candles=30),
        broker_profile="crypto_spot",
    )
    assert all(t.side is Side.BUY for t in res_spot.trades)

    # WalkForwardEvaluator acepta los 6 patrones chartistas y genera insights por cada uno
    wf = WalkForwardEvaluator().evaluate(
        candles,
        market=MarketType.CRYPTO,
        group_ids=CHARTIST_PATTERN_IDS,
        backtest_config=BacktestConfig(initial_capital=1_000.0, commission_bps=5.0, spread_bps=2.0, warmup_candles=30),
        min_study_trades=3,
        min_oos_trades=1,
        broker_profile="crypto_futures",
    )
    assert len(wf.results) == 10
    assert {r.strategy_group_id for r in wf.results} == set(CHARTIST_PATTERN_IDS)


def test_chartist_warmup_history_enables_detection_on_very_first_live_candle(tmp_path: Path) -> None:
    """Regresión: warmup_history pre-calienta ATR/SwingDetector para detectar patrones desde la 1ª vela cerrada en vivo."""
    with SqliteStorageRepository(tmp_path / "ch_warmup.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=1_000.0, risk_per_trade_pct=1.0),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "ch_warmup.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(allow_playbook_switch=False),
            publish=events.append,
        )
        ch = ChartistAssistantService(
            paper_trader=paper,
            autopilot=auto,
            learning=learning,
            shadow_tracker=shadow,
            repo=repo,
            publish=events.append,
            enabled=True,
            allow_execution=False,
        )

        # Pre-calentar con 25 velas históricas cerradas -> NO dispara alertas ni sombras viejas
        hist = _warmup_candles(25)
        n_warm = ch.warmup_history("SOLUSDT", "15m", hist)
        assert n_warm == 25
        assert shadow.open_count("SOLUSDT") == 0

        # En la PRIMERA vela cerrada en vivo (martillo rojo alcista como el de la captura), detecta al instante!
        red_hammer = _c(25, 100.0, 100.05, 98.0, 99.85, timeframe="15m")  # mecha inf 1.85 >> 2× cuerpo (0.15)
        ch.handle(CandleUpdated(red_hammer, red_hammer.close_time_ms))
        notices = [e for e in events if isinstance(e, ChartistNotice) and e.pattern_id == "chartist_pinbar"]
        assert len(notices) == 1
        assert shadow.open_count("SOLUSDT") == 1


def test_four_additional_chartist_detectors_star_doji_triangle_and_hch() -> None:
    """Detectores 7–10: Estrella Mañana/Tarde, Doji con confirmación, Triángulo y Hombro-Cabeza-Hombro."""
    # 7) Estrella de la Mañana (alcista en 3 velas)
    det7 = ChartistDetectorEngine()
    for wc in _warmup_candles(20):
        det7.on_closed_candle(wc)
    det7.on_closed_candle(_c(20, 100.0, 100.1, 98.5, 98.6))   # bajista fuerte (cuerpo 1.4)
    det7.on_closed_candle(_c(21, 98.55, 98.7, 98.35, 98.62)) # estrella pequeña (cuerpo 0.07)
    sigs7 = det7.on_closed_candle(
        _c(22, 98.65, 99.9, 98.6, 99.8),
        allowed_patterns=frozenset({"chartist_morning_evening_star"}),
    )
    assert len(sigs7) == 1 and sigs7[0].direction is Side.BUY

    # 8) Doji de indecisión con confirmación alcista al cierre
    det8 = ChartistDetectorEngine()
    for wc in _warmup_candles(20):
        det8.on_closed_candle(wc)
    det8.on_closed_candle(_c(20, 100.0, 100.6, 99.4, 100.05))  # Doji: rango 1.2, cuerpo 0.05 (4%)
    sigs8 = det8.on_closed_candle(
        _c(21, 100.1, 101.3, 100.0, 101.2),
        allowed_patterns=frozenset({"chartist_doji_reversal"}),
    )
    assert len(sigs8) == 1 and sigs8[0].direction is Side.BUY

    # 9) Ruptura de Triángulo causal (compresión progresiva de 16 velas + ruptura al cierre)
    det9 = ChartistDetectorEngine()
    idx = 0
    for wc in _warmup_candles(20, base=100.0, step_rng=0.8):
        det9.on_closed_candle(wc)
        idx += 1
    # 1ª mitad (8 velas): rango amplio 98.5 .. 101.5 (span 3.0)
    for k in range(8):
        if k % 2 == 0:
            det9.on_closed_candle(_c(idx, 99.5, 101.5, 99.0, 101.0))
        else:
            det9.on_closed_candle(_c(idx, 100.8, 101.0, 98.5, 99.2))
        idx += 1
    # 2ª mitad (8 velas): rango comprimido 99.6 .. 100.4 (span 0.8 <= 65% de 3.0)
    for k in range(8):
        if k % 2 == 0:
            det9.on_closed_candle(_c(idx, 99.9, 100.4, 99.7, 100.2))
        else:
            det9.on_closed_candle(_c(idx, 100.2, 100.3, 99.6, 99.8))
        idx += 1
    sigs9 = det9.on_closed_candle(
        _c(idx, 100.2, 101.6, 100.1, 101.4),
        allowed_patterns=frozenset({"chartist_triangle_breakout"}),
    )
    assert len(sigs9) == 1 and sigs9[0].direction is Side.BUY

    # 10) Hombro-Cabeza-Hombro bajista causal (3 Swing Highs confirmados + ruptura de cuello)
    det10 = ChartistDetectorEngine(swing_k=2)
    idx = 0
    for wc in _warmup_candles(20, base=100.0, step_rng=0.8):
        det10.on_closed_candle(wc)
        idx += 1
    hch_path = [
        101.0, 102.5, 104.0, 102.8, 101.5,  # Hombro izq (104.0) + valle 1 (101.5)
        103.0, 105.0, 106.2, 104.8, 103.0, 101.6,  # Cabeza (106.2) + valle 2 (101.6)
        102.9, 104.1, 103.0, 102.0, 101.7, 100.5,  # Hombro der (104.1) + ruptura cuello (~101.55)
    ]
    found_hch: list[ChartistSignal] = []
    for pr in hch_path:
        c = _c(idx, pr - 0.1, pr + 0.2, pr - 0.2, pr)
        found_hch.extend(det10.on_closed_candle(c, allowed_patterns=frozenset({"chartist_head_shoulders"})))
        idx += 1
    assert len(found_hch) == 1 and found_hch[0].direction is Side.SELL


def test_directional_edge_blocks_losing_side_and_allows_winning_side(tmp_path: Path) -> None:
    """Separa aprendizaje COMPRA vs VENTA: un patrón ganador en COMPRA y perdedor en VENTA bloquea VENTA."""
    from trader.domain.learning.chartist_lifecycle import evaluate_directional_edge

    edge_buy = evaluate_directional_edge(
        side=Side.BUY,
        side_net_rs=(1.5, 1.5, 1.5, -1.0, 1.5, 1.5, 1.5, -1.0, 1.5, 1.5),
    )
    edge_sell = evaluate_directional_edge(
        side=Side.SELL,
        side_net_rs=(-1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.5),
    )
    assert edge_buy.edge_ok is True
    assert edge_sell.edge_ok is False

    # Integración en ChartistAssistantService: patrón globalmente VALIDADO pero perdedor en SELL -> bloquea SELL
    with SqliteStorageRepository(tmp_path / "ch_dir.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                broker_profile="crypto_futures_1x",
                max_leverage=1.0,
                allow_short=True,
                min_notional_usd=5.0,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "ch_dir.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(allow_playbook_switch=False, min_probability=0.52),
            publish=events.append,
        )
        auto.set_enabled(True)
        ch = ChartistAssistantService(
            paper_trader=paper,
            autopilot=auto,
            learning=learning,
            shadow_tracker=shadow,
            repo=repo,
            publish=events.append,
            enabled=True,
            allow_execution=True,
        )

        # Intercalar cronológicamente 20 BUY ganadores (+1.8R) y 10 SELL perdedores (-1.0R)
        # Globalmente: 30 cierres, WR=67%, E[R]=+0.87R y ventana reciente positiva -> VALIDADO_ACTIVO
        # Pero lado SELL separado: n=10, E[R]=-1.00R -> side_edge_ok=False!
        base_dt = datetime.now(tz=UTC) - timedelta(hours=5)
        for cycle in range(10):
            for k in range(2):
                ts = base_dt + timedelta(minutes=(cycle * 3 + k) * 5)
                repo.save_shadow_trade(
                    ShadowTrade(
                        shadow_id=f"dir-buy-{cycle}-{k}",
                        symbol="SOLUSDT",
                        timeframe="15m",
                        strategy_group_id="chartist_engulfing",
                        side=Side.BUY,
                        entry_price=100.0,
                        stop_loss=99.0,
                        take_profit=102.0,
                        probability_tp=0.65,
                        rejection_reason="test",
                        opened_at=ts,
                        resolved_at=ts,
                        hit_level="TP",
                        r_multiple=1.8,
                    )
                )
            ts_s = base_dt + timedelta(minutes=(cycle * 3 + 2) * 5)
            repo.save_shadow_trade(
                ShadowTrade(
                    shadow_id=f"dir-sell-{cycle}",
                    symbol="SOLUSDT",
                    timeframe="15m",
                    strategy_group_id="chartist_engulfing",
                    side=Side.SELL,
                    entry_price=100.0,
                    stop_loss=101.0,
                    take_profit=98.0,
                    probability_tp=0.40,
                    rejection_reason="test",
                    opened_at=ts_s,
                    resolved_at=ts_s,
                    hit_level="SL",
                    r_multiple=-1.0,
                )
            )

        ch.warmup_history("SOLUSDT", "15m", _warmup_candles(25))
        # Disparar Envolvente BAJISTA (SELL) -> debe bloquear ejecución en Paper por lado débil
        ch.handle(CandleUpdated(_c(25, 99.6, 100.3, 99.5, 100.2, timeframe="15m"), 25 * 900_000))
        ch.handle(CandleUpdated(_c(26, 100.3, 100.4, 98.8, 99.0, timeframe="15m"), 26 * 900_000))
        assert "SOLUSDT" not in paper.open_positions
        blocked_sell = [
            e for e in events
            if isinstance(e, ChartistNotice) and e.kind == "blocked" and "VENTA" in e.message
        ]
        assert blocked_sell


def test_high_confidence_chartist_advisory_notifies_learning_and_autopilot(tmp_path: Path) -> None:
    """Cuando el Auxiliar tiene porcentaje alto (>=60%), avisa a Criterio IA y AutoPilot (apoyo o cautela)."""
    from trader.domain.events import SignalConfirmed, StrategyContextUpdated
    from trader.domain.models import SignalSnapshot, SignalStage

    with SqliteStorageRepository(tmp_path / "ch_adv.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                broker_profile="crypto_futures_1x",
                max_leverage=1.0,
                allow_short=True,
                min_notional_usd=5.0,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "ch_adv.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(allow_playbook_switch=False, min_probability=0.52),
            publish=events.append,
        )
        auto.set_enabled(True)
        ch = ChartistAssistantService(
            paper_trader=paper,
            autopilot=auto,
            learning=learning,
            shadow_tracker=shadow,
            repo=repo,
            publish=events.append,
            enabled=True,
            allow_execution=False,  # Incluso sin ejecución propia, avisa al sistema cuando P(TP) es alta!
        )
        learning.set_chartist_advisory_provider(ch.get_active_advisory)
        auto.set_chartist_advisory_provider(ch.get_active_advisory)

        # Sembrar 24 cierres BUY no solapados con alta tasa de acierto (75% WR, +1.2R promedio)
        now = datetime.now(tz=UTC)
        for i in range(24):
            win = i < 18
            ts_open = now - timedelta(hours=24 - i)
            ts_close = ts_open + timedelta(minutes=30)
            repo.save_shadow_trade(
                ShadowTrade(
                    shadow_id=f"adv-buy-{i}",
                    symbol="SOLUSDT",
                    timeframe="15m",
                    strategy_group_id="chartist_pinbar",
                    side=Side.BUY,
                    entry_price=100.0,
                    stop_loss=99.0,
                    take_profit=102.0,
                    probability_tp=0.72,
                    rejection_reason="test",
                    opened_at=ts_open,
                    resolved_at=ts_close,
                    hit_level="TP" if win else "SL",
                    r_multiple=1.8 if win else -1.0,
                )
            )
            scorer.update_bayesian_observation(
                symbol="SOLUSDT",
                timeframe="15m",
                strategy_group_id="chartist_pinbar",
                regime="trending",
                mtf_aligned=True,
                session="NY",
                r_multiple=1.8 if win else -1.0,
                market=MarketType.CRYPTO,
            )

        ctx = StrategyContextUpdated(
            symbol="SOLUSDT",
            timeframe="15m",
            group_id="impulso_rapido",
            regime="trending",
            regime_reason="ADX saludable",
            mtf_timeframe="1h",
            mtf_direction="alcista",
            mtf_aligned=True,
            recommendation_status="recomendado",
            recommendation_reason="ok",
            recommended_group_id="impulso_rapido",
            mentor_message="ok",
            is_candle_closed=True,
        )
        ch.handle(ctx)
        ch.warmup_history("SOLUSDT", "15m", _warmup_candles(25))

        # Martillo alcista en vela cerrada -> genera aviso de ALTA CONFIANZA
        hammer = _c(25, 100.0, 100.05, 98.0, 99.85, timeframe="15m")
        ch.handle(CandleUpdated(hammer, hammer.close_time_ms))
        adv = ch.get_active_advisory("SOLUSDT", "15m")
        assert adv is not None
        assert adv.high_confidence is True
        assert adv.direction is Side.BUY
        assert adv.market_aligned is True
        assert any(isinstance(e, ChartistNotice) and e.kind == "advisory" for e in events)

        # Señal 4/4 alineada (BUY) del sistema principal -> Criterio IA muestra apoyo del Auxiliar
        sig_buy = SignalSnapshot(
            symbol="SOLUSDT",
            timeframe="15m",
            stage=SignalStage.CONFIRMED,
            side=Side.BUY,
            confluences=4,
            max_confluences=4,
            price=99.85,
            reason="4/4 BUY",
            indicators={"atr": 0.8, "adx": 28.0, "volume_ratio": 1.8},
            timestamp_ms=hammer.close_time_ms,
        )
        score_buy = learning.score_confirmed_signal(sig_buy, ctx)
        assert any("Auxiliar Chartista apoya COMPRA" in r.label for r in score_buy.reasons)

        # Señal 4/4 contraria (SELL) -> Criterio IA advierte giro contrario y AutoPilot NO bloquea pero reduce riesgo
        sig_sell = SignalSnapshot(
            symbol="SOLUSDT",
            timeframe="15m",
            stage=SignalStage.CONFIRMED,
            side=Side.SELL,
            confluences=4,
            max_confluences=4,
            price=99.85,
            reason="4/4 SELL",
            indicators={"atr": 0.8, "adx": 28.0, "volume_ratio": 1.8},
            timestamp_ms=hammer.close_time_ms,
        )
        score_sell = learning.score_confirmed_signal(sig_sell, ctx)
        assert any("Auxiliar Chartista advierte giro COMPRA" in r.label for r in score_sell.reasons)

        auto.handle(ctx)
        auto.handle(SignalConfirmed(signal=sig_sell))
        assert "SOLUSDT" in paper.open_positions
        assert any(
            isinstance(e, ChartistNotice) and e.kind == "advisory" and "riesgo cauteloso" in e.message
            for e in events
        )


def test_chartist_strictly_follows_active_symbol_and_drops_stale_candles(tmp_path: Path) -> None:
    """Al rotar de cripto (AUTO PAR o manual), el Auxiliar sigue al nuevo par y descarta velas rezagadas del viejo."""
    from trader.domain.events import ChartistThoughtUpdated

    with SqliteStorageRepository(tmp_path / "ch_sync.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=1_000.0, risk_per_trade_pct=1.0),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "ch_sync.db", publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        auto = AutoPilotService(
            paper_trader=paper,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(allow_playbook_switch=False),
            publish=events.append,
        )
        ch = ChartistAssistantService(
            paper_trader=paper,
            autopilot=auto,
            learning=learning,
            shadow_tracker=shadow,
            repo=repo,
            publish=events.append,
            enabled=True,
            allow_execution=False,
        )

        # 1) Sistema inicia en SOLUSDT 15m
        ch.set_active_pair("SOLUSDT", "15m", MarketType.CRYPTO)
        assert ch.warmup_history("SOLUSDT", "15m", _warmup_candles(25)) == 25

        # 2) AUTO PAR rota de SOLUSDT -> ETHUSDT 15m
        events.clear()
        ch.set_active_pair("ETHUSDT", "15m", MarketType.CRYPTO)
        thoughts_after_switch = [e for e in events if isinstance(e, ChartistThoughtUpdated)]
        assert thoughts_after_switch and thoughts_after_switch[-1].symbol == "ETHUSDT"

        # 3) Llegan velas/historial rezagados de SOLUSDT (martillo claro) -> DEBEN DESCARTARSE 100%
        events.clear()
        assert ch.warmup_history("SOLUSDT", "15m", _warmup_candles(25)) == 0
        stale_hammer = _c(25, 100.0, 100.05, 98.0, 99.85, symbol="SOLUSDT", timeframe="15m")
        ch.handle(CandleUpdated(stale_hammer, stale_hammer.close_time_ms))
        assert events == []
        assert shadow.open_count("SOLUSDT") == 0

        # 4) Llega historial + vela cerrada de ETHUSDT -> SÍ se precalienta y detecta de inmediato en ETHUSDT
        eth_hist = [
            _c(i, 2000.0 + (i % 2) * 1.0, 2008.0, 1992.0, 2001.0, symbol="ETHUSDT", timeframe="15m")
            for i in range(25)
        ]
        assert ch.warmup_history("ETHUSDT", "15m", eth_hist) == 25
        eth_hammer = _c(25, 2000.0, 2001.0, 1978.0, 1998.5, symbol="ETHUSDT", timeframe="15m")
        ch.handle(CandleUpdated(eth_hammer, eth_hammer.close_time_ms))
        eth_notices = [
            e for e in events
            if isinstance(e, ChartistNotice) and e.symbol == "ETHUSDT" and e.pattern_id == "chartist_pinbar"
        ]
        assert len(eth_notices) == 1
        assert shadow.open_count("ETHUSDT") == 1


def test_chartist_lifecycle_promotes_profitable_rr_1_to_2_pattern_with_43pct_wr() -> None:
    """Regresión: en R:R 1:2, un patrón VALIDADO con 43.6% WR y +0.30R neto debe ascender (no quedar en 0/10)."""
    st_good = evaluate_chartist_lifecycle(
        market=MarketType.CRYPTO,
        timeframe="15m",
        pattern_id="chartist_double_top_bottom",
        previous_state="SHADOW_ONLY",
        sample_size=102,
        net_expectancy_r=0.299,
        probability_tp=0.436,
        drift_state="HEALTHY",
        rr_reward=2.0,
    )
    assert st_good.state == "VALIDADO_ACTIVO"

    # En 5m con E[R] negativo sigue protegido en cuarentena SHADOW_ONLY
    st_bad = evaluate_chartist_lifecycle(
        market=MarketType.CRYPTO,
        timeframe="5m",
        pattern_id="chartist_double_top_bottom",
        previous_state="SHADOW_ONLY",
        sample_size=126,
        net_expectancy_r=-0.274,
        probability_tp=0.313,
        drift_state="HEALTHY",
        rr_reward=2.0,
    )
    assert st_bad.state == "SHADOW_ONLY"




