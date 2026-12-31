"""Pruebas unitarias e integración de la Mejora 0B: Simulador de Reglas Reales de Broker en PaperTrader."""

from __future__ import annotations

from pathlib import Path

import pytest

from trader.adapters.ml.scorer import BayesianLogisticScorer
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.autopilot_service import AutoPilotService
from trader.application.journal_service import JournalService
from trader.application.learning_service import LearningService
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.application.shadow_tracker import ShadowTracker
from trader.config import UiPreferences, load_ui_preferences, save_ui_preferences
from trader.domain.events import AutoPilotSignalSkipped, SignalConfirmed
from trader.domain.learning.models import AutoPilotConfig
from trader.domain.models import MarketType, Side, SignalSnapshot, SignalStage
from trader.domain.trading.broker_rules import (
    BROKER_PROFILES,
    BrokerAccountRules,
    InstrumentSpec,
    default_instrument_spec,
    validate_and_size_order,
)


def test_broker_profiles_and_config_persistence(tmp_path: Path) -> None:
    """Verifica los 3 perfiles reales de broker y la persistencia centralizada en UiPreferences."""
    fut = BROKER_PROFILES["crypto_futures"]
    assert fut.fee_bps_per_side == 5.0 and fut.spread_bps == 2.0
    assert fut.max_leverage == 5.0 and fut.allow_short is True and fut.min_notional_usd == 5.0

    spot = BROKER_PROFILES["crypto_spot"]
    assert spot.fee_bps_per_side == 10.0 and spot.spread_bps == 2.0
    assert spot.max_leverage == 1.0 and spot.allow_short is False and spot.min_notional_usd == 10.0

    fx = BROKER_PROFILES["forex_cfd"]
    assert fx.fee_bps_per_side == 0.0 and fx.spread_bps == 1.5
    assert fx.max_leverage == 30.0 and fx.allow_short is True and fx.min_notional_usd == 10.0

    p_path = tmp_path / "broker_prefs.json"
    save_ui_preferences(
        UiPreferences(
            paper_broker_profile="crypto_spot",
            paper_max_leverage=1.0,
            paper_allow_short=False,
            paper_min_notional_usd=10.0,
            paper_min_sl_pct=0.20,
        ),
        p_path,
    )
    loaded = load_ui_preferences(p_path)
    assert loaded.paper_broker_profile == "crypto_spot"
    assert loaded.paper_max_leverage == 1.0
    assert loaded.paper_allow_short is False
    assert loaded.paper_min_notional_usd == 10.0
    assert loaded.paper_min_sl_pct == 0.20


def test_spot_blocks_short_and_futures_allows_short_with_autopilot_shadow(tmp_path: Path) -> None:
    """Candado 1: SELL bloqueado en crypto_spot (alerta AUTO BROKER + ShadowTracker) y permitido en crypto_futures."""
    with SqliteStorageRepository(tmp_path / "spot_vs_fut.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)
        shadow = ShadowTracker(repo=repo, publish=events.append)
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "spot_vs_fut.db", publish=events.append)

        # 1) Perfil Crypto Spot (allow_short=False, 1x, min $10) -> rechaza SELL en Auto y manda a ShadowTracker
        paper_spot = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                broker_profile="crypto_spot",
                max_leverage=1.0,
                allow_short=False,
                min_notional_usd=10.0,
                min_sl_pct=0.15,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        auto = AutoPilotService(
            paper_trader=paper_spot,
            learning=learning,
            shadow_tracker=shadow,
            journal=journal,
            repo=repo,
            config=AutoPilotConfig(allow_playbook_switch=False),
            publish=events.append,
        )
        auto.set_enabled(True)
        sell_sig = SignalConfirmed(
            signal=SignalSnapshot(
                symbol="SOLUSDT",
                timeframe="15m",
                stage=SignalStage.CONFIRMED,
                side=Side.SELL,
                confluences=4,
                max_confluences=4,
                price=100.0,
                timestamp_ms=1_700_000_000_000,
                indicators={"atr": 0.7, "stop_suggest": 101.0, "target_suggest": 98.0},
            )
        )
        auto.handle(sell_sig)
        assert "SOLUSDT" not in paper_spot.open_positions
        assert shadow.open_count("SOLUSDT") == 1
        broker_skips = [e for e in events if isinstance(e, AutoPilotSignalSkipped) and e.category == "broker"]
        assert len(broker_skips) == 1
        assert "Cortos (SELL) no permitidos en Spot" in broker_skips[0].reason

        # 2) Perfil Crypto Futuros (allow_short=True, 5x, min $5) -> SÍ permite SELL
        paper_fut = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                broker_profile="crypto_futures",
                max_leverage=5.0,
                allow_short=True,
                min_notional_usd=5.0,
                min_sl_pct=0.15,
            ),
            market=MarketType.CRYPTO,
            publish=events.append,
        )
        opened = paper_fut.open_autopilot_trade(
            symbol="SOLUSDT",
            timeframe="15m",
            side=Side.SELL,
            entry_price=100.0,
            stop_loss=101.0,
            take_profit=98.0,
        )
        assert opened is not None
        assert "SOLUSDT" in paper_fut.open_positions


def test_100_usd_account_tight_sl_buying_power_clip_in_spot_and_margin_lock_in_futures(tmp_path: Path) -> None:
    """Cuenta $100, riesgo 1%, SL 0.20% (pediría $500 nocional): Spot 1x recorta a $100; Futuros 5x usa $100 de margen y bloquea 2ª orden."""
    with SqliteStorageRepository(tmp_path / "margin_100.db") as repo:
        journal = JournalService(repo=repo)

        # Caso A: Spot 1× ($100 capital libre, 1% riesgo = $1, SL = 0.20% -> pide $500, recorta a $100)
        spot_res = validate_and_size_order(
            equity=100.0,
            free_margin=100.0,
            risk_pct=1.0,
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.80,  # 0.20%
            take_profit=100.40,
            rules=BrokerAccountRules(max_leverage=1.0, allow_short=False, min_notional_usd=10.0, min_sl_pct=0.15),
            spec=default_instrument_spec("SOLUSDT", MarketType.CRYPTO, min_notional_override=10.0),
        )
        assert spot_res.accepted is True
        assert spot_res.clipped_by_margin is True
        assert spot_res.notional_usd == pytest.approx(100.0)
        assert spot_res.margin_required_usd == pytest.approx(100.0)
        assert spot_res.effective_risk_usd == pytest.approx(0.20)  # riesgo recortado real, nunca excede capital

        # Caso B: Futuros 5× ($100 capital libre, 1% riesgo = $1, SL = 0.20% -> $500 nocional, $100 margen exacto)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=100.0,
                risk_per_trade_pct=1.0,
                broker_profile="crypto_futures",
                max_leverage=5.0,
                allow_short=True,
                min_notional_usd=5.0,
                min_sl_pct=0.15,
            ),
            market=MarketType.CRYPTO,
        )
        first = paper.open_manual(
            market=MarketType.CRYPTO,
            symbol="SOLUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.80,  # 0.20%
            take_profit=100.40,
        )
        assert first is not None
        assert paper.used_margin == pytest.approx(100.0)
        assert paper.free_margin == pytest.approx(0.0)

        # Segunda operación simultánea -> BLOQUEADA por falta de margen libre
        second = paper.open_manual(
            market=MarketType.CRYPTO,
            symbol="ETHUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=2_000.0,
            stop_loss=1_980.0,
            take_profit=2_040.0,
        )
        assert second is None
        assert "Margen libre insuficiente" in paper.last_rejection_reason

        # Al cerrar la primera operación, el margen se libera y ya se permite abrir ETHUSDT
        paper.close_position("SOLUSDT", 100.40)
        assert paper.used_margin == pytest.approx(0.0)
        assert paper.free_margin > 100.0
        second_after = paper.open_manual(
            market=MarketType.CRYPTO,
            symbol="ETHUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=2_000.0,
            stop_loss=1_980.0,
            take_profit=2_040.0,
        )
        assert second_after is not None


def test_min_notional_min_sl_and_strict_floor_rounding_step_and_tick() -> None:
    """Candados 2, 4 y 5: SL muy pegado, redondeo SIEMPRE hacia abajo en step_size/tick_size y rechazo bajo min_notional."""
    spec = InstrumentSpec(
        symbol="TESTUSDT",
        market=MarketType.CRYPTO,
        tick_size=0.05,
        step_size=0.5,
        min_qty=0.5,
        min_notional_usd=10.0,
    )
    rules = BrokerAccountRules(max_leverage=5.0, allow_short=True, min_notional_usd=10.0, min_sl_pct=0.15)

    # 1) SL demasiado pegado (0.05% < 0.15%) -> rechazado
    tight = validate_and_size_order(
        equity=1_000.0,
        free_margin=1_000.0,
        risk_pct=1.0,
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=99.95,
        take_profit=100.20,
        rules=rules,
        spec=spec,
    )
    assert tight.accepted is False
    assert tight.reject_code == "sl_too_tight"
    assert "SL demasiado pegado" in tight.reason

    # 2) Redondeo a tick_size (0.05) y floor estricto a step_size (0.5):
    # equity=100, risk=1% ($1), entry=10.02 -> 10.00, sl=9.51 -> 9.50 (dist 5%), desired_notional = $20.00
    # raw_qty = 20 / 10 = 2.0; probamos con entry=10.02, sl=9.31 -> 9.30 (dist 7%) => desired_notional = $14.2857
    # raw_qty = 1.42857 -> floor a step_size 0.5 debe dar EXACTAMENTE 1.0 (jamás 1.5!)
    rounded = validate_and_size_order(
        equity=100.0,
        free_margin=100.0,
        risk_pct=1.0,
        side=Side.BUY,
        entry_price=10.02,
        stop_loss=9.31,
        take_profit=11.42,
        rules=rules,
        spec=spec,
    )
    assert rounded.accepted is True
    assert rounded.entry_price == pytest.approx(10.00)
    assert rounded.stop_loss == pytest.approx(9.30)
    assert rounded.take_profit == pytest.approx(11.40)
    assert rounded.quantity == pytest.approx(1.0)
    assert rounded.notional_usd == pytest.approx(10.0)
    assert rounded.effective_risk_usd <= 1.0 + 1e-9  # nunca excede riesgo

    # 3) Si tras floor la orden cae debajo de min_notional ($10):
    # equity=100, risk=0.5% ($0.50), dist 10% => desired_notional = $5.00 < $10.00 -> RECHAZADO
    too_small = validate_and_size_order(
        equity=100.0,
        free_margin=100.0,
        risk_pct=0.5,
        side=Side.BUY,
        entry_price=10.00,
        stop_loss=9.00,
        take_profit=12.00,
        rules=rules,
        spec=spec,
    )
    assert too_small.accepted is False
    assert too_small.reject_code == "below_min_notional"
    assert "menor al mínimo del broker" in too_small.reason


def test_sized_order_exchange_info_parser_tick_snapped_autobe_and_sqlite_fee_persistence(tmp_path: Path) -> None:
    """Paridad 1:1: SizedOrder completo, parseo exchangeInfo, caché disco, Auto-BE redondeado a tick_size y estimated_fee_usd en SQLite."""
    from trader.adapters.feeds.instrument_specs import (
        BinanceInstrumentSpecProvider,
        parse_binance_exchange_info_specs,
    )
    from trader.domain.events import PositionPriceTick

    # 1) Parseo de payload público Binance exchangeInfo (Spot/Futures)
    fake_payload = {
        "symbols": [
            {
                "symbol": "SOLUSDT",
                "status": "TRADING",
                "filters": [
                    {"filterType": "PRICE_FILTER", "tickSize": "0.0500"},
                    {"filterType": "LOT_SIZE", "stepSize": "0.1000", "minQty": "0.1000"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                ],
            },
            {
                "symbol": "PAUSEDUSDT",
                "status": "BREAK",
                "filters": [],
            },
        ]
    }
    parsed = parse_binance_exchange_info_specs(fake_payload)
    assert set(parsed.keys()) == {"SOLUSDT"}
    assert parsed["SOLUSDT"].tick_size == pytest.approx(0.05)
    assert parsed["SOLUSDT"].step_size == pytest.approx(0.1)
    assert parsed["SOLUSDT"].min_notional_usd == pytest.approx(5.0)

    # 2) Caché en memoria + disco + integración con PaperTrader y SizedOrder
    cache_file = tmp_path / "specs_cache.json"
    provider = BinanceInstrumentSpecProvider(cache_path=cache_file)
    provider.inject_specs(parsed, profile="crypto_futures")
    provider._save_disk_cache()

    reloaded_provider = BinanceInstrumentSpecProvider(cache_path=cache_file)
    sp = reloaded_provider.get_spec("SOLUSDT", MarketType.CRYPTO, profile="crypto_futures")
    assert sp.tick_size == pytest.approx(0.05) and sp.step_size == pytest.approx(0.1)

    with SqliteStorageRepository(tmp_path / "parity.db") as repo:
        journal = JournalService(repo=repo)
        paper = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=1_000.0,
                risk_per_trade_pct=1.0,
                fee_bps_per_side=5.0,
                spread_bps=2.0,  # 12 bps total = 0.0012
                broker_profile="crypto_futures",
                max_leverage=5.0,
                allow_short=True,
                min_notional_usd=5.0,
                min_sl_pct=0.15,
                auto_breakeven_enabled=True,
                auto_breakeven_trigger_r=1.2,
                auto_trailing_enabled=False,
            ),
            market=MarketType.CRYPTO,
            spec_provider=reloaded_provider,
        )

        val = paper.validate_order(
            market=MarketType.CRYPTO,
            symbol="SOLUSDT",
            side=Side.BUY,
            entry_price=100.02,  # -> 100.00 (tick 0.05)
            stop_loss=99.01,     # -> 99.00 (tick 0.05)
            take_profit=102.02,  # -> 102.00 (tick 0.05)
        )
        assert val.accepted and val.order is not None
        so = val.order
        assert so.entry == pytest.approx(100.0)
        assert so.sl == pytest.approx(99.0)
        assert so.tp == pytest.approx(102.0)
        assert so.qty == pytest.approx(10.0)
        assert so.notional_usd == pytest.approx(1_000.0)
        assert so.required_margin_usd == pytest.approx(200.0)
        assert so.friction_pct == pytest.approx(0.0012)
        assert so.friction_r == pytest.approx(0.12)
        assert so.estimated_fee_usd == pytest.approx(1.20)

        # Abrir y subir a +1.3R -> Auto-BE neto = 100.0 * 1.0012 = 100.12 -> redondeado favorablemente a tick 0.05 => 100.15!
        opened = paper.open_manual(
            market=MarketType.CRYPTO,
            symbol="SOLUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.02,
            stop_loss=99.01,
            take_profit=102.02,
        )
        assert opened is not None
        paper.handle(PositionPriceTick("SOLUSDT", 101.30, 101.30, 100.50, 1_700_000_010_000))
        be_sl = paper.open_positions["SOLUSDT"].stop_loss
        assert be_sl == pytest.approx(100.15)  # múltiplo exacto de tick_size=0.05, >= 100.12 para cubrir comisión!

        # Cerrar en TP y verificar persistencia de estimated_fee_usd en SQLite
        closed = paper.close_position("SOLUSDT", 102.00)
        assert closed is not None
        repo.flush()
        stored = repo.get_trade(closed.trade_id)
        assert stored is not None
        assert stored.estimated_fee_usd == pytest.approx(1.20, abs=0.01)


def test_capital_defaults_2pct_5x_2pos_and_structural_sl_tp_with_obstacles() -> None:
    """Verifica defaults (2%/5x/2 pos), 2 posiciones simultáneas en $100 y SL/TP estructural conservador."""
    from trader.config import UiPreferences
    from trader.domain.journal.levels import compute_structural_sl_tp
    from trader.domain.trading.broker_rules import (
        BROKER_PROFILES,
        BrokerAccountRules,
        InstrumentSpec,
        validate_and_size_order,
    )

    # 1) Defaults exactos de gestión de capital
    prefs = UiPreferences()
    assert prefs.paper_risk_per_trade_pct == pytest.approx(2.0)
    assert prefs.max_auto_open_positions == 2
    assert prefs.auto_max_same_side_positions == 2
    assert prefs.paper_broker_profile == "crypto_futures"
    assert prefs.paper_max_leverage == pytest.approx(5.0)
    prof = BROKER_PROFILES["crypto_futures"]
    assert prof.max_leverage == pytest.approx(5.0)

    # 2) En $100 con 2% riesgo y 5x caben 2 posiciones independientes completas en 15m (SL ~1%)
    rules = BrokerAccountRules(
        max_leverage=prof.max_leverage,
        allow_short=prof.allow_short,
        min_notional_usd=prof.min_notional_usd,
        min_sl_pct=prof.min_sl_pct,
        profile=prof.id,
        fee_bps_per_side=prof.fee_bps_per_side,
        spread_bps=prof.spread_bps,
    )
    spec = InstrumentSpec("SOLUSDT", MarketType.CRYPTO, tick_size=0.01, step_size=0.01, min_qty=0.01, min_notional_usd=5.0)
    o1 = validate_and_size_order(
        equity=100.0,
        free_margin=100.0,
        risk_pct=2.0,
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=102.2,
        rules=rules,
        spec=spec,
    )
    assert o1.accepted and o1.order is not None
    assert o1.order.notional_usd == pytest.approx(200.0)
    assert o1.order.required_margin_usd == pytest.approx(40.0)
    assert o1.order.risk_usd == pytest.approx(2.0)

    # 2ª posición independiente con el margen libre restante ($60 * 5x = $300 >= $200)
    o2 = validate_and_size_order(
        equity=100.0,
        free_margin=100.0 - o1.order.required_margin_usd,
        risk_pct=2.0,
        side=Side.SELL,
        entry_price=100.0,
        stop_loss=101.0,
        take_profit=97.8,
        rules=rules,
        spec=spec,
    )
    assert o2.accepted and o2.order is not None
    assert o2.order.required_margin_usd == pytest.approx(40.0)
    assert o2.order.risk_usd == pytest.approx(2.0)

    # 3) SL/TP estructural: pivote + 0.25 ATR, compensación de fricción a 2.0R netos y redondeo conservador
    res = compute_structural_sl_tp(
        side=Side.BUY,
        entry_price=100.0,
        atr=1.0,
        strategy_group_id="impulso_rapido",
        structural_sl_anchor=99.0,  # + 0.25 ATR => 98.75 (sl_dist = 1.25, dentro de [0.85, 2.60])
        fee_bps_per_side=5.0,
        spread_bps=2.0,
        tick_size=0.05,
    )
    assert res.accepted is True
    assert res.stop_loss == pytest.approx(98.75)
    assert res.stop_loss < 100.0 < res.take_profit
    # TP compensa fricción (friction_r ~ 0.096R), así que el TP bruto supera 102.50 y net_rr ~ 2.0R
    assert res.take_profit > 102.50
    assert res.net_rr >= 1.95
    assert "SL estructural swing" in res.note

    # 4) Obstáculo entre 1.5R y 2.0R netos -> ajusta TP ligeramente antes del muro
    res_snap = compute_structural_sl_tp(
        side=Side.BUY,
        entry_price=100.0,
        atr=1.0,
        strategy_group_id="impulso_rapido",
        structural_sl_anchor=99.0,  # sl_dist = 1.25
        obstacle_price=102.50,  # adj_tp = 102.35 => gross ~ 1.88R, net ~ 1.78R (en [1.5, 2.0))
        fee_bps_per_side=5.0,
        spread_bps=2.0,
        tick_size=0.05,
    )
    assert res_snap.accepted is True
    assert res_snap.tp_adjusted_for_obstacle is True
    assert res_snap.take_profit <= 102.35
    assert 1.50 <= res_snap.net_rr < 2.0

    # 5) Obstáculo demasiado cerca (< 1.35R netos) -> rechaza con AUTO NIVELES
    res_blk = compute_structural_sl_tp(
        side=Side.BUY,
        entry_price=100.0,
        atr=1.0,
        strategy_group_id="impulso_rapido",
        structural_sl_anchor=99.0,
        obstacle_price=101.40,  # adj_tp = 101.25 => ~0.9R netos < 1.35R
        fee_bps_per_side=5.0,
        spread_bps=2.0,
        tick_size=0.05,
    )
    assert res_blk.accepted is False
    assert res_blk.reject_code == "obstacle_too_close"

    # 6) Redondeo conservador en SELL: SL redondea hacia arriba (CEILING) y TP hacia arriba (CEILING)
    res_sell = compute_structural_sl_tp(
        side=Side.SELL,
        entry_price=100.0,
        atr=1.0,
        strategy_group_id="impulso_rapido",
        structural_sl_anchor=101.01,  # + 0.25 => 101.26 -> CEILING a tick 0.05 => 101.30
        fee_bps_per_side=5.0,
        spread_bps=2.0,
        tick_size=0.05,
    )
    assert res_sell.accepted is True
    assert res_sell.take_profit < 100.0 < res_sell.stop_loss
    assert res_sell.stop_loss == pytest.approx(101.30)

