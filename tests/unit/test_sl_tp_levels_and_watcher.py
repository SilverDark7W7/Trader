"""Pruebas unitarias e integración de niveles SL/TP, R:R flexible, auditoría y vigilancia en vivo."""

from __future__ import annotations

from pathlib import Path

import pytest

from trader.adapters.bus.memory import InMemoryEventBus
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.journal_service import JournalService
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.application.position_watcher import ManualPositionWatcher
from trader.domain.events import (
    CandleUpdated,
    PaperTradeClosed,
    SignalConfirmed,
    TradeClosed,
    TradeLevelsUpdated,
    TradeSlTpHit,
)
from trader.domain.journal.levels import (
    HitLevel,
    SlAdjustmentKind,
    audit_sl_adjustment,
    check_sl_tp_hit,
    compute_sl_from_atr,
    compute_sl_from_pct,
    compute_tp_from_pct,
    compute_tp_from_rr,
    summarize_levels,
    validate_sl_tp,
)
from trader.domain.models import Candle, MarketType, Side, SignalSnapshot, SignalStage


def _candle(
    symbol: str,
    close: float,
    *,
    high: float | None = None,
    low: float | None = None,
    is_closed: bool = False,
    ts: int = 1_700_000_060_000,
) -> Candle:
    hi = close if high is None else high
    lo = close if low is None else low
    return Candle(
        market=MarketType.CRYPTO,
        symbol=symbol,
        timeframe="1m",
        open_time_ms=ts - 60_000,
        close_time_ms=ts,
        open=close,
        high=hi,
        low=lo,
        close=close,
        volume=10.0,
        is_closed=is_closed,
    )


def test_bidirectional_rr_pct_atr_and_strict_validation() -> None:
    # BUY: entrada 100, SL por 2% = 98
    sl_buy = compute_sl_from_pct(Side.BUY, 100.0, 2.0)
    assert sl_buy == pytest.approx(98.0)

    # 1:2 -> TP = 104
    assert compute_tp_from_rr(Side.BUY, 100.0, 98.0, 1.0, 2.0) == pytest.approx(104.0)
    # 0.5:1 -> riesgo 0.5 para ganar 1 => 2x distancia SL => TP = 104
    assert compute_tp_from_rr(Side.BUY, 100.0, 98.0, 0.5, 1.0) == pytest.approx(104.0)
    # 1:0.5 -> TP = 101
    assert compute_tp_from_rr(Side.BUY, 100.0, 98.0, 1.0, 0.5) == pytest.approx(101.0)

    # ATR en SELL: entrada 1.1000, ATR 0.0020, 1.5x -> SL = 1.1030, R:R 1:2 -> TP = 1.0940
    sl_sell = compute_sl_from_atr(Side.SELL, 1.1000, 0.0020, 1.5)
    assert sl_sell == pytest.approx(1.1030)
    tp_sell = compute_tp_from_rr(Side.SELL, 1.1000, sl_sell, 1.0, 2.0)
    assert tp_sell == pytest.approx(1.0940)
    assert compute_tp_from_pct(Side.SELL, 100.0, 3.0) == pytest.approx(97.0)

    # Validación estricta de lado
    assert validate_sl_tp(Side.BUY, 100.0, 98.0, 104.0).valid
    assert not validate_sl_tp(Side.BUY, 100.0, 101.0, 104.0).valid
    assert not validate_sl_tp(Side.BUY, 100.0, 98.0, 99.0).valid
    assert validate_sl_tp(Side.SELL, 100.0, 102.0, 96.0).valid
    assert not validate_sl_tp(Side.SELL, 100.0, 99.0, 96.0).valid
    assert not validate_sl_tp(Side.SELL, 100.0, 102.0, 101.0).valid

    # Breakeven permitido en operación abierta, rechazado antes de abrir
    assert not validate_sl_tp(Side.BUY, 100.0, 100.0, 104.0, allow_breakeven_or_profit_sl=False).valid
    assert validate_sl_tp(Side.BUY, 100.0, 100.0, 104.0, allow_breakeven_or_profit_sl=True).valid
    assert validate_sl_tp(Side.SELL, 100.0, 100.0, 96.0, allow_breakeven_or_profit_sl=True).valid

    summary = summarize_levels(Side.BUY, 100.0, 98.0, 105.0)
    assert summary.valid
    assert summary.sl_pct == pytest.approx(2.0)
    assert summary.tp_pct == pytest.approx(5.0)
    assert summary.rr_ratio == pytest.approx(2.5)


def test_audit_sl_adjustment_and_journal_persistence(tmp_path: Path) -> None:
    widen = audit_sl_adjustment(Side.BUY, 100.0, 98.0, 96.0)
    assert widen.kind is SlAdjustmentKind.WIDENED
    assert widen.suggest_error_tag == "Moví el SL"

    be = audit_sl_adjustment(Side.BUY, 100.0, 98.0, 100.0)
    assert be.kind is SlAdjustmentKind.BREAKEVEN
    assert be.suggest_error_tag is None
    assert "protegido" in be.note.lower()

    prot = audit_sl_adjustment(Side.SELL, 100.0, 102.0, 101.0)
    assert prot.kind is SlAdjustmentKind.PROTECTED
    assert prot.suggest_error_tag is None

    bus = InMemoryEventBus()
    events: list[object] = []
    bus.subscribe(object, events.append)

    with SqliteStorageRepository(tmp_path / "levels.db") as repo:
        svc = JournalService(repo=repo, publish=bus.publish)
        trade = svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="5m",
            side=Side.BUY,
            entry_price=50_000.0,
            stop_loss=49_500.0,
            take_profit=51_000.0,
            origin="manual",
        )

        # Mover SL a Breakeven: permitido incluso con candado disciplinario activo
        updated_be, note_be = svc.update_trade_levels(
            trade.trade_id,
            stop_loss=50_000.0,
            take_profit=51_200.0,
            lock_sl_widening=True,
        )
        assert updated_be.stop_loss == 50_000.0
        assert updated_be.take_profit == 51_200.0
        assert "Moví el SL" not in updated_be.error_tags
        assert "Gestión: SL protegido" in updated_be.notes
        assert note_be

        # Con candado disciplinario activo, ampliar SL es rechazado con ValueError
        with pytest.raises(ValueError, match="Candado disciplinario"):
            svc.update_trade_levels(
                trade.trade_id,
                stop_loss=49_000.0,
                take_profit=51_200.0,
                lock_sl_widening=True,
            )

        # Sin candado disciplinario, ampliar SL (49,500 -> 49,000) añade 'Moví el SL'
        updated_wide, _ = svc.update_trade_levels(
            trade.trade_id,
            stop_loss=49_000.0,
            take_profit=51_200.0,
            lock_sl_widening=False,
        )
        assert "Moví el SL" in updated_wide.error_tags
        assert any(isinstance(e, TradeLevelsUpdated) for e in events)

        # Lado inválido lanza ValueError
        with pytest.raises(ValueError):
            svc.update_trade_levels(trade.trade_id, stop_loss=51_500.0, take_profit=51_200.0)

        repo.flush()
        reloaded = repo.get_trade(trade.trade_id)
        assert reloaded is not None
        assert reloaded.stop_loss == 49_000.0
        assert "Moví el SL" in reloaded.error_tags


def test_check_sl_tp_hit_conservative_tiebreak() -> None:
    # BUY toca ambos extremos en la misma vela -> desempate conservador: SL primero
    assert check_sl_tp_hit(Side.BUY, 98.0, 104.0, 101.0, high=105.0, low=97.5) is HitLevel.SL
    assert check_sl_tp_hit(Side.BUY, 98.0, 104.0, 104.1) is HitLevel.TP
    assert check_sl_tp_hit(Side.BUY, 98.0, 104.0, 100.0, high=103.5, low=98.5) is None

    # SELL toca ambos extremos -> SL primero
    assert check_sl_tp_hit(Side.SELL, 102.0, 96.0, 99.0, high=102.5, low=95.0) is HitLevel.SL
    assert check_sl_tp_hit(Side.SELL, 102.0, 96.0, 95.8) is HitLevel.TP


def test_manual_position_watcher_auto_close_and_alert_only(tmp_path: Path) -> None:
    bus = InMemoryEventBus()
    hits: list[TradeSlTpHit] = []
    closed_events: list[TradeClosed] = []
    bus.subscribe(TradeSlTpHit, hits.append)
    bus.subscribe(TradeClosed, closed_events.append)

    with SqliteStorageRepository(tmp_path / "watcher.db") as repo:
        svc = JournalService(repo=repo, publish=bus.publish)
        watcher = ManualPositionWatcher(
            journal=svc,
            publish=bus.publish,
            auto_close_enabled=True,
        )
        bus.subscribe(object, watcher.handle)

        # 1) Modo auto_close=True: toque de TP en tick intravela cierra automáticamente
        t1 = svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="BTCUSDT",
            timeframe="1m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=98.0,
            take_profit=104.0,
            origin="manual",
        )
        bus.publish(CandleUpdated(_candle("BTCUSDT", 103.0, high=104.2, low=99.5, is_closed=False), 1_700_000_010_000))
        assert len(hits) == 1
        assert hits[0].auto_closed is True
        assert hits[0].hit_level == "TP"
        assert hits[0].hit_price == pytest.approx(104.0)
        assert hits[0].trade.r_multiple == pytest.approx(2.0)
        assert len(closed_events) == 1

        # 2) Modo auto_close=False (broker real): emite alerta única sin cerrar ni spamear
        watcher.auto_close_enabled = False
        t2 = svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="ETHUSDT",
            timeframe="1m",
            side=Side.SELL,
            entry_price=2000.0,
            stop_loss=2020.0,
            take_profit=1960.0,
            origin="manual",
        )
        bus.publish(CandleUpdated(_candle("ETHUSDT", 2021.0, high=2022.0, low=2000.0), 1_700_000_020_000))
        bus.publish(CandleUpdated(_candle("ETHUSDT", 2025.0, high=2026.0, low=2015.0), 1_700_000_025_000))
        assert len(hits) == 2
        assert hits[1].auto_closed is False
        assert hits[1].hit_level == "SL"
        assert len(closed_events) == 1  # No cerró t2

        # Al mover SL, permite una nueva alerta si se vuelve a tocar el nuevo nivel
        svc.update_trade_levels(t2.trade_id, stop_loss=2030.0, take_profit=1960.0)
        bus.publish(CandleUpdated(_candle("ETHUSDT", 2031.0, high=2032.0, low=2020.0), 1_700_000_030_000))
        assert len(hits) == 3
        assert hits[2].hit_price == pytest.approx(2030.0)


def test_paper_trader_evaluates_sl_tp_intrabar_and_live_edits(tmp_path: Path) -> None:
    bus = InMemoryEventBus()
    paper_closed: list[PaperTradeClosed] = []
    bus.subscribe(PaperTradeClosed, paper_closed.append)

    with SqliteStorageRepository(tmp_path / "paper_tick.db") as repo:
        svc = JournalService(repo=repo, publish=bus.publish)
        paper = PaperTrader(
            journal=svc,
            config=PaperAccountConfig(initial_balance=10_000.0, risk_per_trade_pct=1.0),
            publish=bus.publish,
        )
        paper.enabled = True
        bus.subscribe(object, paper.handle)

        sig = SignalSnapshot(
            symbol="BTCUSDT",
            timeframe="5m",
            stage=SignalStage.CONFIRMED,
            side=Side.BUY,
            confluences=4,
            max_confluences=4,
            price=100.0,
            timestamp_ms=1_700_000_060_000,
            indicators={"stop_suggest": 98.0, "target_suggest": 104.0},
            reason="confirmada",
        )
        bus.publish(SignalConfirmed(signal=sig))
        assert "BTCUSDT" in paper.open_positions

        # Editar TP en vivo de 104 -> 106 y luego cruzar 106 en mecha intravela (is_closed=False)
        pos_id = paper.open_positions["BTCUSDT"].trade_id
        svc.update_trade_levels(pos_id, stop_loss=98.0, take_profit=106.0)
        assert paper.open_positions["BTCUSDT"].take_profit == pytest.approx(106.0)

        bus.publish(CandleUpdated(_candle("BTCUSDT", 104.5, high=106.5, low=100.0, is_closed=False), 1_700_000_090_000))
        assert "BTCUSDT" not in paper.open_positions
        assert len(paper_closed) == 1
        assert paper_closed[0].trade.exit_price == pytest.approx(106.0)
        assert paper_closed[0].trade.r_multiple == pytest.approx(3.0)
        assert paper_closed[0].balance > 10_000.0


def test_risk_advisor_recommendations_across_regimes_markets_and_mae_mfe_hook() -> None:
    from trader.domain.journal.risk_advisor import (
        HistoricalRiskHint,
        recommend_trade_levels,
    )

    # 1) TRENDING + MTF a favor + volumen real (Cripto) -> 1.5x ATR y 1:2 (1:2.5 en tendencia_institucional)
    rec_crypto = recommend_trade_levels(
        side=Side.BUY,
        entry_price=50_000.0,
        atr=200.0,
        regime="trending",
        mtf_trend="alcista",
        relative_volume=1.8,
        has_real_volume=True,
        strategy_group_id="impulso_rapido",
        timeframe="5m",
    )
    assert rec_crypto.source == "contextual"
    assert rec_crypto.sl_atr_mult == pytest.approx(1.5)
    assert rec_crypto.rr_reward == pytest.approx(2.0)
    assert rec_crypto.sl_price == pytest.approx(49_700.0)
    assert rec_crypto.tp_price == pytest.approx(50_600.0)
    assert "volumen real" in rec_crypto.reason.lower()

    rec_inst = recommend_trade_levels(
        side=Side.BUY,
        entry_price=1.1000,
        atr=0.0010,
        regime="trending",
        mtf_trend="alcista",
        relative_volume=1.6,
        has_real_volume=False,
        strategy_group_id="tendencia_institucional",
        timeframe="15m",
    )
    assert rec_inst.sl_atr_mult == pytest.approx(1.5)
    assert rec_inst.rr_reward == pytest.approx(2.5)
    assert "expansión relativa al atr" in rec_inst.reason.lower()

    # 2) En contra de MTF -> SL 1.2x ATR y 1:1.5
    rec_counter = recommend_trade_levels(
        side=Side.BUY,
        entry_price=1.1000,
        atr=0.0010,
        regime="trending",
        mtf_trend="bajista",
        relative_volume=1.5,
        has_real_volume=False,
        strategy_group_id="impulso_rapido",
        timeframe="5m",
    )
    assert rec_counter.sl_atr_mult == pytest.approx(1.2)
    assert rec_counter.rr_reward == pytest.approx(1.5)

    # 3) RANGING general y cazador_rangos en rango estrecho
    rec_range = recommend_trade_levels(
        side=Side.SELL,
        entry_price=100.0,
        atr=0.5,
        regime="ranging",
        mtf_trend="neutral",
        strategy_group_id="impulso_rapido",
        timeframe="15m",
    )
    assert rec_range.sl_atr_mult == pytest.approx(1.0)
    assert rec_range.rr_reward == pytest.approx(1.5)

    rec_narrow_range = recommend_trade_levels(
        side=Side.SELL,
        entry_price=100.0,
        atr=0.2,
        regime="ranging",
        mtf_trend="neutral",
        strategy_group_id="cazador_rangos",
        timeframe="15m",
    )
    assert rec_narrow_range.sl_atr_mult == pytest.approx(1.0)
    assert rec_narrow_range.rr_reward == pytest.approx(1.0)

    # 4) VOLATILE / ATR% elevado -> SL 1.8x-2.0x ATR y 1:1.5
    rec_vol = recommend_trade_levels(
        side=Side.BUY,
        entry_price=100.0,
        atr=2.5,
        regime="volatile",
        mtf_trend="alcista",
        strategy_group_id="impulso_rapido",
        timeframe="5m",
    )
    assert rec_vol.sl_atr_mult >= 1.8
    assert rec_vol.rr_reward == pytest.approx(1.5)

    # 5) Fallback sin ATR (atr=0.0): no lanza excepción y devuelve niveles válidos
    rec_no_atr = recommend_trade_levels(
        side=Side.BUY,
        entry_price=100.0,
        atr=0.0,
        regime="unknown",
    )
    assert rec_no_atr.sl_price < 100.0 < rec_no_atr.tp_price
    assert "calentamiento" in rec_no_atr.reason.lower()

    # 6) Gancho Fase 3 MAE/MFE: al inyectar HistoricalRiskHint con >=15 muestras cambia source="mae_mfe"
    rec_hist = recommend_trade_levels(
        side=Side.BUY,
        entry_price=100.0,
        atr=1.0,
        historical_hint=HistoricalRiskHint(sl_atr_mult=1.3, rr_reward=2.2, sample_size=40),
    )
    assert rec_hist.source == "mae_mfe"
    assert rec_hist.sl_atr_mult == pytest.approx(1.3)
    assert rec_hist.rr_reward == pytest.approx(2.2)


def test_risk_advisor_soft_warnings_triggers_and_breakeven_exemption() -> None:
    from trader.domain.journal.risk_advisor import evaluate_trade_levels_warnings

    # SL < 0.75x ATR + TP >= 2.5R en RANGING -> ambos avisos caution
    w_both = evaluate_trade_levels_warnings(
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=99.5,  # 0.5x ATR (< 0.75)
        take_profit=102.0,  # 4R (>= 2.5)
        atr=1.0,
        regime="ranging",
        mtf_trend="bajista",
    )
    codes = {w.code for w in w_both}
    assert "tight_sl" in codes
    assert "ambitious_tp" in codes
    assert all(w.severity == "caution" for w in w_both)

    # Relación invertida (1:0.5) -> aviso info
    w_inv = evaluate_trade_levels_warnings(
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=101.0,
        atr=1.0,
        regime="trending",
        mtf_trend="alcista",
    )
    assert [w.code for w in w_inv] == ["inverted_rr"]
    assert w_inv[0].severity == "info"

    # Temporalidad 1m con estrategia lenta -> aviso low_tf_noise
    w_tf = evaluate_trade_levels_warnings(
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=98.5,
        take_profit=103.0,
        atr=1.0,
        regime="trending",
        mtf_trend="alcista",
        strategy_group_id="tendencia_institucional",
        timeframe="1m",
    )
    assert "low_tf_noise" in {w.code for w in w_tf}

    # Operación abierta en Breakeven no dispara falso aviso de SL ajustado ni R:R invertido
    w_be = evaluate_trade_levels_warnings(
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=100.0,
        take_profit=104.0,
        atr=1.0,
        regime="trending",
        mtf_trend="alcista",
        is_open_trade=True,
    )
    assert w_be == ()


def test_paper_trader_rehydrates_after_restart_and_closes_other_symbols_via_position_price_tick(
    tmp_path: Path,
) -> None:
    from trader.domain.events import PositionPriceTick

    with SqliteStorageRepository(tmp_path / "multi_pos.db") as repo:
        events: list[object] = []
        journal = JournalService(repo=repo, publish=events.append)

        # 1) Sesión 1 abre un trade Paper en ETHUSDT
        paper1 = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=500.0, risk_per_trade_pct=2.0),
            publish=events.append,
        )
        opened = paper1.open_autopilot_trade(
            symbol="ETHUSDT",
            timeframe="15m",
            side=Side.SELL,
            entry_price=1_536.26,
            stop_loss=1_542.94,
            take_profit=1_522.90,
        )
        repo.flush()

        # 2) Simular reinicio de app: nueva instancia PaperTrader re-hidratada con track_existing()
        paper2 = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(initial_balance=500.0, risk_per_trade_pct=2.0),
            publish=events.append,
        )
        paper2.enabled = False  # incluso con Paper apagado, una posición ya abierta debe respetar SL/TP
        paper2.track_existing([opened])
        assert "ETHUSDT" in paper2.open_positions

        # 3) Llega PositionPriceTick (desde poller multi-par mientras el gráfico mira SOLUSDT) tocando TP
        paper2.handle(
            PositionPriceTick(
                symbol="ETHUSDT",
                price=1_522.50,
                high=1_522.50,
                low=1_522.50,
                timestamp_ms=1_700_000_000_000,
            )
        )
        assert "ETHUSDT" not in paper2.open_positions
        closed = repo.get_trade(opened.trade_id)
        assert closed is not None and closed.closed_at is not None
        assert closed.exit_price == 1_522.90
        assert (closed.r_multiple or 0.0) > 1.9
