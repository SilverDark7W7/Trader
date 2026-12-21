"""Pruebas offline de ViewModel, escalado DPI, Overlay, Dashboard y SoundPlayer."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QApplication

from trader.adapters.ui.dashboard_window import DashboardWindow
from trader.adapters.ui.overlay_window import OverlayWindow
from trader.adapters.ui.region_selector import logical_rect_to_capture_region
from trader.adapters.ui.sound import SoundPlayer
from trader.adapters.ui.view_model import MarketViewModel
from trader.domain.events import (
    CandleUpdated,
    FeedStatusChanged,
    LatencyUpdated,
    SignalCleared,
    SignalConfirmed,
    SignalPreparing,
)
from trader.domain.models import (
    Candle,
    FeedStatus,
    LatencySnapshot,
    LatencyStatus,
    MarketType,
    Side,
    SignalSnapshot,
    SignalStage,
)
from trader.ports.capture import CaptureRegion


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _candle(idx: int, close: float) -> Candle:
    open_ms = 1_700_000_000_000 + idx * 60_000
    return Candle(
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="1m",
        open_time_ms=open_ms,
        close_time_ms=open_ms + 59_999,
        open=close - 1.0,
        high=close + 2.0,
        low=close - 2.0,
        close=close,
        volume=10.0,
        is_closed=True,
    )


def test_logical_rect_to_capture_region_respects_dpi() -> None:
    rect = QRect(100, 50, 400, 300)
    region = logical_rect_to_capture_region(rect, QPoint(10, 20), dpr=1.5)
    assert region == CaptureRegion(left=165, top=105, width=600, height=450)


def test_view_model_events_countdown_and_widgets() -> None:
    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "1m", ema_fast_period=5, ema_slow_period=10)
    history = [_candle(i, 45_000.0 + i * 2.0) for i in range(25)]
    vm.load_history("BTCUSDT", "1m", history)

    vm.on_event(FeedStatusChanged(status=FeedStatus.CONNECTED, detail="BTCUSDT"))
    vm.on_event(
        LatencyUpdated(
            LatencySnapshot(
                symbol="BTCUSDT",
                network_ms=40.0,
                app_ms=1.5,
                clock_offset_ms=100.0,
                stale_seconds=0.0,
                status=LatencyStatus.OK,
            )
        )
    )
    last_close = history[-1].close_time_ms
    assert vm.countdown_text(now_local_ms=last_close - 28_099) == "00:28"

    sig_prep = SignalSnapshot(
        symbol="BTCUSDT",
        timeframe="1m",
        stage=SignalStage.PREPARING,
        side=Side.BUY,
        confluences=3,
        max_confluences=4,
        price=45_050.0,
        timestamp_ms=last_close,
        indicators={"ema_fast": 45_040.0, "ema_slow": 45_020.0, "rsi": 58.0, "volume_ratio": 1.6},
        reason="EMA20>EMA50, RSI 58.0",
    )
    vm.on_event(SignalPreparing(signal=sig_prep))
    assert vm.signal is sig_prep
    assert len(vm.alerts) == 1

    sig_conf = SignalSnapshot(
        symbol="BTCUSDT",
        timeframe="1m",
        stage=SignalStage.CONFIRMED,
        side=Side.BUY,
        confluences=4,
        max_confluences=4,
        price=45_050.0,
        timestamp_ms=last_close,
        indicators={"ema_fast": 45_040.0, "ema_slow": 45_020.0, "rsi": 58.0, "volume_ratio": 1.8},
        reason="EMA20>EMA50, vol x1.8",
    )
    vm.on_event(SignalConfirmed(signal=sig_conf))
    assert len(vm.active_markers()) == 1
    assert len(vm.alerts) == 2

    overlay = OverlayWindow(vm)
    dashboard = DashboardWindow(vm, ["BTCUSDT", "ETHUSDT"], ["1m", "5m"])

    vm.set_ghost_mode(True)
    assert bool(overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput)
    vm.set_ghost_mode(False)
    assert not bool(overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput)

    vm.on_event(CandleUpdated(candle=_candle(25, 45_060.0), received_at_ms=last_close + 60_000))
    vm.on_event(SignalCleared("BTCUSDT", "1m", last_close + 60_000, "confluencias insuficientes"))
    assert vm.signal is None

    overlay.close()
    dashboard.close()


def test_sound_player_generates_wav_file(tmp_path: Path) -> None:
    player = SoundPlayer(tmp_path / "sounds", enabled=False)
    wav_path = player._path_for("buy")
    assert wav_path is not None
    assert wav_path.exists()
    assert wav_path.stat().st_size > 44


def test_journal_widget_register_close_audit_and_reload(tmp_path: Path) -> None:
    from trader.adapters.storage.sqlite import SqliteStorageRepository
    from trader.adapters.ui.journal_widget import JournalWidget
    from trader.application.journal_service import JournalService

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "5m")
    vm.watchlist_prices["BTCUSDT"] = 45_000.0

    with SqliteStorageRepository(tmp_path / "ui_journal.db") as repo:
        svc = JournalService(repo=repo, default_error_tags=["FOMO", "Entrada tardía"])
        widget = JournalWidget(svc, vm)
        trade = widget.quick_register_from_hotkey(Side.BUY, before_path=None)
        svc.close_trade(trade.trade_id, exit_price=45_450.0, risk_amount=100.0)
        svc.audit_trade(trade.trade_id, execution_score=5, error_tags=[], notes="Plan perfecto")
        widget.refresh()
        assert widget._kpi_ops[1].text() == "1"
        assert "EXCELENTE" in widget._lbl_verdict_pill.text() or "BUEN" in widget._lbl_verdict_pill.text()
        widget.close()


def test_chart_auto_focuses_and_limits_viewbox_on_symbol_switch() -> None:
    from trader.adapters.ui.chart_widget import LiveChartWidget

    _ensure_app()
    chart = LiveChartWidget(visible_bars=20)
    btc = [_candle(i, 45_000.0 + i * 5.0) for i in range(40)]
    chart.update_chart(btc, [None] * 40, [None] * 40, [])

    x_range, y_range = chart._plot.viewRange()
    assert 18.0 <= x_range[0] <= 21.0
    assert 44_900.0 <= y_range[0] <= 45_250.0
    assert y_range[1] >= 45_195.0

    # Cambiar a EURUSD (~1.0850): debe re-enfocar automáticamente sin quedarse en 45,000
    eur = [
        Candle(
            market=MarketType.FOREX,
            symbol="EURUSD",
            timeframe="5m",
            open_time_ms=1_700_000_000_000 + i * 300_000,
            close_time_ms=1_700_000_299_999 + i * 300_000,
            open=1.0850,
            high=1.0860,
            low=1.0840,
            close=1.0855,
            volume=10.0,
            is_closed=True,
        )
        for i in range(30)
    ]
    chart.update_chart(eur, [None] * 30, [None] * 30, [])
    _, y_eur = chart._plot.viewRange()
    assert 1.08 <= y_eur[0] < 1.09
    assert 1.08 < y_eur[1] <= 1.09
    chart.close()


def test_cognitive_guidance_phrase_and_dashboard_search() -> None:
    from trader.adapters.ui.dashboard_window import build_guidance_phrase

    msg_vol = build_guidance_phrase(
        trend_ok=True,
        rsi_ok=True,
        price_ok=True,
        vol_ok=False,
        stage=SignalStage.PREPARING,
        side=Side.BUY,
    )
    assert "Falta solo: volumen alto" in msg_vol

    msg_conf = build_guidance_phrase(
        trend_ok=True,
        rsi_ok=True,
        price_ok=True,
        vol_ok=True,
        stage=SignalStage.CONFIRMED,
        side=Side.SELL,
    )
    assert "confirmada" in msg_conf

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "1m")
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], ["1m", "5m"])
    dash._top_search.setText("oro")
    assert any(a.symbol == "XAUUSD" for a in dash._displayed_assets)
    dash.close()
