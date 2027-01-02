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
    from trader.config import UiPreferences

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
    dash.open_search_dialog()
    dash._search_dialog._search_input.setText("oro")
    assert any(a.symbol == "XAUUSD" for a in dash._search_dialog._displayed_assets)

    switched: list[tuple[str, str]] = []
    dash.request_switch_market.connect(lambda m, s: switched.append((m, s)))
    dash._search_dialog._select_first_or_custom()
    assert switched and switched[0][1] == "XAUUSD"
    assert not dash._search_dialog.isVisible()
    dash.close()


def test_candle_time_axis_formats_real_clock_times() -> None:
    from trader.adapters.ui.chart_widget import CandleTimeAxis

    _ensure_app()
    axis = CandleTimeAxis()
    base_ms = 1_700_000_000_000
    # Rango intradía (< 24h) -> HH:MM
    axis.set_timestamps([base_ms + i * 60_000 for i in range(10)])
    labels = axis.tickStrings([-1.0, 0.0, 5.0, 20.0], 1.0, 1.0)
    assert labels[0] == ""
    assert ":" in labels[1] and "/" not in labels[1]
    assert ":" in labels[2] and "/" not in labels[2]
    assert labels[3] == ""

    # Rango multidiario (>= 24h) -> DD/MM HH:MM
    axis.set_timestamps([base_ms, base_ms + 90_000_000])
    multi = axis.tickStrings([0.0, 1.0], 1.0, 1.0)
    assert "/" in multi[0] and ":" in multi[0]
    assert "/" in multi[1] and ":" in multi[1]


def test_chart_price_levels_and_view_model_active_position() -> None:
    from datetime import UTC, datetime

    from trader.adapters.ui.chart_widget import LiveChartWidget
    from trader.domain.events import TradeClosed, TradeRecorded
    from trader.domain.models import TradeRecord

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "5m")
    assert vm.active_price_levels() == (None, None, None)

    sig = SignalSnapshot(
        symbol="BTCUSDT",
        timeframe="5m",
        stage=SignalStage.PREPARING,
        side=Side.BUY,
        confluences=3,
        max_confluences=4,
        price=45_000.0,
        timestamp_ms=1_700_000_300_000,
        indicators={"stop_suggest": 44_700.0, "target_suggest": 45_600.0},
        reason="EMA20>EMA50",
    )
    vm.on_event(SignalPreparing(signal=sig))
    assert vm.active_price_levels() == (45_000.0, 44_700.0, 45_600.0)

    # Una posición abierta tiene prioridad sobre los niveles sugeridos de la señal
    open_trade = TradeRecord(
        trade_id="t-1",
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="5m",
        side=Side.BUY,
        origin="manual",
        opened_at=datetime.now(UTC),
        entry_price=45_050.0,
        stop_loss=44_800.0,
        take_profit=45_550.0,
    )
    vm.on_event(TradeRecorded(trade=open_trade))
    assert vm.active_price_levels() == (45_050.0, 44_800.0, 45_550.0)

    chart = LiveChartWidget()
    chart.set_price_levels(*vm.active_price_levels())
    assert chart._entry_line.isVisible()
    assert chart._sl_line.isVisible()
    assert chart._tp_line.isVisible()

    # Al cerrar la operación y limpiar la señal, las líneas se ocultan
    closed_trade = TradeRecord(
        trade_id="t-1",
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="5m",
        side=Side.BUY,
        origin="manual",
        opened_at=open_trade.opened_at,
        entry_price=45_050.0,
        stop_loss=44_800.0,
        take_profit=45_550.0,
        closed_at=datetime.now(UTC),
        exit_price=45_550.0,
    )
    vm.on_event(TradeClosed(trade=closed_trade))
    vm.on_event(SignalCleared("BTCUSDT", "5m", 1_700_000_600_000, "cleared"))
    assert vm.active_price_levels() == (None, None, None)

    chart.set_price_levels(*vm.active_price_levels())
    assert not chart._entry_line.isVisible()
    assert not chart._sl_line.isVisible()
    assert not chart._tp_line.isVisible()
    chart.close()


def test_dashboard_phase1_tools_menu_alerts_tab_and_quick_trade() -> None:
    _ensure_app()
    vm = MarketViewModel("EURUSD", "5m")
    vm.on_event(FeedStatusChanged(status=FeedStatus.CONNECTED, detail="EUR/USD"))
    vm.on_event(
        LatencyUpdated(
            LatencySnapshot(
                symbol="EURUSD",
                network_ms=42.0,
                app_ms=0.7,
                clock_offset_ms=0.0,
                stale_seconds=0.0,
                status=LatencyStatus.OK,
                candle_age_ms=38_000.0,
            )
        )
    )
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], ["1m", "5m"])

    # Menú compacto Herramientas y pestañas (incluyendo Alertas, Estrategia, Gimnasio y Configuración)
    assert len(dash._tools_menu.actions()) >= 4
    assert dash._pages.count() == 7
    assert [b.text().strip() for b in dash._nav_buttons] == [
        "En Vivo",
        "Alertas",
        "Estrategia",
        "Backtest",
        "Gimnasio",
        "Diario",
        "Configuración",
    ]

    # Tooltip de conexión muestra edad de vela separada de la latencia de red
    assert "En vivo" in dash._lbl_latency_bar.text()
    assert "Edad de vela actual: 38.0 s" in dash._lbl_latency_bar.toolTip()

    # Botones directos de registro rápido emiten buy / sell
    emitted: list[str] = []
    dash.request_quick_trade.connect(emitted.append)
    dash._btn_quick_buy.click()
    dash._btn_quick_sell.click()
    assert emitted == ["buy", "sell"]
    dash.close()


def test_dashboard_sidebar_toggle_and_strategy_overview() -> None:
    from trader.domain.engine.rules import EngineParams

    _ensure_app()
    params = EngineParams(ema_fast=20, ema_slow=50, rsi_period=14, volume_multiplier=1.5)
    vm = MarketViewModel("BTCUSDT", "15m")
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], ["1m", "15m"], engine_params=params)

    # La barra lateral se oculta y despliega con el botón ☰
    assert not dash._sidebar.isHidden()
    dash._btn_toggle_sidebar.click()
    assert dash._sidebar.isHidden()
    dash._btn_toggle_sidebar.click()
    assert not dash._sidebar.isHidden()

    # La píldora de estrategia en la cabecera del gráfico abre la pestaña Estrategia
    dash._btn_strategy_pill.click()
    assert dash._pages.currentIndex() == 2

    # Al llegar una señal, la vista de Estrategia refleja los valores en vivo
    sig = SignalSnapshot(
        symbol="BTCUSDT",
        timeframe="15m",
        stage=SignalStage.PREPARING,
        side=Side.BUY,
        confluences=3,
        max_confluences=4,
        price=48_720.0,
        timestamp_ms=1_700_000_900_000,
        indicators={
            "ema_fast": 48_650.0,
            "ema_slow": 48_400.0,
            "rsi": 59.4,
            "atr": 145.5,
            "volume_ratio": 1.72,
        },
        reason="EMA20>EMA50",
    )
    vm.on_event(SignalPreparing(signal=sig))
    assert "59.4" in dash._strategy_widget._lbl_live_rsi.text()
    assert "1.72×" in dash._strategy_widget._lbl_live_vol.text()
    assert "145.50" in dash._strategy_widget._lbl_live_atr.text()
    assert "EMA 20" in dash._strategy_widget._lbl_live_ema.text()
    dash.close()


def test_qtawesome_icons_and_intraday_timeframe_buttons() -> None:
    from trader.adapters.feeds.resampling import INTRADAY_TIMEFRAMES, QUICK_TIMEFRAMES
    from trader.adapters.ui.icons import ICON_MAP, app_icon, app_pixmap

    _ensure_app()
    for name in ICON_MAP:
        assert not app_icon(name).isNull(), f"Icono nulo para {name}"
    assert not app_pixmap("live", size=18).isNull()

    # Incluye horas hasta 12h y excluye días
    assert "4h" in INTRADAY_TIMEFRAMES
    assert "12h" in INTRADAY_TIMEFRAMES
    assert "1d" not in INTRADAY_TIMEFRAMES

    vm = MarketViewModel("BTCUSDT", "5m")
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], INTRADAY_TIMEFRAMES)

    # El selector desplegable contiene todas las temporalidades (1m..12h)
    combo_tfs = tuple(
        dash._cmb_timeframe.itemData(i)
        for i in range(dash._cmb_timeframe.count())
        if isinstance(dash._cmb_timeframe.itemData(i), str)
    )
    assert combo_tfs == INTRADAY_TIMEFRAMES
    assert tuple(dash._tf_buttons.keys()) == QUICK_TIMEFRAMES

    changed: list[str] = []
    dash.request_change_timeframe.connect(changed.append)

    # Selección desde el selector desplegable (ej. 45m y 12h)
    idx_45 = dash._cmb_timeframe.findData("45m")
    assert idx_45 >= 0
    dash._cmb_timeframe.setCurrentIndex(idx_45)
    assert changed == ["45m"]
    assert vm.active_timeframe == "45m"

    # Botón rápido 4h en 1 clic
    dash._tf_buttons["4h"].click()
    assert changed == ["45m", "4h"]
    assert vm.active_timeframe == "4h"
    assert dash._cmb_timeframe.currentData() == "4h"
    assert dash._tf_buttons["4h"].isChecked()

    # Selección de 12h desde el selector
    idx_12h = dash._cmb_timeframe.findData("12h")
    dash._cmb_timeframe.setCurrentIndex(idx_12h)
    assert changed == ["45m", "4h", "12h"]
    assert vm.active_timeframe == "12h"
    dash.close()


def test_settings_widget_font_scaling_and_preferences_persistence(tmp_path: Path) -> None:
    from trader.config import UiPreferences, load_ui_preferences, mask_secret, save_ui_preferences

    assert mask_secret("") == "No configurada (modo gratuito Yahoo)"
    assert mask_secret("08e93ab41c1a4f37951b07ce2e44a539") == "08e9••••a539"

    pref_path = tmp_path / "ui_preferences.json"
    saved = UiPreferences(
        font_size=18,
        icon_size=22,
        visible_bars=120,
        show_grid=False,
        show_levels=False,
        default_timeframe="15m",
        overlay_opacity=0.85,
        ghost_opacity=0.50,
        sound_enabled=False,
    )
    save_ui_preferences(saved, pref_path)
    loaded = load_ui_preferences(pref_path)
    assert loaded == saved

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "5m")
    dash = DashboardWindow(vm, ["BTCUSDT"], ["1m", "5m", "15m"], preferences=UiPreferences(font_size=14))
    overlay = OverlayWindow(vm)
    dash.request_preferences_changed.connect(overlay.apply_preferences)

    # Cambiar a 18px y ocultar líneas SL/TP desde el panel de Configuración
    dash._settings_widget._font_preset_buttons[18].click()
    dash._settings_widget._chk_levels.setChecked(False)

    assert "font-size: 18px;" in dash.styleSheet()
    assert dash._prefs.font_size == 18
    assert overlay._font_size == 18

    dash._chart.set_price_levels(45_000.0, 44_700.0, 45_600.0)
    assert not dash._chart._sl_line.isVisible()

    # Guardar emite la señal con las preferencias actuales
    captured_saved: list[UiPreferences] = []
    dash.request_save_preferences.connect(captured_saved.append)
    dash._settings_widget._btn_save.click()
    assert len(captured_saved) == 1
    assert captured_saved[0].font_size == 18
    assert captured_saved[0].show_levels is False

    overlay.close()
    dash.close()


def test_flat_forex_candle_does_not_explode_vertically_and_time_axis_never_overlaps() -> None:
    from PySide6.QtGui import QImage, QPainter, QTransform

    from trader.adapters.ui.chart_widget import CandleTimeAxis, CandlestickItem

    _ensure_app()
    # Regresión: vela plana Forex (open==high==low==close) no debe pintar franja verde gigante
    candles = [
        Candle(
            market=MarketType.FOREX,
            symbol="EURUSD",
            timeframe="15m",
            open_time_ms=1_700_000_000_000,
            close_time_ms=1_700_000_899_999,
            open=1.0666,
            high=1.0670,
            low=1.0665,
            close=1.0669,
            volume=10.0,
            is_closed=True,
        ),
        Candle(
            market=MarketType.FOREX,
            symbol="EURUSD",
            timeframe="15m",
            open_time_ms=1_700_000_900_000,
            close_time_ms=1_700_001_799_999,
            open=1.06655,
            high=1.06655,
            low=1.06655,
            close=1.06655,
            volume=1.0,
            is_closed=False,
        ),
    ]
    item = CandlestickItem()
    item.set_candles(candles)

    img = QImage(400, 300, QImage.Format.Format_ARGB32)
    img.fill(0xFF000000)
    painter = QPainter(img)
    t = QTransform()
    t.scale(100.0, -150_000.0)
    t.translate(1.0, -1.0680)
    painter.setTransform(t)
    item.paint(painter)
    painter.end()

    greens_flat = [y for y in range(300) if (img.pixel(200, y) & 0x00FF00) > 0x8000]
    assert len(greens_flat) <= 10, f"La vela plana pintó {len(greens_flat)} píxeles verticales!"

    # Regresión: eje horario espacia etiquetas en zoom 1m para que nunca se encimen
    axis = CandleTimeAxis()
    axis.set_timestamps([1_700_000_000_000 + i * 60_000 for i in range(20)])
    tv = axis.tickValues(0.0, 12.0, 400.0)
    assert tv and len(tv[0][1]) <= 6


def test_live_position_banner_button_feedback_and_settings_banner() -> None:
    from datetime import UTC, datetime

    from trader.domain.events import TradeClosed, TradeRecorded
    from trader.domain.models import TradeRecord

    _ensure_app()
    vm = MarketViewModel("EURUSD", "5m")
    vm.watchlist_prices["EURUSD"] = 1.0670
    dash = DashboardWindow(vm, ["EURUSD"], ["1m", "5m"])

    # Botón Registrar Compra muestra confirmación inmediata
    dash._btn_quick_buy.click()
    assert "Compra registrada" in dash._btn_quick_buy.text()

    # Al abrir posición aparece el banner en vivo con PnL flotante
    trade = TradeRecord(
        trade_id="pos-1",
        market=MarketType.FOREX,
        symbol="EURUSD",
        timeframe="5m",
        side=Side.BUY,
        origin="manual",
        opened_at=datetime.now(UTC),
        entry_price=1.0660,
        stop_loss=1.0650,
        take_profit=1.0680,
    )
    vm.on_event(TradeRecorded(trade=trade))
    assert not dash._position_banner.isHidden()
    assert "GANANDO" in dash._lbl_pos_pnl.text()
    assert "+1.00R" in dash._lbl_pos_pnl.text()

    # Se puede ocultar y volver a mostrar con 1 clic
    dash._btn_pos_hide.click()
    assert dash._position_banner.isHidden()
    assert not dash._btn_pos_restore.isHidden()
    dash._btn_pos_restore.click()
    assert not dash._position_banner.isHidden()
    assert dash._btn_pos_restore.isHidden()

    # Al cerrar desaparece el banner
    closed = TradeRecord(
        trade_id="pos-1",
        market=MarketType.FOREX,
        symbol="EURUSD",
        timeframe="5m",
        side=Side.BUY,
        origin="manual",
        opened_at=trade.opened_at,
        entry_price=1.0660,
        stop_loss=1.0650,
        take_profit=1.0680,
        closed_at=datetime.now(UTC),
        exit_price=1.0670,
    )
    vm.on_event(TradeClosed(trade=closed))
    assert dash._position_banner.isHidden()

    # Configuración muestra banner visible arriba al guardar
    dash._settings_widget._btn_save.click()
    assert not dash._settings_widget._lbl_feedback.isHidden()
    assert "Guardado" in dash._settings_widget._btn_save.text()
    dash.close()


def test_phase2_ui_group_selector_didactic_cards_and_dynamic_overlays() -> None:
    from trader.domain.events import StrategyContextUpdated
    from trader.domain.strategies.protocol import ChartOverlay, OverlayKind

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")
    candles = [_candle(i, 45_000.0 + i * 5.0) for i in range(60)]
    vm.load_history("BTCUSDT", "15m", candles)
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], ["1m", "5m", "15m"])

    # Tarjetas didácticas de los 5 grupos núcleo construidas desde config/strategies.yaml
    assert len(dash._strategy_widget._card_widgets) == 5
    assert dash._cmb_group.count() == 5

    # Al cambiar a tendencia_institucional con Zona Dorada Fib, el gráfico activa SMA y caja Fib
    selected: list[str] = []
    dash.request_change_group.connect(selected.append)
    dash._strategy_widget.request_activate_group.emit("tendencia_institucional")
    assert selected == ["tendencia_institucional"]

    ctx = StrategyContextUpdated(
        symbol="BTCUSDT",
        timeframe="15m",
        group_id="tendencia_institucional",
        regime="trending",
        regime_reason="Mercado en TENDENCIA (ADX 28.0).",
        mtf_timeframe="4h",
        mtf_direction="alcista",
        mtf_aligned=True,
        recommendation_status="recomendado",
        recommendation_reason="Ideal ahora en 15m.",
        recommended_group_id="tendencia_institucional",
        mentor_message="Esperando retroceso a Zona Dorada 0.50–0.618.",
        volume_mode_note="",
        overlays=(
            ChartOverlay("sma_50", OverlayKind.SERIES, "SMA 50", "#38bdf8"),
            ChartOverlay("sma_200", OverlayKind.SERIES, "SMA 200", "#a855f7"),
            ChartOverlay("fib_golden_zone", OverlayKind.ZONE, "Zona Dorada", "#f59e0b", 45_100.0, 45_180.0),
        ),
        is_candle_closed=True,
    )
    vm.on_event(ctx)
    assert "TRENDING" in dash._lbl_mtf_regime.text()
    assert "4h" in dash._lbl_mtf_regime.text()
    assert "A favor" in dash._lbl_mtf_regime.text()
    # Primero activamos tendencia_institucional en el dashboard para que el contexto sea válido
    dash.set_active_group("tendencia_institucional")
    vm.on_event(ctx)
    assert "fib_golden_zone" in dash._chart._strategy_overlay_items
    assert "sma_50" in dash._chart._strategy_overlay_items
    assert "vwap" not in dash._chart._strategy_overlay_items
    dash.close()


def test_position_monitor_window_tracks_live_trades_and_dashboard_keeps_compact_min_width() -> None:
    from datetime import UTC, datetime

    from trader.adapters.ui.position_monitor_window import PositionMonitorWindow
    from trader.domain.events import TradeClosed, TradeRecorded
    from trader.domain.models import TradeRecord

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "1m")
    vm.watchlist_prices["BTCUSDT"] = 49_200.0
    dash = DashboardWindow(vm, ["BTCUSDT"], ["1m", "5m"])
    monitor = PositionMonitorWindow(vm)

    assert monitor._lbl_count.text() == "0 abiertas"

    trade = TradeRecord(
        trade_id="mon-1",
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="1m",
        side=Side.BUY,
        origin="manual",
        opened_at=datetime.now(UTC),
        entry_price=49_000.0,
        stop_loss=48_800.0,
        take_profit=49_400.0,
    )
    vm.on_event(TradeRecorded(trade=trade))
    assert monitor._lbl_count.text() == "1 abierta"
    # El banner inferior no debe inflar el ancho mínimo y bloquear pantalla completa
    assert dash._position_banner.minimumWidth() == 0

    opened_sig: list[bool] = []
    dash.request_open_position_monitor.connect(lambda: opened_sig.append(True))
    dash._btn_pos_popout.click()
    assert opened_sig == [True]

    vm.on_event(
        TradeClosed(
            trade=TradeRecord(
                trade_id="mon-1",
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="1m",
                side=Side.BUY,
                origin="manual",
                opened_at=trade.opened_at,
                entry_price=49_000.0,
                stop_loss=48_800.0,
                take_profit=49_400.0,
                closed_at=datetime.now(UTC),
                exit_price=49_200.0,
            )
        )
    )
    assert monitor._lbl_count.text() == "0 abiertas"
    monitor.close()
    dash.close()


def test_trade_levels_dialog_rr_breakeven_lock_and_static_chart_lines() -> None:
    from datetime import UTC, datetime

    from trader.adapters.ui.trade_levels_dialog import TradeLevelsDialog
    from trader.config import UiPreferences
    from trader.domain.events import TradeSlTpHit
    from trader.domain.models import TradeRecord

    _ensure_app()
    prefs = UiPreferences(
        default_rr_risk=1.0,
        default_rr_reward=2.0,
        auto_close_manual_sl_tp=True,
        lock_sl_widening=True,
    )

    # 1) Modal pre-operación: preset 0.5:1 -> TP = 2x distancia SL
    dlg_pre = TradeLevelsDialog(
        symbol="BTCUSDT",
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=104.0,
        atr=1.0,
        is_open_trade=False,
        current_price=100.0,
        prefs=prefs,
    )
    dlg_pre._rr_preset_buttons["0.5:1"].click()
    sl, tp, r_in, r_out, _atr_m, auto_c = dlg_pre.result_levels()
    assert sl == 98.0
    assert abs(tp - 104.0) < 1e-6
    assert r_in == 0.5 and r_out == 1.0
    assert auto_c is True
    assert "ATR" in dlg_pre._lbl_summary.text()

    # Editar TP manualmente recalcula R:R mostrado
    dlg_pre._spin_tp_price.setValue(106.0)
    assert abs(dlg_pre._spin_rr_reward.value() - 3.0) < 1e-2

    # Lado inválido deshabilita Guardar y muestra error
    dlg_pre._spin_sl_price.setValue(102.0)
    assert not dlg_pre._btn_save.isEnabled()
    assert not dlg_pre._lbl_error.isHidden()
    dlg_pre.close()

    # 2) Modal operación abierta en ganancia con candado lock_sl_widening=True:
    #    ampliar SL deshabilita Guardar; mover a Breakeven sí está permitido
    dlg_open = TradeLevelsDialog(
        symbol="BTCUSDT",
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=104.0,
        atr=1.0,
        is_open_trade=True,
        current_price=102.0,
        prefs=prefs,
    )
    dlg_open._spin_sl_price.setValue(96.0)
    assert not dlg_open._btn_save.isEnabled()
    assert "Candado disciplinario" in dlg_open._lbl_error.text()

    assert dlg_open._btn_breakeven.isEnabled()
    dlg_open._btn_breakeven.click()
    sl_be, _tp, _ri, _ro, _am, _ac = dlg_open.result_levels()
    assert sl_be == 100.0
    assert dlg_open._btn_save.isEnabled()
    assert "protegido" in dlg_open._lbl_audit_hint.text().lower()
    dlg_open.close()

    # 3) Líneas MI SL / MI TP estrictamente estáticas (movable=False) para 0% costo en FPS
    vm = MarketViewModel("BTCUSDT", "1m")
    dash = DashboardWindow(vm, ["BTCUSDT"], ["1m", "5m"], preferences=prefs)
    dash._chart.set_price_levels(100.0, 98.0, 104.0, is_position=False)
    assert not dash._chart._sl_line.movable
    assert not dash._chart._tp_line.movable
    dash._chart.set_price_levels(100.0, 98.0, 104.0, is_position=True)
    assert not dash._chart._sl_line.movable
    assert not dash._chart._tp_line.movable

    # Casilla de candado sincronizada en Configuración
    assert dash._settings_widget._chk_lock_sl_widening.isChecked()
    assert dash._settings_widget.current_preferences().lock_sl_widening is True

    # Botón Ajustar SL/TP emite señal
    opened: list[bool] = []
    dash.request_open_levels_dialog.connect(opened.append)
    dash._btn_adjust_levels.click()
    assert opened == [False]

    # Banner de toque SL/TP
    closed_t = TradeRecord(
        trade_id="hit-1",
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="1m",
        side=Side.BUY,
        origin="manual",
        opened_at=datetime.now(UTC),
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=104.0,
        closed_at=datetime.now(UTC),
        exit_price=104.0,
        pnl=200.0,
        r_multiple=2.0,
    )
    dash.show_sl_tp_hit_notice(
        TradeSlTpHit(trade=closed_t, hit_level="TP", hit_price=104.0, auto_closed=True)
    )
    assert not dash._sl_tp_hit_banner.isHidden()
    assert "Cerrada automáticamente" in dash._lbl_hit_msg.text()
    assert "+2.00R" in dash._lbl_hit_msg.text()
    dash.close()


def test_trade_levels_dialog_contextual_recommendation_and_non_blocking_warnings() -> None:
    from trader.adapters.ui.trade_levels_dialog import TradeLevelsDialog
    from trader.config import UiPreferences
    from trader.domain.journal.risk_advisor import RiskContext

    _ensure_app()
    prefs = UiPreferences(default_rr_risk=1.0, default_rr_reward=2.0, lock_sl_widening=True)

    # 1) Tarjeta 'Sugerido ahora' en tendencia_institucional + TRENDING + MTF a favor -> 1.5x ATR y 1:2.5
    ctx_trend = RiskContext(
        regime="trending",
        mtf_trend="alcista",
        relative_volume=1.8,
        has_real_volume=True,
        strategy_group_id="tendencia_institucional",
        timeframe="15m",
    )
    dlg = TradeLevelsDialog(
        symbol="BTCUSDT",
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=102.0,
        atr=1.0,
        is_open_trade=False,
        current_price=100.0,
        prefs=prefs,
        risk_context=ctx_trend,
    )
    assert "Sugerido ahora" in dlg._lbl_rec_title.text()
    assert "1:2.5" in dlg._lbl_rec_title.text()

    # Al pulsar 'Aplicar', actualiza SL, TP y R:R a la sugerencia (98.5 / 103.75 / 1:2.5)
    dlg._btn_apply_rec.click()
    sl, tp, r_in, r_out, atr_m, _auto_c = dlg.result_levels()
    assert abs(sl - 98.5) < 1e-6
    assert abs(tp - 103.75) < 1e-6
    assert r_in == 1.0 and abs(r_out - 2.5) < 1e-6
    assert atr_m == 1.5
    assert dlg._lbl_warnings.isHidden()
    assert dlg._btn_save.isEnabled()
    dlg.close()

    # 2) Avisos suaves en RANGING (SL < 0.75x ATR y TP >= 2.5R): visibles PERO NO bloquean Guardar
    ctx_range = RiskContext(
        regime="ranging",
        mtf_trend="bajista",
        relative_volume=1.0,
        has_real_volume=True,
        strategy_group_id="impulso_rapido",
        timeframe="5m",
    )
    dlg_warn = TradeLevelsDialog(
        symbol="BTCUSDT",
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=99.5,  # 0.5x ATR -> tight_sl
        take_profit=102.0,  # 4R en rango -> ambitious_tp
        atr=1.0,
        is_open_trade=False,
        current_price=100.0,
        prefs=prefs,
        risk_context=ctx_range,
    )
    assert not dlg_warn._lbl_warnings.isHidden()
    assert "SL muy ajustado" in dlg_warn._lbl_warnings.text()
    assert "Objetivo ambicioso" in dlg_warn._lbl_warnings.text()
    assert dlg_warn._btn_save.isEnabled()
    dlg_warn.close()

    # 3) Operación abierta con lock_sl_widening=True: si Aplicar ampliaría el SL, Guardar se bloquea
    dlg_lock = TradeLevelsDialog(
        symbol="BTCUSDT",
        side=Side.BUY,
        entry_price=100.0,
        stop_loss=99.2,  # SL actual más ceñido que el sugerido 98.5
        take_profit=102.0,
        atr=1.0,
        is_open_trade=True,
        current_price=100.5,
        prefs=prefs,
        risk_context=ctx_trend,
    )
    dlg_lock._btn_apply_rec.click()
    assert not dlg_lock._btn_save.isEnabled()
    assert "Candado disciplinario" in dlg_lock._lbl_error.text()
    # Si el usuario desmarca el candado en el propio modal, se habilita Guardar al instante
    dlg_lock._chk_lock_sl.setChecked(False)
    assert dlg_lock._btn_save.isEnabled()
    dlg_lock.close()


def test_strategy_dropdown_colors_recommendations_and_instant_overlay_refresh() -> None:
    from PySide6.QtGui import QBrush

    from trader.adapters.ui.theme import COLOR_GREEN, COLOR_RED

    _ensure_app()
    vm = MarketViewModel("EURUSD", "5m")
    candles = [_candle(i, 1.0650 + i * 0.0001) for i in range(60)]
    vm.load_history("EURUSD", "5m", candles)
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], ["1m", "5m", "15m", "1h", "4h"])

    # En Forex (EURUSD), VWAP debe aparecer en ROJO en el select y con icono de color
    dash.set_active_market_context(MarketType.FOREX)
    idx_vwap = dash._cmb_group.findData("flujo_intradia_vwap")
    idx_imp = dash._cmb_group.findData("impulso_rapido")
    assert idx_vwap >= 0 and idx_imp >= 0
    fg_vwap = dash._cmb_group.itemData(idx_vwap, Qt.ItemDataRole.ForegroundRole)
    fg_imp = dash._cmb_group.itemData(idx_imp, Qt.ItemDataRole.ForegroundRole)
    assert isinstance(fg_vwap, QBrush) and fg_vwap.color().name().lower() == COLOR_RED.lower()
    assert isinstance(fg_imp, QBrush) and fg_imp.color().name().lower() == COLOR_GREEN.lower()
    assert not dash._cmb_group.itemIcon(idx_vwap).isNull()

    # Cambiar de grupo redibuja overlays INMEDIATAMENTE sin mezclar líneas del grupo anterior
    dash._cmb_group.setCurrentIndex(dash._cmb_group.findData("ruptura_volatilidad"))
    active_keys = dash._chart.active_strategy_overlay_keys()
    assert {"bb_upper", "bb_lower", "bb_fill", "kc_upper", "kc_lower", "sma_200"}.issubset(active_keys)
    assert "ema_20" not in active_keys

    # Al volver a impulso_rapido, NO deben quedar líneas de Squeeze/Bollinger/Keltner ni SMA 200
    dash._cmb_group.setCurrentIndex(dash._cmb_group.findData("impulso_rapido"))
    active_keys = dash._chart.active_strategy_overlay_keys()
    assert active_keys == frozenset({"ema_20", "ema_50"})
    assert "Bollinger" not in dash._chart._lbl_legend.text()
    assert "Keltner" not in dash._chart._lbl_legend.text()
    dash.close()


def test_phase3_ui_gym_pause_swing_banner_mae_mfe_modal_and_duel(tmp_path: Path) -> None:
    from trader.adapters.storage.sqlite import SqliteStorageRepository
    from trader.adapters.ui.gym_widget import GymWidget
    from trader.adapters.ui.journal_widget import JournalWidget
    from trader.adapters.ui.trade_levels_dialog import TradeLevelsDialog
    from trader.application.gym_service import GymService
    from trader.application.journal_service import JournalService
    from trader.config import UiPreferences
    from trader.domain.journal.risk_advisor import HistoricalRiskHint, RiskContext

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "1m")
    candles = [_candle(i, 45_000.0 + i * 2.0) for i in range(80)]
    vm.load_history("BTCUSDT", "1m", candles)

    with SqliteStorageRepository(tmp_path / "p3_ui.db") as repo:
        repo.save_candles(candles)
        repo.flush()
        j_svc = JournalService(repo=repo)
        gym_svc = GymService(repo=repo, journal=j_svc)
        j_widget = JournalWidget(j_svc, vm)
        g_widget = GymWidget(gym_svc, vm)
        dash = DashboardWindow(
            vm,
            ["BTCUSDT"],
            ["1m", "5m", "15m", "1h", "4h"],
            journal_widget=j_widget,
            gym_widget=g_widget,
        )

        # 1) Aviso Swing aparece al usar Playbook Swing (tendencia_institucional) en 1m
        dash._on_group_selected_id("tendencia_institucional")
        assert not dash._swing_tf_banner.isHidden()

        # 2) Al entrar a pestaña Gimnasio, el gráfico En Vivo se pausa automáticamente
        assert not dash._live_chart_paused
        dash._select_page(dash._gym_page_idx)
        assert dash._live_chart_paused
        # Guía didáctica visible y ocultable + reset limpia la sesión
        assert not g_widget._guide_card.isHidden()
        g_widget._btn_toggle_guide.click()
        assert g_widget._guide_card.isHidden()
        g_widget._btn_toggle_guide.click()
        assert not g_widget._guide_card.isHidden()
        # Cargar sesión en Gimnasio: hereda el grupo activo de En Vivo (tendencia_institucional)
        # y colorea las recomendaciones del select de estrategias igual que en En Vivo
        from PySide6.QtGui import QBrush

        g_widget.load_current_asset_session()
        assert gym_svc.active
        assert "BTCUSDT" in g_widget._lbl_session_badge.text()
        assert "1m" in g_widget._lbl_session_badge.text()
        assert "SMA 50" in g_widget._chart._lbl_legend.text()
        assert "SMA 200" in g_widget._chart._lbl_legend.text()
        for idx_g in range(g_widget._cmb_group.count()):
            assert not g_widget._cmb_group.itemIcon(idx_g).isNull()
            assert isinstance(
                g_widget._cmb_group.itemData(idx_g, Qt.ItemDataRole.ForegroundRole),
                QBrush,
            )
        # Cambiar de estrategia en Gimnasio actualiza overlays, leyenda y motor AL INSTANTE sin avanzar vela
        rem_before = gym_svc.remaining_bars
        g_widget._cmb_group.setCurrentIndex(g_widget._cmb_group.findData("ruptura_volatilidad"))
        assert gym_svc.remaining_bars == rem_before
        assert {"bb_upper", "bb_lower", "kc_upper", "kc_lower"}.issubset(
            g_widget._chart.active_strategy_overlay_keys()
        )
        assert "Bollinger" in g_widget._chart._lbl_legend.text()
        assert "Keltner" in g_widget._chart._lbl_legend.text()
        g_widget._cmb_group.setCurrentIndex(g_widget._cmb_group.findData("impulso_rapido"))
        assert g_widget._chart.active_strategy_overlay_keys() == frozenset({"ema_20", "ema_50"})
        cur_c = gym_svc.current_candle()
        assert cur_c is not None
        g_widget._planned_sl_tp = (Side.BUY, cur_c.close - 50.0, cur_c.close + 100.0)
        g_widget._refresh_view()
        assert g_widget._chart._sl_line.isVisible()
        assert g_widget._chart._tp_line.isVisible()
        g_widget.step_one()
        # Entrar y cerrar un trade de Gimnasio con velas históricas (fecha pasada) debe verse en Diario -> Gimnasio
        # y NO debe contaminar Carril Manual ni vm.active_position
        g_widget.enter_trade(Side.BUY)
        assert vm.active_position is None
        assert not g_widget._btn_buy.isEnabled()
        assert "ya abierta" in g_widget._btn_buy.text().lower()
        assert "POSICIÓN ABIERTA" in g_widget._lbl_position.text()
        assert g_widget._btn_close.isEnabled()
        g_widget.close_open_trade()
        assert g_widget._btn_buy.isEnabled()
        assert "Entrar Compra" in g_widget._btn_buy.text()
        j_widget.set_origin_filter("manual")
        assert j_widget._trades_list.count() == 0
        g_widget._btn_open_gym_journal.click()
        assert dash._pages.currentIndex() == dash._journal_page_idx
        assert j_widget._origin_filter == "gym"
        assert j_widget._trades_list.count() == 1
        assert j_widget._kpi_ops[1].text() == "1"

        g_widget.reset_view()
        assert not gym_svc.active
        # Al cambiar de activo/temporalidad en En Vivo y volver a Gimnasio, _cmb_tf y badge se sincronizan
        vm.set_active("ETHUSDT", "15m")
        dash._select_page(dash._gym_page_idx)
        assert g_widget._cmb_tf.currentData() == "15m"
        assert "ETHUSDT" in g_widget._lbl_session_badge.text()
        assert "15m" in g_widget._lbl_session_badge.text()
        # Si el usuario selecciona otra TF (5m) teniendo 1m en En Vivo, remuestrea sin TypeError y carga sesión
        eth_1m = [
            Candle(
                market=MarketType.CRYPTO,
                symbol="ETHUSDT",
                timeframe="1m",
                open_time_ms=1_700_000_040_000 + i * 60_000,
                close_time_ms=1_700_000_040_000 + i * 60_000 + 59_999,
                open=1_530.0 + i * 0.1,
                high=1_532.0 + i * 0.1,
                low=1_529.0 + i * 0.1,
                close=1_531.0 + i * 0.1,
                volume=10.0,
                is_closed=True,
            )
            for i in range(180)
        ]
        vm.load_history("ETHUSDT", "1m", eth_1m)
        vm.set_active("ETHUSDT", "1m")
        dash._select_page(dash._gym_page_idx)
        g_widget._cmb_tf.setCurrentIndex(g_widget._cmb_tf.findData("5m"))
        assert "5m" in g_widget._lbl_session_badge.text()
        g_widget.load_current_asset_session()
        assert gym_svc.active
        assert gym_svc.remaining_bars > 0
        g_widget.reset_view()
        # Si la vista del gráfico quedó fuera de rango (pantalla vacía), ensure_visible_repaint() la re-enfoca
        dash._select_page(0)
        assert not dash._live_chart_paused
        dash._chart._plot.setYRange(1.0, 2.0, padding=0.0)
        dash._chart.ensure_visible_repaint()
        _xr, yr = dash._chart._plot.getViewBox().viewRange()
        assert yr[1] > 1_500.0
        # Botón de reset en Configuración existe y actualiza feedback
        assert hasattr(dash._settings_widget, "_btn_reset_gym")
        dash._settings_widget.notify_gym_reset(2)
        assert "2 práctica" in dash._settings_widget._lbl_feedback.text()

        # 3) TradeLevelsDialog muestra respaldo MAE/MFE real cuando HistoricalRiskHint está presente
        dlg = TradeLevelsDialog(
            symbol="BTCUSDT",
            side=Side.BUY,
            entry_price=45_000.0,
            stop_loss=44_700.0,
            take_profit=45_600.0,
            atr=200.0,
            is_open_trade=False,
            current_price=45_000.0,
            prefs=UiPreferences(),
            risk_context=RiskContext(
                regime="trending",
                historical_hint=HistoricalRiskHint(
                    sl_atr_mult=1.25,
                    rr_reward=2.1,
                    sample_size=42,
                    note="Respaldado por 42 trades: 75% de ganadoras retrocedió hasta 1.15× ATR.",
                ),
            ),
        )
        assert dlg._recommendation.source == "mae_mfe"
        assert "Respaldado por 42 trades" in dlg._lbl_rec_reason.text()
        assert dlg._spin_sl_price.minimumHeight() >= 32
        assert dlg._spin_tp_price.minimumHeight() >= 32
        dlg.close()

        # 4) JournalWidget expone selector de carril/origen y bloque Duelo
        assert j_widget._cmb_origin_filter.count() == 5
        assert "Tú (Manual)" in j_widget._lbl_duel_summary.text()

        # 5) Regresión X11/Windows: incluso con fuente grande (18px y 22px) el mínimo de ventana
        #    nunca supera 1150x600 para no bloquear minimizar/maximizar/pantalla completa
        for big_px in (18, 22):
            dash.apply_preferences(UiPreferences(font_size=big_px))
            ms = dash.minimumSizeHint()
            assert ms.width() <= 1150, f"Ancho mínimo demasiado grande ({ms.width()}) con {big_px}px"
            assert ms.height() <= 600, f"Alto mínimo demasiado grande ({ms.height()}) con {big_px}px"
        dash.close()


def test_chart_deterministic_overlays_zero_leaks_zorder_palette_legend_and_stale_guard() -> None:
    import re

    import pyqtgraph as pg

    from trader.adapters.ui.theme import (
        INDICATOR_STYLES,
        Z_CANDLES,
        Z_FILL,
        Z_INDICATORS,
        Z_OVERLAYS_TOP,
    )
    from trader.domain.events import StrategyContextUpdated
    from trader.domain.strategies.protocol import ChartOverlay, OverlayKind

    _ensure_app()

    # 0) CERO códigos hexadecimales dispersos en chart_widget.py (todo vive en theme.py)
    chart_src = (
        Path(__file__).resolve().parents[2] / "src" / "trader" / "adapters" / "ui" / "chart_widget.py"
    ).read_text(encoding="utf-8")
    assert not re.findall(r"#[0-9a-fA-F]{6}\b", chart_src), (
        "chart_widget.py no debe contener colores hexadecimales hardcodeados"
    )

    vm = MarketViewModel("BTCUSDT", "15m")
    candles = [_candle(i, 45_000.0 + i * 8.0) for i in range(230)]
    vm.load_history("BTCUSDT", "15m", candles)
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], ["1m", "5m", "15m", "1h", "4h"])
    chart = dash._chart
    plot_item = chart._plot.getPlotItem()

    # Fijamos una operación abierta real en el ViewModel para verificar que las capas protegidas
    # jamás se borran al cambiar de estrategia ni al llamar clear_strategy_overlays()
    from datetime import UTC, datetime

    from trader.domain.events import TradeRecorded
    from trader.domain.models import TradeRecord

    vm.on_event(
        TradeRecorded(
            trade=TradeRecord(
                trade_id="overlay-guard-1",
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="15m",
                side=Side.BUY,
                origin="manual",
                opened_at=datetime.now(UTC),
                entry_price=46_500.0,
                stop_loss=46_200.0,
                take_profit=47_100.0,
            )
        )
    )
    assert chart._entry_line.isVisible()
    assert chart._sl_line.isVisible()
    assert chart._tp_line.isVisible()
    assert not chart._sl_line.movable
    assert not chart._tp_line.movable

    # 1) Cambio rápido repetido entre los 5 playbooks -> PlotItem.items NO crece (0 fugas / 0 duplicados)
    all_groups = [
        "impulso_rapido",
        "tendencia_institucional",
        "cazador_rangos",
        "ruptura_volatilidad",
        "flujo_intradia_vwap",
    ]
    baseline_counts: dict[str, int] = {}
    for cycle in range(3):
        for gid in all_groups:
            dash._on_group_selected_id(gid)
            if gid == "tendencia_institucional":
                vm.on_event(
                    StrategyContextUpdated(
                        symbol="BTCUSDT",
                        timeframe="15m",
                        group_id=gid,
                        regime="trending",
                        regime_reason="Tendencia.",
                        mtf_timeframe="4h",
                        mtf_direction="alcista",
                        mtf_aligned=True,
                        recommendation_status="recomendado",
                        recommendation_reason="Ok",
                        recommended_group_id=gid,
                        mentor_message="Fib listo",
                        volume_mode_note="",
                        overlays=(
                            ChartOverlay("sma_50", OverlayKind.SERIES, "SMA 50", ""),
                            ChartOverlay("sma_200", OverlayKind.SERIES, "SMA 200", ""),
                            ChartOverlay("fib_golden_zone", OverlayKind.ZONE, "Fib", "", 46_000.0, 46_200.0),
                            ChartOverlay("fib_382", OverlayKind.LEVEL, "Fib 0.382", "", 46_300.0),
                            ChartOverlay("fib_618", OverlayKind.LEVEL, "Fib 0.618", "", 46_000.0),
                        ),
                        is_candle_closed=True,
                    )
                )
            elif gid == "flujo_intradia_vwap":
                vm.on_event(
                    StrategyContextUpdated(
                        symbol="BTCUSDT",
                        timeframe="15m",
                        group_id=gid,
                        regime="trending",
                        regime_reason="Tendencia.",
                        mtf_timeframe="4h",
                        mtf_direction="alcista",
                        mtf_aligned=True,
                        recommendation_status="recomendado",
                        recommendation_reason="Ok",
                        recommended_group_id=gid,
                        mentor_message="VWAP listo",
                        volume_mode_note="",
                        overlays=(
                            ChartOverlay("vwap", OverlayKind.SERIES, "VWAP", ""),
                            ChartOverlay("ema_20", OverlayKind.SERIES, "EMA 20", ""),
                            ChartOverlay("pivot_high", OverlayKind.LEVEL, "Resistencia", "", 46_900.0),
                            ChartOverlay("pivot_low", OverlayKind.LEVEL, "Soporte", "", 46_100.0),
                        ),
                        is_candle_closed=True,
                    )
                )
            count_now = len(plot_item.items)
            if cycle == 0:
                baseline_counts[gid] = count_now
            else:
                assert count_now == baseline_counts[gid], (
                    f"Fuga o duplicación de ítems en {gid}: ciclo {cycle} tiene {count_now} vs {baseline_counts[gid]}"
                )

    # 2) Verificar Z-Value estricto y colores exactos de INDICATOR_STYLES en ruptura_volatilidad (Bollinger+Keltner+SMA200)
    dash._on_group_selected_id("ruptura_volatilidad")
    items = chart._strategy_overlay_items
    assert {"bb_upper", "bb_mid", "bb_lower", "bb_fill", "kc_upper", "kc_lower", "sma_200"} == set(items.keys())
    assert items["bb_fill"].zValue() == Z_FILL
    assert chart._candles_item.zValue() == Z_CANDLES
    assert items["bb_upper"].zValue() == Z_INDICATORS
    assert items["kc_upper"].zValue() == Z_INDICATORS
    assert items["sma_200"].zValue() == Z_INDICATORS
    assert chart._sl_line.zValue() == Z_OVERLAYS_TOP
    assert chart._tp_line.zValue() == Z_OVERLAYS_TOP
    assert Z_FILL < Z_CANDLES < Z_INDICATORS < Z_OVERLAYS_TOP
    for key in ("bb_upper", "bb_mid", "kc_upper", "sma_200"):
        curve = items[key]
        assert isinstance(curve, pg.PlotDataItem)
        assert curve.opts["pen"].color().name().upper() == INDICATOR_STYLES[key].color.upper()

    # 3) Leyenda flotante: transparente a ratón, muestra nombres + últimos valores numéricos solo del grupo activo
    assert chart._lbl_legend.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    legend_html = chart._lbl_legend.text()
    assert "Bollinger:" in legend_html
    assert "Keltner:" in legend_html
    assert "SMA 200:" in legend_html
    assert "EMA 20" not in legend_html
    assert "VWAP" not in legend_html

    # 4) Stale Event Guard: al cambiar a impulso_rapido, un evento rezagado de ruptura_volatilidad o generación vieja se descarta
    old_gen = vm.context_generation
    dash._on_group_selected_id("impulso_rapido")
    assert vm.context_generation > old_gen
    stale_ctx = StrategyContextUpdated(
        symbol="BTCUSDT",
        timeframe="15m",
        group_id="ruptura_volatilidad",
        regime="squeeze",
        regime_reason="Squeeze viejo",
        mtf_timeframe="4h",
        mtf_direction="alcista",
        mtf_aligned=True,
        recommendation_status="recomendado",
        recommendation_reason="Viejo",
        recommended_group_id="ruptura_volatilidad",
        mentor_message="Stale",
        volume_mode_note="",
        overlays=(
            ChartOverlay("kc_upper", OverlayKind.SERIES, "Keltner", ""),
            ChartOverlay("sma_200", OverlayKind.SERIES, "SMA 200", ""),
        ),
        is_candle_closed=True,
    )
    vm.on_event(stale_ctx, generation=old_gen)
    chart.update_dynamic_overlays({"kc_upper": [45_000.0]}, group_id="ruptura_volatilidad", generation=old_gen)
    assert set(chart._strategy_overlay_items.keys()) == {"ema_20", "ema_50"}
    assert "Keltner" not in chart._lbl_legend.text()
    assert "EMA 20:" in chart._lbl_legend.text()
    assert "EMA 50:" in chart._lbl_legend.text()

    # 5) clear_strategy_overlays() limpia líneas de estrategia pero preserva MI ENTRADA / MI SL / MI TP
    chart.clear_strategy_overlays()
    assert len(chart._strategy_overlay_items) == 0
    assert chart._entry_line.isVisible()
    assert chart._sl_line.isVisible()
    assert chart._tp_line.isVisible()

    # Eje horario con más de 24h ("DD/MM HH:MM"): debe reducir la cantidad de ticks para no encimarse
    axis = chart._time_axis
    ts_multiday = [1_700_000_000_000 + i * 900_000 for i in range(200)]  # 200 velas de 15m (~50h)
    axis.set_timestamps(ts_multiday)
    tv_md = axis.tickValues(160.0, 199.0, 750.0)
    assert tv_md and len(tv_md[0][1]) <= 6, f"Demasiadas etiquetas DD/MM HH:MM en 750px: {tv_md}"

    # 6) Auto-encuadre vertical inteligente: una SMA 200 muy lejana NO aplasta el rango Y de las velas
    chart.update_dynamic_overlays(
        {"sma_200": [10_000.0] * len(candles)},
        group_id="tendencia_institucional",
    )
    chart.fit_to_candles()
    _x_range, y_range = chart._plot.getViewBox().viewRange()
    assert y_range[0] > 40_000.0, f"SMA 200 lejana aplastó el eje Y: {y_range}"
    dash.close()


def test_phase4_ui_autopilot_criterio_ia_learning_tab_settings_and_min_size(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from trader.adapters.ml.scorer import BayesianLogisticScorer
    from trader.adapters.storage.sqlite import SqliteStorageRepository
    from trader.adapters.ui.backtest_widget import BacktestWidget
    from trader.application.learning_service import LearningService
    from trader.config import UiPreferences
    from trader.domain.backtest.models import BacktestConfig
    from trader.domain.engine.rules import EngineParams
    from trader.domain.events import AutoPilotStateChanged, SignalScoredEvent
    from trader.domain.learning.models import ScoreReason, SignalScore, TuningProposal

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")
    candles = [_candle(i, 50_000.0 + i * 5.0) for i in range(80)]
    vm.load_history("BTCUSDT", "15m", candles)

    with SqliteStorageRepository(tmp_path / "p4_ui.db") as repo:
        scorer = BayesianLogisticScorer()
        learning = LearningService(repo=repo, scorer=scorer, db_path=tmp_path / "p4_ui.db")
        repo.save_tuning_proposal(
            TuningProposal(
                proposal_id="prop:BTCUSDT:15m:impulso_rapido:sl_atr",
                symbol="BTCUSDT",
                timeframe="15m",
                strategy_group_id="impulso_rapido",
                title="Ampliar SL sugerido a 1.65× ATR en BTCUSDT 15m",
                rationale="Evidencia de prueba (16 ops).",
                evidence_count=16,
                suggested_change={"default_sl_atr_mult": 1.65},
                status="PENDING",
                created_at=datetime.now(UTC),
            )
        )
        repo.flush()

        bt_widget = BacktestWidget(
            vm=vm,
            db_path=tmp_path / "p4_ui.db",
            engine_params=EngineParams(),
            backtest_config=BacktestConfig(),
            learning_service=learning,
        )
        dash = DashboardWindow(
            vm,
            ["BTCUSDT", "EURUSD"],
            ["1m", "5m", "15m", "1h", "4h"],
            backtest_widget=bt_widget,
        )

        # 1) Botón Auto (Solo Paper) presente y refleja estados OFF -> ACTIVO -> FRENADO
        assert dash._btn_autopilot.text() == "Auto: OFF"
        vm.on_event(AutoPilotStateChanged(enabled=True, braked=False, reason="Activo"))
        assert "ACTIVO" in dash._btn_autopilot.text()
        vm.on_event(
            AutoPilotStateChanged(
                enabled=False,
                braked=True,
                reason="Freno automático: 3 pérdidas seguidas",
                consecutive_losses=3,
            )
        )
        assert "FRENADO" in dash._btn_autopilot.text()

        # 1b) Niveles planeados viejos de un lado opuesto o atravesados por el precio se descartan automáticamente
        # (nunca deja SL y TP ambos por encima de una señal de VENTA ni pisa sugerencias dinámicas en modo Auto)
        vm.watchlist_prices["BTCUSDT"] = 47_784.0
        vm.set_planned_levels("BTCUSDT", Side.BUY, 47_912.79, 48_449.97)
        vm.signal = SignalSnapshot(
            symbol="BTCUSDT",
            timeframe="15m",
            stage=SignalStage.PREPARING,
            side=Side.SELL,
            confluences=3,
            max_confluences=4,
            price=47_784.0,
            timestamp_ms=1_700_000_000_000,
            indicators={"stop_suggest": 47_925.0, "target_suggest": 47_500.0},
        )
        entry_v, sl_v, tp_v, is_pos_v = vm.active_levels_info()
        assert not is_pos_v
        assert sl_v == 47_925.0 and tp_v == 47_500.0 and entry_v == 47_784.0
        assert vm.planned_levels_for("BTCUSDT", Side.BUY) is None

        # 2) Tarjeta Criterio IA muestra P(TP), badge y Top 3 razones (+/-)
        score = SignalScore(
            probability_tp=0.64,
            expected_r=0.92,
            confidence="Calibrado",
            reasons=(
                ScoreReason("A favor de MTF 1h", 11.0, "+"),
                ScoreReason("Volumen real sólido", 7.5, "+"),
                ScoreReason("Objetivo exigente", -3.0, "-"),
            ),
            suggested_action="OPERAR",
            risk_multiplier=1.25,
            source="hybrid_logistic",
            sample_size=32,
        )
        vm.on_event(
            SignalScoredEvent(
                symbol="BTCUSDT",
                timeframe="15m",
                strategy_group_id="impulso_rapido",
                side="buy",
                score=score,
            )
        )
        assert "64%" in dash._lbl_ai_prob.text()
        assert "Calibrado" in dash._lbl_ai_conf.text()
        assert "A favor de MTF 1h" in dash._lbl_ai_reasons.text()

        # 3) BacktestWidget tiene 3 pestañas: Backtest | Auto-Estudio | Aprendizaje (Fase 4)
        assert bt_widget._tabs.count() == 3
        bt_widget.refresh_learning_panel()
        assert bt_widget._proposals_container.count() >= 1

        # 4) Configuración expone parámetros Auto (incluyendo tope global), capital/riesgo Paper y botón reiniciar pesos
        from trader.domain.events import AutoPilotSignalSkipped

        vm.on_event(
            AutoPilotSignalSkipped(
                symbol="ETHUSDT",
                timeframe="15m",
                reason="Auto omitió señal en ETHUSDT: cupo global 3/3 posiciones abiertas.",
                open_count=3,
                max_open=3,
            )
        )
        assert any("AUTO CUPO (3/3)" in a.label for a in vm.alerts)

        prefs = UiPreferences(
            auto_min_probability=0.60,
            auto_max_consecutive_losses=4,
            max_auto_open_positions=5,
            auto_allow_playbook_switch=False,
            paper_initial_balance=500.0,
            paper_risk_per_trade_pct=2.5,
        )
        dash._settings_widget.load_preferences(prefs)
        cur_p = dash._settings_widget.current_preferences()
        assert cur_p.auto_min_probability == 0.60
        assert cur_p.auto_max_consecutive_losses == 4
        assert cur_p.max_auto_open_positions == 5
        assert cur_p.auto_allow_playbook_switch is False
        assert cur_p.paper_initial_balance == 500.0
        assert cur_p.paper_risk_per_trade_pct == 2.5
        assert hasattr(dash._settings_widget, "_btn_reset_learning")
        assert hasattr(dash._settings_widget, "_btn_apply_paper")
        assert hasattr(dash._settings_widget, "_spin_auto_max_open")

        # 5) Invariante X11/Windows intacto: minimumSizeHint <= 1150x600 incluso a 22px
        for big_px in (18, 22):
            dash.apply_preferences(UiPreferences(font_size=big_px))
            ms = dash.minimumSizeHint()
            assert ms.width() <= 1150, f"Ancho mínimo excedido ({ms.width()}) con {big_px}px"
            assert ms.height() <= 600, f"Alto mínimo excedido ({ms.height()}) con {big_px}px"
        dash.close()


def test_five_clarity_adjustments_auto_banner_alerts_playbook_pills_and_crossed_levels() -> None:
    """Verifica los 5 ajustes de claridad: banner Auto, alerta AUTO CAMBIO, confirm_candles, 4 cajitas y Sug. SL/TP."""
    from datetime import UTC, datetime

    from trader.config import UiPreferences
    from trader.domain.events import (
        AutoPilotGroupSwitched,
        AutoPilotStateChanged,
        AutoPilotSwitchProgress,
        StrategyContextUpdated,
        TradeRecorded,
    )
    from trader.domain.models import TradeRecord
    from trader.domain.strategies.protocol import StrategyRole, StrategyVote

    _ensure_app()
    vm = MarketViewModel("ETHUSDT", "15m")
    candles = [_candle(i, 1_550.0 + i * 0.2) for i in range(60)]
    vm.load_history("ETHUSDT", "15m", candles)
    dash = DashboardWindow(vm, ["BTCUSDT", "ETHUSDT"], ["1m", "5m", "15m", "1h", "4h"])

    # Cambio 3: control auto_playbook_confirm_candles (1..5) y auto_asset_idle_candles (2..20) en SettingsWidget
    from trader.domain.events import AutoPilotAssetSwitched

    p_in = UiPreferences(
        auto_playbook_confirm_candles=4,
        auto_allow_asset_rotation=True,
        auto_asset_idle_candles=5,
    )
    dash._settings_widget.load_preferences(p_in)
    assert dash._settings_widget._spin_auto_confirm_candles.value() == 4
    assert dash._settings_widget._chk_auto_asset_rotation.isChecked() is True
    assert dash._settings_widget._spin_auto_idle_candles.value() == 5
    cur_p = dash._settings_widget.current_preferences()
    assert cur_p.auto_playbook_confirm_candles == 4
    assert cur_p.auto_allow_asset_rotation is True
    assert cur_p.auto_asset_idle_candles == 5

    vm.on_event(
        AutoPilotAssetSwitched(
            previous_symbol="ETHUSDT",
            new_symbol="SOLUSDT",
            timeframe="5m",
            reason="ETHUSDT sin volumen → SOLUSDT activo",
            previous_score=28.0,
            new_score=76.0,
        )
    )
    assert any("AUTO PAR · ETHUSDT → SOLUSDT" in a.label for a in vm.alerts)

    # Cambio 4: micro-etiqueta de estilo y 4 cajitas coherentes con Cazador de Rangos (3/4)
    dash.set_active_group("cazador_rangos")
    assert dash._lbl_group_style.text() == "Reversión (contra-extremo)"
    votes_3_of_4 = (
        StrategyVote("range_adx_filter", StrategyRole.FILTER, Side.SELL, True, 1, 1, "ADX 16.0 < 20 (rango)", short_label="Rango ADX"),
        StrategyVote("bollinger_touch", StrategyRole.SETUP, Side.SELL, True, 1, 1, "Toque banda extrema Bollinger", short_label="Banda BB"),
        StrategyVote("rsi_extreme", StrategyRole.TRIGGER, Side.SELL, True, 1, 1, "RSI extremo (72.4)", short_label="RSI Extremo"),
        StrategyVote("band_reentry", StrategyRole.TRIGGER, None, False, 0, 1, "Cierre de regreso dentro de banda", short_label="Regreso BB"),
    )
    vm.signal = SignalSnapshot(
        symbol="ETHUSDT",
        timeframe="15m",
        stage=SignalStage.PREPARING,
        side=Side.SELL,
        confluences=3,
        max_confluences=4,
        price=1_559.52,
        timestamp_ms=1_700_000_000_000,
        indicators={"stop_suggest": 1_567.25, "target_suggest": 1_544.69},
    )
    ctx_range = StrategyContextUpdated(
        symbol="ETHUSDT",
        timeframe="15m",
        group_id="cazador_rangos",
        regime="trending",
        regime_reason="Tendencia iniciando",
        mtf_timeframe="4h",
        mtf_direction="alcista",
        mtf_aligned=False,
        recommendation_status="no_recomendado",
        recommendation_reason="Rango roto",
        recommended_group_id="impulso_rapido",
        mentor_message="Precio extendido en extremo: espera cierre volviendo hacia dentro de la banda.",
        votes=votes_3_of_4,
        is_candle_closed=True,
    )
    vm.on_event(ctx_range)
    dash.refresh_state()

    # Exactamente 3 cajitas verdes y 1 pendiente con las etiquetas de Cazador de Rangos
    pills = (dash._pill_trend, dash._pill_rsi, dash._pill_price, dash._pill_vol)
    assert [p.text() for p in pills] == ["Rango ADX", "Banda BB", "RSI Extremo", "Regreso BB"]
    assert sum(1 for p in pills if p._passed) == 3
    assert pills[3]._passed is False

    # Verificar micro-etiquetas de todos los playbooks núcleo
    dash.set_active_group("impulso_rapido")
    assert dash._lbl_group_style.text() == "Tendencia"
    dash.set_active_group("ruptura_volatilidad")
    assert dash._lbl_group_style.text() == "Ruptura"
    dash.set_active_group("flujo_intradia_vwap")
    assert dash._lbl_group_style.text() == "Intradía"
    dash.set_active_group("cazador_rangos")
    vm.on_event(ctx_range)

    # Cambio 1: Banner manual cuando Auto está OFF vs Banner de progreso cuando Auto está ACTIVO
    dash.refresh_state()
    assert not dash._regime_banner.isHidden()
    assert "se recomienda cambiar" in dash._lbl_regime_suggest.text()
    assert dash._btn_accept_suggest.text() == "Cambiar"

    # Encender Auto + emitir progreso vela 1/2
    vm.on_event(AutoPilotStateChanged(enabled=True, braked=False, reason="Auto activo"))
    vm.on_event(
        AutoPilotSwitchProgress(
            symbol="ETHUSDT",
            timeframe="15m",
            target_group_id="impulso_rapido",
            target_group_name="Impulso Rápido (EMA + RSI)",
            regime="trending",
            streak=1,
            required_candles=2,
            blocked_by_open_position=False,
        )
    )
    dash.refresh_state()
    assert "Auto: confirmando cambio a 'Impulso Rápido" in dash._lbl_regime_suggest.text()
    assert "vela 1/2 cerrada" in dash._lbl_regime_suggest.text()
    assert dash._btn_accept_suggest.text() == "Cambiar ya"

    # Con operación abierta bloqueando la rotación
    vm.on_event(
        AutoPilotSwitchProgress(
            symbol="ETHUSDT",
            timeframe="15m",
            target_group_id="impulso_rapido",
            target_group_name="Impulso Rápido (EMA + RSI)",
            regime="trending",
            streak=0,
            required_candles=2,
            blocked_by_open_position=True,
        )
    )
    dash.refresh_state()
    assert "esperando cierre de operación abierta" in dash._lbl_regime_suggest.text()

    # Cambio 2: Al producirse AutoPilotGroupSwitched, registra en Alertas y conserva mensaje en barra de estado
    status_msgs: list[str] = []
    vm.status_message.connect(status_msgs.append)
    vm.on_event(
        AutoPilotGroupSwitched(
            symbol="ETHUSDT",
            timeframe="15m",
            previous_group_id="cazador_rangos",
            new_group_id="impulso_rapido",
            new_group_name="Impulso Rápido (EMA + RSI)",
            reason="2 velas cerradas en régimen TRENDING (temporalidad 15m fija).",
        )
    )
    assert any("AUTO CAMBIO · Impulso Rápido" in a.label for a in vm.alerts)
    assert any("AUTO CAMBIO · Impulso Rápido" in m for m in status_msgs)

    # Cambio 5: Ocultar Sug. SL / Sug. TP en PREPARANDO cuando el precio intravela cruza el nivel
    chart = dash._chart
    # Venta sugerida: entrada 1559.52, SL 1567.25, TP 1544.69 -> con precio 1560.0 (dentro) SÍ se muestran
    chart.set_price_levels(1_559.52, 1_567.25, 1_544.69, is_position=False, live_price=1_560.0)
    assert chart._sl_line.isVisible() and chart._tp_line.isVisible()
    # Si el precio intravela salta a 1573.21 (cruzó Sug. SL 1567.25) -> se ocultan temporalmente
    chart.set_price_levels(1_559.52, 1_567.25, 1_544.69, is_position=False, live_price=1_573.21)
    assert not chart._sl_line.isVisible() and not chart._tp_line.isVisible() and not chart._entry_line.isVisible()
    # Pero con posición ABIERTA (is_position=True), MI SL / MI TP SIEMPRE siguen visibles y estáticos (movable=False)
    vm.on_event(
        TradeRecorded(
            trade=TradeRecord(
                trade_id="open-pos-1",
                market=MarketType.CRYPTO,
                symbol="ETHUSDT",
                timeframe="15m",
                side=Side.SELL,
                origin="paper_signal",
                opened_at=datetime.now(UTC),
                entry_price=1_559.52,
                stop_loss=1_567.25,
                take_profit=1_544.69,
            )
        )
    )
    chart.set_price_levels(1_559.52, 1_567.25, 1_544.69, is_position=True, live_price=1_573.21)
    assert chart._entry_line.isVisible() and chart._sl_line.isVisible() and chart._tp_line.isVisible()
    assert not chart._sl_line.movable and not chart._tp_line.movable

    # Invariante minimumSizeHint <= 1150x600 a 22px con la nueva micro-etiqueta de estilo
    dash.apply_preferences(UiPreferences(font_size=22))
    ms = dash.minimumSizeHint()
    assert ms.width() <= 1150 and ms.height() <= 600
    dash.close()


def test_bloque1_ui_settings_friction_correlation_cooldown_be_trailing_alerts_and_min_size() -> None:
    """Bloque 1 UI: controles de fricción/perfil, correlación, cooldown, Auto-BE/Trailing, alertas, Criterio IA pool y minSize."""
    from trader.config import UiPreferences
    from trader.domain.events import AutoPilotSignalSkipped, SignalScoredEvent
    from trader.domain.learning.models import ScoreReason, SignalScore

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")
    candles = [_candle(i, 50_000.0 + i * 5.0) for i in range(60)]
    vm.load_history("BTCUSDT", "15m", candles)
    dash = DashboardWindow(vm, ["BTCUSDT", "ETHUSDT"], ["1m", "5m", "15m", "1h", "4h"])

    # 1) Controles de Bloque 1 en SettingsWidget + selector de perfil Spot/Futuros
    sw = dash._settings_widget
    p_in = UiPreferences(
        paper_fee_bps_per_side=4.0,
        paper_spread_bps=2.0,
        auto_max_friction_r=0.30,
        auto_max_same_side_positions=3,
        auto_sl_cooldown_candles=5,
        paper_auto_breakeven_enabled=True,
        paper_auto_breakeven_trigger_r=1.35,
        paper_auto_trailing_enabled=True,
        paper_auto_trailing_trigger_r=1.75,
        paper_auto_trailing_atr_mult=1.2,
    )
    sw.load_preferences(p_in)
    p_out = sw.current_preferences()
    assert p_out.paper_fee_bps_per_side == 4.0
    assert p_out.paper_spread_bps == 2.0
    assert p_out.auto_max_friction_r == 0.30
    assert p_out.auto_max_same_side_positions == 3
    assert p_out.auto_sl_cooldown_candles == 5
    assert p_out.paper_auto_breakeven_enabled is True
    assert p_out.paper_auto_breakeven_trigger_r == 1.35
    assert p_out.paper_auto_trailing_enabled is True
    assert p_out.paper_auto_trailing_trigger_r == 1.75
    assert p_out.paper_auto_trailing_atr_mult == 1.2
    assert sw._cmb_fee_profile.currentData() == "futures"

    # Cambiar perfil a Spot (10+2 bps)
    idx_spot = sw._cmb_fee_profile.findData("spot")
    assert idx_spot >= 0
    sw._cmb_fee_profile.setCurrentIndex(idx_spot)
    assert sw.current_preferences().paper_fee_bps_per_side == 10.0
    assert sw.current_preferences().paper_spread_bps == 2.0

    # 2) Alertas diferenciadas: AUTO FRICCIÓN, AUTO CORRELACIÓN y AUTO COOLDOWN
    vm.on_event(
        AutoPilotSignalSkipped(
            symbol="BTCUSDT",
            timeframe="1m",
            reason="BTCUSDT 1m: comisiones consumen 0.82R (máx. 0.35R)",
            category="friction",
        )
    )
    vm.on_event(
        AutoPilotSignalSkipped(
            symbol="SOLUSDT",
            timeframe="15m",
            reason="Máx. 2 SELL abiertas en Cripto",
            category="correlation",
        )
    )
    vm.on_event(
        AutoPilotSignalSkipped(
            symbol="ETHUSDT",
            timeframe="15m",
            reason="ETHUSDT esperando 2/3 velas tras SL",
            category="cooldown",
        )
    )
    labels = [a.label for a in vm.alerts]
    assert any("AUTO FRICCIÓN" in lbl for lbl in labels)
    assert any("AUTO CORRELACIÓN" in lbl for lbl in labels)
    assert any("AUTO COOLDOWN" in lbl for lbl in labels)

    # 3) Tarjeta Criterio IA muestra el origen del pool (ej. 'Calibrado (pool Cripto 15m: 24)')
    vm.on_event(
        SignalScoredEvent(
            symbol="BTCUSDT",
            timeframe="15m",
            strategy_group_id="impulso_rapido",
            side="buy",
            score=SignalScore(
                probability_tp=0.61,
                expected_r=0.83,
                confidence="Calibrado",
                reasons=(ScoreReason("A favor de MTF 1h", 9.0, "+"),),
                suggested_action="OPERAR",
                risk_multiplier=1.1,
                source="bayesian",
                sample_size=24,
                calibration_origin="pool Cripto 15m: 24",
            ),
        )
    )
    assert "pool Cripto 15m: 24" in dash._lbl_ai_conf.text()

    # 4) Invariante X11/Windows intacto: minimumSizeHint <= 1150x600 incluso a 18px y 22px
    for big_px in (18, 22):
        dash.apply_preferences(UiPreferences(font_size=big_px))
        ms = dash.minimumSizeHint()
        assert ms.width() <= 1150, f"Ancho mínimo excedido ({ms.width()}) con {big_px}px"
        assert ms.height() <= 600, f"Alto mínimo excedido ({ms.height()}) con {big_px}px"
    dash.close()


def test_journal_widget_cognitive_tabs_and_explicit_button_feedback(tmp_path: Path) -> None:
    """Diario cognitivo: 3 pestañas ordenadas, paneles secundarios colapsables y feedback visual en cada botón."""
    from trader.adapters.storage.sqlite import SqliteStorageRepository
    from trader.adapters.ui.journal_widget import JournalWidget
    from trader.application.journal_service import JournalService
    from trader.config import UiPreferences
    from trader.config import UiPreferences

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")
    vm.watchlist_prices["BTCUSDT"] = 50_000.0
    status_msgs: list[str] = []
    vm.status_message.connect(status_msgs.append)

    with SqliteStorageRepository(tmp_path / "journal_ux.db") as repo:
        svc = JournalService(repo=repo, default_error_tags=["FOMO", "Moví el SL"])
        jw = JournalWidget(svc, vm)

        # 1) 3 sub-pestañas claras y formulario manual + capturas vacías colapsados por defecto
        assert jw._tabs.count() == 3
        assert jw._quick_trade_bar.isHidden()
        assert jw._thumbs_container.isHidden()

        # Desplegar registro manual en 1 clic
        jw._btn_toggle_quick_trade.setChecked(True)
        assert not jw._quick_trade_bar.isHidden()

        # 2) Guardar evaluación vacía avisa en ámbar en vez de no hacer nada
        jw._txt_reflection.clear()
        jw._on_save_daily_review()
        assert not jw._feedback_banner.isHidden()
        assert "Escribe una breve reflexión" in jw._feedback_banner.text()

        # 3) Escribir evaluación y guardar -> confirma en banner verde, estado, botón, barra inferior y SQLite
        jw._txt_reflection.setPlainText("Probando modo Auto en 15m con disciplina.")
        jw._on_save_daily_review()
        assert not jw._feedback_banner.isHidden()
        assert "Evaluación del día guardada" in jw._feedback_banner.text()
        assert "Guardada hoy" in jw._lbl_review_status.text()
        assert "guardada" in jw._btn_save_day.text().lower()
        assert any("Evaluación del día guardada" in m for m in status_msgs)

        # 4) Registrar operación manual y auditar -> confirma en banner y estado de auditoría
        jw._prefill_from_market()
        assert "Precios cargados" in jw._feedback_banner.text()
        jw._on_open_trade()
        assert "Operación manual registrada" in jw._feedback_banner.text()
        jw._on_save_audit()
        assert "Auditoría guardada" in jw._feedback_banner.text()
        assert "Guardada" in jw._lbl_audit_status.text()

        # 4b) Operación abierta por Auxiliar Chartista lo muestra explícitamente en lista y detalle del Diario
        svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="SOLUSDT",
            timeframe="15m",
            side=Side.BUY,
            entry_price=100.0,
            stop_loss=99.0,
            take_profit=102.0,
            origin="paper_signal",
            strategy_group_id="chartist_double_top_bottom",
        )
        jw.set_origin_filter("paper")
        assert jw._trades_list.count() == 1
        assert "Auxiliar Chartista: Doble Techo / Doble Suelo" in jw._trades_list.item(0).text()
        assert "Auxiliar Chartista: Doble Techo / Doble Suelo" in jw._lbl_audit_meta.text()

        # 5) Montado en DashboardWindow conserva minimumSizeHint <= 1150x600 a 22px
        dash = DashboardWindow(vm, ["BTCUSDT"], ["1m", "5m", "15m"], journal_widget=jw)
        dash.apply_preferences(UiPreferences(font_size=22))
        ms = dash.minimumSizeHint()
        assert ms.width() <= 1150 and ms.height() <= 600
        dash.close()


def test_mejora0b_broker_profile_settings_alerts_and_min_size() -> None:
    """Mejora 0B UI: perfiles reales de broker en SettingsWidget, alerta AUTO BROKER y minSize a 22px."""
    from trader.config import UiPreferences
    from trader.domain.events import AutoPilotSignalSkipped

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], ["1m", "5m", "15m"])
    sw = dash._settings_widget

    # Seleccionar Crypto Spot -> aplica 1x, allow_short=False, min $10, 10+2 bps
    idx_spot = sw._cmb_broker_profile.findData("crypto_spot")
    assert idx_spot >= 0
    sw._cmb_broker_profile.setCurrentIndex(idx_spot)
    p_spot = sw.current_preferences()
    assert p_spot.paper_broker_profile == "crypto_spot"
    assert p_spot.paper_max_leverage == 1.0
    assert p_spot.paper_allow_short is False
    assert p_spot.paper_min_notional_usd == 10.0
    assert p_spot.paper_fee_bps_per_side == 10.0

    # Seleccionar Crypto Futuros -> aplica 5x, allow_short=True, min $5, 5+2 bps
    idx_fut = sw._cmb_broker_profile.findData("crypto_futures")
    assert idx_fut >= 0
    sw._cmb_broker_profile.setCurrentIndex(idx_fut)
    p_fut = sw.current_preferences()
    assert p_fut.paper_max_leverage == 5.0
    assert p_fut.paper_allow_short is True
    assert p_fut.paper_min_notional_usd == 5.0
    assert p_fut.paper_fee_bps_per_side == 5.0

    # Alerta AUTO BROKER en ViewModel
    vm.on_event(
        AutoPilotSignalSkipped(
            symbol="SOLUSDT",
            timeframe="15m",
            reason="AUTO BROKER · Orden rechazada: margen insuficiente",
            category="broker",
        )
    )
    assert any("AUTO BROKER" in a.label for a in vm.alerts)

    # Invariante X11/Windows intacto a 22px
    dash.apply_preferences(UiPreferences(font_size=22))
    ms = dash.minimumSizeHint()
    assert ms.width() <= 1150 and ms.height() <= 600
    dash.close()


def test_chartist_assistant_ui_settings_alerts_and_min_size() -> None:
    """Auxiliar Chartista UI: switches en Configuración, tarjeta pensamiento izquierda, alerta y minSize a 22px."""
    from trader.config import UiPreferences
    from trader.domain.events import ChartistNotice, ChartistThoughtUpdated

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")
    dash = DashboardWindow(vm, ["BTCUSDT", "EURUSD"], ["1m", "5m", "15m"])
    sw = dash._settings_widget

    # Por defecto: enabled=True, allow_execution=True (solo patrones VALIDADO), block_counter_mtf_trending=True
    p_def = sw.current_preferences()
    assert p_def.chartist_assistant_enabled is True
    assert p_def.chartist_assistant_allow_execution is True
    assert p_def.auto_block_counter_mtf_trending is True

    sw.load_preferences(UiPreferences(chartist_assistant_enabled=False, chartist_assistant_allow_execution=True))
    p_out = sw.current_preferences()
    assert p_out.chartist_assistant_enabled is False
    assert p_out.chartist_assistant_allow_execution is True

    # Tarjeta en vivo en la barra lateral izquierda muestra qué está pensando y cuántos patrones tiene validados
    vm.on_event(
        ChartistThoughtUpdated(
            symbol="BTCUSDT",
            timeframe="15m",
            enabled=True,
            allow_execution=True,
            status_badge="PAPER",
            validated_patterns=("Doble Techo / Doble Suelo", "Bandera / Banderín"),
            thought="Doble Techo (VENTA) → Ejecutada en Paper (margen $25.00).",
            last_kind="executed",
            candles_seen=12,
        )
    )
    dash.refresh_state()
    assert dash._lbl_chartist_badge.text() == "PAPER"
    assert "2/10" in dash._lbl_chartist_validated.text()
    assert "Doble Techo" in dash._lbl_chartist_thought.text()

    vm.on_event(
        ChartistNotice(
            symbol="SOLUSDT",
            timeframe="15m",
            pattern_id="chartist_flag_pennant",
            kind="demoted",
            message="[Auxiliar Chartista] chartist_flag_pennant degradado a Modo Sombra por Drift.",
        )
    )
    assert any("[Auxiliar Chartista]" in a.label for a in vm.alerts)

    dash.apply_preferences(UiPreferences(font_size=22))
    ms = dash.minimumSizeHint()
    assert ms.width() <= 1150 and ms.height() <= 600
    dash.close()


def test_dashboard_background_mode_pauses_chart_and_intercepts_close(tmp_path: Path) -> None:
    """Modo segundo plano: intercepta cerrar (X), pausa repintados/timer y restaura al volver."""
    from trader.config import UiPreferences, load_ui_preferences, save_ui_preferences

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")
    vm.load_history("BTCUSDT", "15m", [_candle(i, 95_000.0 + i * 5.0) for i in range(40)])
    dash = DashboardWindow(
        vm,
        ["BTCUSDT"],
        ["1m", "5m", "15m"],
        preferences=UiPreferences(run_in_background_on_close=True),
    )

    bg_calls: list[bool] = []
    quit_calls: list[bool] = []
    dash.request_enter_background.connect(lambda: bg_calls.append(True))
    dash.request_quit_app.connect(lambda: quit_calls.append(True))
    dash.set_background_close_intercept(True)

    # 1) Al cerrar con (X) teniendo run_in_background_on_close=True -> intercepta y emite enter_background
    dash.close()
    assert len(bg_calls) == 1
    assert len(quit_calls) == 0

    # 2) Entrar en modo segundo plano pausa el timer y bloquea repintados costosos del gráfico
    dash.set_background_mode(True)
    assert dash.is_in_background is True
    assert not dash._clock_timer.isActive()

    # 3) Al volver de segundo plano, reanuda timer y permite repintar de inmediato
    dash.set_background_mode(False)
    assert dash.is_in_background is False
    assert dash._clock_timer.isActive()

    # 4) Persistencia de preferencia run_in_background_on_close vía config.py + SettingsWidget
    sw = dash._settings_widget
    assert sw.current_preferences().run_in_background_on_close is True
    p_off = UiPreferences(run_in_background_on_close=False)
    pref_path = tmp_path / "ui_prefs_bg.json"
    save_ui_preferences(p_off, pref_path)
    loaded = load_ui_preferences(pref_path)
    assert loaded.run_in_background_on_close is False
    sw.load_preferences(loaded)
    assert sw.current_preferences().run_in_background_on_close is False

    # 5) Salir completamente (prepare_force_quit) sí cierra y emite request_quit_app
    dash.prepare_force_quit()
    dash.close()
    assert len(quit_calls) == 1


def test_backtest_widget_run_startup_maintenance_triggers_all_three(tmp_path: Path) -> None:
    """Al abrir la app, run_startup_maintenance dispara Comparar 5 grupos + Auto-Estudio + Recalibrar."""
    from trader.adapters.ui.backtest_widget import BacktestWidget
    from trader.domain.backtest.models import BacktestConfig
    from trader.domain.engine.rules import EngineParams

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")
    bt = BacktestWidget(
        vm=vm,
        db_path=tmp_path / "bt_start.db",
        engine_params=EngineParams(),
        backtest_config=BacktestConfig(),
    )

    called: list[str] = []
    bt.run_comparison = lambda: called.append("compare")  # type: ignore[method-assign]
    bt._auto_start_self_study = lambda: called.append("study")  # type: ignore[method-assign]
    bt._auto_start_recalibration = lambda: called.append("recalibrate")  # type: ignore[method-assign]

    bt.run_startup_maintenance()
    assert "compare" in called
    # Invocar los dos callbacks diferidos para confirmar el encadenado completo
    bt._auto_start_self_study()
    bt._auto_start_recalibration()
    assert called == ["compare", "study", "recalibrate"]
    bt.close()


def test_paper_balance_no_rounding_and_journal_separates_open_pc_and_imported(tmp_path: Path) -> None:
    """Paper muestra centavos exactos ($99.14) y el Diario separa abiertas en curso, Este PC e Importadas."""
    from trader.adapters.storage.sqlite import SqliteStorageRepository
    from trader.adapters.ui.dashboard_window import DashboardWindow
    from trader.adapters.ui.journal_widget import JournalWidget
    from trader.application.journal_service import JournalService
    from trader.config import UiPreferences

    _ensure_app()
    vm = MarketViewModel("BTCUSDT", "15m")

    with SqliteStorageRepository(tmp_path / "journal_split.db") as repo:
        svc = JournalService(repo=repo)
        # 1) Trade cerrado en este PC
        t_pc = svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="XRPUSDT",
            timeframe="15m",
            side=Side.SELL,
            entry_price=0.75,
            stop_loss=0.76,
            take_profit=0.73,
            origin="paper_signal",
            strategy_group_id="impulso_rapido",
        )
        svc.close_trade(t_pc.trade_id, exit_price=0.73, risk_amount=1.5)
        # 2) Trade abierto ahora mismo en Auto (Este PC)
        svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="ADAUSDT",
            timeframe="15m",
            side=Side.SELL,
            entry_price=0.1191,
            stop_loss=0.1202,
            take_profit=0.1170,
            origin="paper_signal",
            strategy_group_id="chartist_inside_breakout",
        )
        # 3) Trade importado desde el teléfono
        t_imp = svc.open_trade(
            market=MarketType.CRYPTO,
            symbol="AVAXUSDT",
            timeframe="15m",
            side=Side.SELL,
            entry_price=5.50,
            stop_loss=5.55,
            take_profit=5.40,
            origin="paper_signal",
            notes="[Importado · móvil]",
        )
        svc.close_trade(t_imp.trade_id, exit_price=5.49, risk_amount=1.0)

        jw = JournalWidget(svc, vm)
        jw.set_origin_filter("paper")
        assert not jw._open_auto_panel.isHidden()
        assert "ADAUSDT" in jw._lbl_open_auto_body.text()
        assert jw._trades_list.count() == 2  # Solo los 2 de este PC (XRP cerrado + ADA abierto)
        assert "[PC]" in jw._trades_list.item(0).text()
        assert "● ABIERTA AHORA" in jw._trades_list.item(0).text()

        jw.set_origin_filter("imported")
        assert jw._trades_list.count() == 1
        assert "[Importado]" in jw._trades_list.item(0).text()
        assert "AVAXUSDT" in jw._trades_list.item(0).text()

        dash = DashboardWindow(vm, ["BTCUSDT"], ["15m"], journal_widget=jw)
        dash.set_paper_status(True, 99.1357)
        assert dash._btn_paper.text() == "Paper: $99.14"
        dash.apply_preferences(UiPreferences(font_size=22))
        ms = dash.minimumSizeHint()
        assert ms.width() <= 1150 and ms.height() <= 600
        dash.close()
