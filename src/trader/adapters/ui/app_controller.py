"""Controlador principal de la interfaz de escritorio (ensambla los 2 hilos)."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from trader.adapters.bus.memory import InMemoryEventBus
from trader.adapters.capture.mss_capturer import MssScreenCapturer
from trader.adapters.storage.signal_log import JsonlSignalLogger
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.adapters.ui.dashboard_window import DashboardWindow
from trader.adapters.ui.data_thread import DataWorkerThread
from trader.adapters.ui.hotkeys import GlobalHotkeys
from trader.adapters.ui.journal_widget import JournalWidget
from trader.adapters.ui.overlay_window import OverlayWindow
from trader.adapters.ui.region_selector import RegionSelectorOverlay
from trader.adapters.ui.sound import SoundPlayer
from trader.adapters.ui.view_model import MarketViewModel, QtEventBridge
from trader.application.journal_service import JournalService
from trader.config import Settings
from trader.domain.engine.rules import EngineParams
from trader.domain.events import AntiTiltAlert, LatencyUpdated, SignalConfirmed, SignalPreparing
from trader.domain.models import Candle, LatencyStatus, Side
from trader.ports.capture import CaptureRegion


class _HistoryBridge(QObject):
    history_loaded = Signal(str, str, list)

    def push(self, symbol: str, timeframe: str, candles: list[Candle]) -> None:
        self.history_loaded.emit(symbol, timeframe, candles)


def run_desktop_ui(
    settings: Settings,
    engine_params: EngineParams,
    *,
    symbol: str | None = None,
    timeframes: tuple[str, ...] | None = None,
    overlay_only: bool = False,
    enable_feed: bool = True,
    enable_hotkeys: bool = True,
    auto_close_s: float | None = None,
) -> int:
    """Arranca la app PySide6 (Hilo 1 Qt + Hilo 2 asyncio datos)."""
    app = QApplication.instance() or QApplication(sys.argv)
    active_symbol = (symbol or settings.markets.default_symbol).upper()
    active_tfs = timeframes or settings.markets.timeframes
    active_tf = active_tfs[0]

    bus = InMemoryEventBus()
    signal_logger = JsonlSignalLogger(settings.storage.signals_log_path)
    bus.subscribe(object, signal_logger)

    bridge = QtEventBridge()
    bus.subscribe(object, bridge.handle_event)

    history_bridge = _HistoryBridge()
    vm = MarketViewModel(
        symbol=active_symbol,
        timeframe=active_tf,
        ema_fast_period=engine_params.ema_fast,
        ema_slow_period=engine_params.ema_slow,
    )
    bridge.event_received.connect(vm.on_event, Qt.ConnectionType.QueuedConnection)
    history_bridge.history_loaded.connect(vm.load_history, Qt.ConnectionType.QueuedConnection)

    sound = SoundPlayer(settings.storage.data_dir / "sounds", enabled=True)
    capturer = MssScreenCapturer()

    def on_alert_sound(event: object) -> None:
        if isinstance(event, SignalConfirmed):
            sound.play("buy" if event.signal.side is Side.BUY else "sell")
        elif isinstance(event, SignalPreparing):
            sound.play("preparing")
        elif isinstance(event, AntiTiltAlert):
            sound.play("critical")
            vm.status_message.emit(f"⚠ ALERTA ANTI-TILT: {event.reason}")
        elif isinstance(event, LatencyUpdated) and event.snapshot.status is LatencyStatus.CRITICAL:
            sound.play("critical")

    bridge.event_received.connect(on_alert_sound, Qt.ConnectionType.QueuedConnection)

    repo = SqliteStorageRepository(settings.storage.db_path)
    journal_service = JournalService(
        repo=repo,
        publish=bus.publish,
        default_error_tags=settings.journal.default_error_tags,
        anti_tilt_consecutive_losses=settings.journal.anti_tilt_consecutive_losses,
    )

    overlay = OverlayWindow(vm)
    selector_holder: list[RegionSelectorOverlay] = []

    def open_region_selector() -> None:
        selector = RegionSelectorOverlay()
        selector.region_selected.connect(vm.set_capture_region)
        selector_holder.clear()
        selector_holder.append(selector)
        selector.show()

    def perform_capture(tag: str = "manual") -> Path | None:
        region = vm.capture_region
        if region is None:
            screen = QApplication.primaryScreen()
            if screen is None:
                vm.status_message.emit("Sin pantalla disponible para capturar.")
                return None
            geo = screen.geometry()
            dpr = float(screen.devicePixelRatio())
            region = CaptureRegion(
                left=int(geo.x() * dpr),
                top=int(geo.y() * dpr),
                width=max(1, int(geo.width() * dpr)),
                height=max(1, int(geo.height() * dpr)),
            )
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = settings.storage.screenshots_dir / f"{vm.active_symbol}_{vm.active_timeframe}_{tag}_{ts}.png"
        try:
            saved = capturer.capture_region(region, out_path)
            vm.record_capture(str(saved), capturer.last_capture_ms)
            return saved
        except Exception as exc:
            vm.status_message.emit(f"Error al capturar región: {exc}")
            return None

    journal_widget = JournalWidget(journal_service, vm, capture_cb=perform_capture)
    dashboard = DashboardWindow(
        vm,
        settings.markets.watchlist,
        active_tfs,
        journal_widget=journal_widget,
    )

    def toggle_overlay(visible: bool) -> None:
        overlay.setVisible(visible)

    def toggle_sound(enabled: bool) -> None:
        sound.enabled = enabled

    def handle_hotkey_action(action: str) -> None:
        if action == "capture":
            perform_capture("hotkey")
        elif action == "ghost":
            vm.set_ghost_mode(not vm.ghost_mode)
        elif action in ("buy", "sell"):
            shot = perform_capture(f"{action}_antes")
            side = Side.BUY if action == "buy" else Side.SELL
            trade = journal_widget.quick_register_from_hotkey(side, shot)
            vm.status_message.emit(
                f"Operación {action.upper()} registrada ({trade.trade_id}) con captura Antes."
            )

    bridge.hotkey_triggered.connect(handle_hotkey_action, Qt.ConnectionType.QueuedConnection)

    overlay.request_select_region.connect(open_region_selector)
    overlay.request_capture.connect(lambda: perform_capture("overlay"))
    overlay.request_toggle_ghost.connect(vm.set_ghost_mode)

    dashboard.request_toggle_overlay.connect(toggle_overlay)
    dashboard.request_toggle_ghost.connect(vm.set_ghost_mode)
    dashboard.request_select_region.connect(open_region_selector)
    dashboard.request_capture.connect(lambda: perform_capture("dashboard"))
    dashboard.request_toggle_sound.connect(toggle_sound)

    hotkeys: GlobalHotkeys | None = None
    if enable_hotkeys:
        hotkeys = GlobalHotkeys(
            {
                "buy": lambda: bridge.handle_hotkey("buy"),
                "sell": lambda: bridge.handle_hotkey("sell"),
                "capture": lambda: bridge.handle_hotkey("capture"),
                "ghost": lambda: bridge.handle_hotkey("ghost"),
            }
        )
        hotkeys.start()

    worker: DataWorkerThread | None = None
    if enable_feed:
        worker = DataWorkerThread(
            settings=settings,
            engine_params=engine_params,
            bus=bus,
            symbol=active_symbol,
            timeframes=active_tfs,
            on_history=history_bridge.push,
        )
        worker.start()

    # Posicionar overlay en esquina superior derecha
    screen = QApplication.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        overlay.move(avail.right() - overlay.width() - 20, avail.top() + 20)

    if not overlay_only:
        dashboard.show()
    overlay.show()

    if auto_close_s is not None and auto_close_s > 0:
        QTimer.singleShot(int(auto_close_s * 1000), app.quit)

    try:
        return int(app.exec())
    finally:
        if hotkeys is not None:
            hotkeys.stop()
        if worker is not None:
            worker.stop()
        repo.close()
