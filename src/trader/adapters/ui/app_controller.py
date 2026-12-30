"""Controlador principal de la interfaz de escritorio (ensambla los 2 hilos)."""

from __future__ import annotations

import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from trader.adapters.bus.memory import InMemoryEventBus
from trader.adapters.capture.mss_capturer import MssScreenCapturer
from trader.adapters.feeds.catalog import fetch_full_catalog_sync
from trader.adapters.feeds.factory import create_market_feed
from trader.runtime import run_async
from trader.adapters.storage.signal_log import JsonlSignalLogger
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.adapters.study.worker import SpawnStudyRunner
from trader.adapters.ui.backtest_widget import BacktestWidget
from trader.adapters.ui.dashboard_window import DashboardWindow
from trader.adapters.ui.data_thread import DataWorkerThread, _groups_metadata_from
from trader.adapters.ui.gym_widget import GymWidget
from trader.adapters.ui.hotkeys import GlobalHotkeys
from trader.adapters.ui.journal_widget import JournalWidget
from trader.adapters.ui.overlay_window import OverlayWindow
from trader.adapters.ui.position_monitor_window import PositionMonitorWindow
from trader.adapters.ui.region_selector import RegionSelectorOverlay
from trader.adapters.ui.sound import SoundPlayer
from trader.adapters.ui.trade_levels_dialog import TradeLevelsDialog
from trader.adapters.ui.view_model import MarketViewModel, QtEventBridge
from trader.application.gym_service import GymService
from trader.application.journal_service import JournalService
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.application.position_watcher import ManualPositionWatcher
from trader.application.self_study_service import SelfStudyService
from trader.config import Settings, UiPreferences, load_ui_preferences, save_ui_preferences
from trader.domain.backtest.models import BacktestConfig
from trader.domain.engine.rules import EngineParams
from trader.domain.journal.levels import compute_sl_from_atr, compute_tp_from_rr
from trader.domain.journal.risk_advisor import RiskContext
from trader.domain.regime.classifier import MarketRegime
from trader.domain.strategies.recommender import StrategyRecommender
from trader.domain.events import (
    AntiTiltAlert,
    LatencyUpdated,
    PaperPositionUpdated,
    PaperTradeClosed,
    SignalConfirmed,
    SignalPreparing,
    TradeClosed,
    TradeLevelsUpdated,
    TradeRecorded,
    TradeSlTpHit,
)
from trader.domain.models import Candle, LatencyStatus, MarketType, Side
from trader.ports.capture import CaptureRegion


class _HistoryBridge(QObject):
    history_loaded = Signal(str, str, list)
    catalog_loaded = Signal(list)

    def push(self, symbol: str, timeframe: str, candles: list[Candle]) -> None:
        self.history_loaded.emit(symbol, timeframe, candles)

    def push_catalog(self, assets: list[object]) -> None:
        self.catalog_loaded.emit(assets)


def run_desktop_ui(
    settings: Settings,
    engine_params: EngineParams,
    *,
    market: MarketType = MarketType.CRYPTO,
    symbol: str | None = None,
    timeframes: tuple[str, ...] | None = None,
    overlay_only: bool = False,
    enable_feed: bool = True,
    enable_hotkeys: bool = True,
    enable_paper: bool = False,
    auto_close_s: float | None = None,
) -> int:
    """Arranca la app PySide6 (Hilo 1 Qt + Hilo 2 asyncio datos)."""
    app = QApplication.instance() or QApplication(sys.argv)
    default_sym = (
        settings.markets.default_symbol
        if market is MarketType.CRYPTO
        else settings.feeds.forex.default_symbol
    )
    ui_prefs = load_ui_preferences(settings.storage.ui_preferences_path)
    active_symbol = (symbol or default_sym).upper()
    active_tfs = timeframes or settings.markets.timeframes
    active_tf = (
        active_tfs[0]
        if timeframes is not None
        else (ui_prefs.default_timeframe if ui_prefs.default_timeframe in active_tfs else active_tfs[0])
    )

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

    sound = SoundPlayer(settings.storage.data_dir / "sounds", enabled=ui_prefs.sound_enabled)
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

    def _on_live_history_loaded(sym: str, tf: str, candles: list[Candle]) -> None:
        vm.load_history(sym, tf, candles)
        closed = [c for c in candles if c.is_closed]
        if closed:
            repo.save_candles(closed)

    history_bridge.history_loaded.connect(_on_live_history_loaded, Qt.ConnectionType.QueuedConnection)
    journal_service = JournalService(
        repo=repo,
        publish=bus.publish,
        default_error_tags=settings.journal.default_error_tags,
        anti_tilt_consecutive_losses=settings.journal.anti_tilt_consecutive_losses,
    )
    paper_trader = PaperTrader(
        journal=journal_service,
        config=PaperAccountConfig(
            initial_balance=settings.paper_trading.initial_balance,
            risk_per_trade_pct=settings.paper_trading.risk_per_trade_pct,
            auto_execute_signals=settings.paper_trading.auto_execute_signals,
        ),
        market=market,
        publish=bus.publish,
    )
    paper_trader.enabled = enable_paper
    # PaperTrader y ManualPositionWatcher corren en el hilo de datos (bus) sin bloquear Qt
    bus.subscribe(object, paper_trader.handle)

    position_watcher = ManualPositionWatcher(
        journal=journal_service,
        publish=bus.publish,
        auto_close_enabled=ui_prefs.auto_close_manual_sl_tp,
    )
    today_open_trades = [
        t
        for t in journal_service.list_day_trades(datetime.now(tz=UTC).date())
        if t.closed_at is None
    ]
    position_watcher.track_existing(today_open_trades)
    for open_t in today_open_trades:
        vm.on_event(TradeRecorded(trade=open_t))
    bus.subscribe(object, position_watcher.handle)

    overlay = OverlayWindow(vm)
    overlay.apply_preferences(ui_prefs)
    position_monitor = PositionMonitorWindow(vm, font_size=ui_prefs.font_size)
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

    prefs_holder: list[UiPreferences] = [ui_prefs]
    recommender = StrategyRecommender(_groups_metadata_from(settings))

    def resolve_valid_group(target_market: MarketType, desired_gid: str, tf: str) -> tuple[str, str]:
        cfg = settings.strategies.get(desired_gid)
        has_real_vol = target_market is MarketType.CRYPTO
        if cfg is not None and cfg.requires_real_volume and not has_real_vol:
            best = recommender.best_group_id(
                market=target_market,
                has_real_volume=False,
                timeframe=tf,
                regime=MarketRegime.TRENDING,
            )
            best_cfg = settings.strategies.get(best)
            best_name = best_cfg.name if best_cfg is not None else best
            return (
                best,
                f"'{cfg.name}' requiere volumen real (solo Cripto). Cambiado automáticamente a '{best_name}' para Forex.",
            )
        return (desired_gid if cfg is not None else settings.strategies.default_group), ""

    initial_gid, _ = resolve_valid_group(
        market, ui_prefs.active_group_for(market.value), active_tf
    )
    vm.active_group_id = initial_gid

    journal_widget = JournalWidget(journal_service, vm, capture_cb=perform_capture)
    study_service = SelfStudyService(
        repo=repo,
        runner=SpawnStudyRunner(),
        db_path=settings.storage.db_path,
    )
    gym_service = GymService(
        repo=repo,
        journal=journal_service,
        engine_params=engine_params,
    )
    worker_holder: list[DataWorkerThread | None] = [None]
    current_market_holder: list[MarketType] = [market]

    def _fetch_gym_candles(sym: str, tf: str) -> list[Candle]:
        feed = create_market_feed(market=current_market_holder[0], settings=settings)

        async def _run() -> list[Candle]:
            try:
                return await feed.fetch_historical(sym, tf, max(300, settings.markets.history_candles))
            finally:
                await feed.close()

        return run_async(_run())

    gym_widget = GymWidget(
        gym_service=gym_service,
        vm=vm,
        catalog=settings.strategies,
        prefs=ui_prefs,
        fetch_candles_cb=_fetch_gym_candles if enable_feed else None,
        cache_candles_cb=repo.save_candles,
    )
    backtest_widget = BacktestWidget(
        vm=vm,
        db_path=settings.storage.db_path,
        engine_params=engine_params,
        backtest_config=BacktestConfig(
            initial_capital=settings.backtest.initial_capital,
            risk_per_trade_pct=settings.backtest.risk_per_trade_pct,
            commission_bps=settings.backtest.commission_bps,
            spread_bps=settings.backtest.spread_bps,
            max_hold_candles=settings.backtest.max_hold_candles,
            close_on_opposite_signal=settings.backtest.close_on_opposite_signal,
            warmup_candles=settings.backtest.warmup_candles,
        ),
        group_names={g.id: g.name for g in settings.strategies.groups},
        study_service=study_service,
    )
    watchlist = tuple(dict.fromkeys((*settings.markets.watchlist, *settings.feeds.forex.watchlist)))
    saved_favs = repo.load_favorites()
    if not saved_favs:
        saved_favs = [
            *((s.upper(), "crypto") for s in settings.markets.watchlist),
            *((s.upper(), "forex") for s in settings.feeds.forex.watchlist),
        ]
    dashboard = DashboardWindow(
        vm,
        watchlist,
        active_tfs,
        journal_widget=journal_widget,
        backtest_widget=backtest_widget,
        gym_widget=gym_widget,
        favorites=saved_favs,
        engine_params=engine_params,
        preferences=ui_prefs,
        settings=settings,
        study_badge_provider=study_service.validated_badge_for,
    )
    backtest_widget.study_completed.connect(dashboard._strategy_widget.refresh_live)
    dashboard.set_bias_notice(journal_widget.latest_bias_notice())
    dashboard.set_active_market_context(market)
    dashboard.set_active_group(initial_gid)
    dashboard.toggle_sidebar(ui_prefs.sidebar_visible)
    dashboard.set_paper_status(paper_trader.enabled, paper_trader.balance)
    history_bridge.catalog_loaded.connect(dashboard.set_catalog, Qt.ConnectionType.QueuedConnection)

    def toggle_favorite(market_str: str, sym: str) -> None:
        current = repo.load_favorites() or list(saved_favs)
        sym_u = sym.upper()
        if any(s == sym_u for s, _ in current):
            updated = [(s, m) for s, m in current if s != sym_u]
            vm.status_message.emit(f"{sym_u} quitado de favoritos.")
        else:
            updated = [(sym_u, market_str.lower()), *current]
            vm.status_message.emit(f"★ {sym_u} guardado en favoritos.")
        repo.save_favorites(updated)
        dashboard.set_favorites(updated)

    dashboard.request_toggle_favorite.connect(toggle_favorite)

    if enable_feed:
        def _load_catalog_bg() -> None:
            assets = fetch_full_catalog_sync(settings.feeds.binance.rest_base_url)
            history_bridge.push_catalog(assets)

        threading.Thread(target=_load_catalog_bg, name="trader-catalog", daemon=True).start()

    def refresh_paper_ui(event: object) -> None:
        if isinstance(event, (PaperPositionUpdated, PaperTradeClosed)):
            dashboard.set_paper_status(paper_trader.enabled, event.balance)
            journal_widget.refresh()
            dashboard.set_bias_notice(journal_widget.latest_bias_notice())
        elif isinstance(event, (TradeRecorded, TradeClosed, TradeLevelsUpdated)):
            dashboard.set_paper_status(paper_trader.enabled, paper_trader.balance)
            journal_widget.refresh()
            dashboard.set_bias_notice(journal_widget.latest_bias_notice())

    bridge.event_received.connect(refresh_paper_ui, Qt.ConnectionType.QueuedConnection)

    def on_sl_tp_hit(event: object) -> None:
        if not isinstance(event, TradeSlTpHit):
            return
        sound.play("buy" if event.hit_level.upper() == "TP" else "critical")
        if event.auto_closed:
            after_shot = perform_capture(f"despues_{event.hit_level.lower()}")
            if after_shot is not None:
                journal_service.attach_after_screenshot(event.trade.trade_id, after_shot)
            journal_widget.refresh()
        dashboard.show_sl_tp_hit_notice(event)

    bridge.event_received.connect(on_sl_tp_hit, Qt.ConnectionType.QueuedConnection)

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
            p_cur = prefs_holder[0]
            trade = journal_widget.quick_register_from_hotkey(
                side,
                shot,
                market=current_market_holder[0],
                rr_risk=p_cur.default_rr_risk,
                rr_reward=p_cur.default_rr_reward,
                sl_atr_mult=p_cur.default_sl_atr_mult,
            )
            vm.status_message.emit(
                f"Operación {action.upper()} registrada ({trade.trade_id}) con captura Antes."
            )

    bridge.hotkey_triggered.connect(handle_hotkey_action, Qt.ConnectionType.QueuedConnection)

    overlay.request_select_region.connect(open_region_selector)
    overlay.request_capture.connect(lambda: perform_capture("overlay"))
    overlay.request_toggle_ghost.connect(vm.set_ghost_mode)

    def start_worker(
        target_market: MarketType,
        target_symbol: str,
        target_tf: str | None = None,
    ) -> None:
        if worker_holder[0] is not None:
            worker_holder[0].stop()
            worker_holder[0] = None
        if not enable_feed:
            return
        tf_to_run = target_tf or vm.active_timeframe
        w = DataWorkerThread(
            settings=settings,
            engine_params=engine_params,
            bus=bus,
            symbol=target_symbol,
            timeframes=(tf_to_run,),
            market=target_market,
            on_history=history_bridge.push,
            active_group_id=vm.active_group_id,
        )
        w.start()
        worker_holder[0] = w

    def switch_market(market_str: str, new_symbol: str) -> None:
        new_market = MarketType(market_str)
        current_market_holder[0] = new_market
        paper_trader.market = new_market
        dashboard.set_active_market_context(new_market)

        # Cambio automático al último grupo válido del mercado (protegiendo VWAP en Forex)
        desired_gid = prefs_holder[0].active_group_for(new_market.value)
        valid_gid, reason_msg = resolve_valid_group(new_market, desired_gid, vm.active_timeframe)
        dashboard.set_active_group(valid_gid)
        vm.set_active(new_symbol, vm.active_timeframe)
        if reason_msg:
            vm.status_message.emit(reason_msg)
        else:
            vm.status_message.emit(
                f"Cambiando mercado a {new_market.value.upper()} ({new_symbol}) · grupo {valid_gid}..."
            )
        start_worker(new_market, new_symbol, vm.active_timeframe)

    def switch_group(group_id: str) -> None:
        cur_mkt = current_market_holder[0]
        valid_gid, reason_msg = resolve_valid_group(cur_mkt, group_id, vm.active_timeframe)
        prefs_holder[0] = prefs_holder[0].with_group_for(cur_mkt.value, valid_gid)
        save_ui_preferences(prefs_holder[0], settings.storage.ui_preferences_path)
        dashboard.set_active_group(valid_gid)
        if worker_holder[0] is not None:
            worker_holder[0].set_active_group(valid_gid)
        if reason_msg:
            vm.status_message.emit(reason_msg)
        else:
            cfg = settings.strategies.get(valid_gid)
            g_name = cfg.name if cfg is not None else valid_gid
            vm.status_message.emit(f"Grupo activo: {g_name} ({cur_mkt.value.upper()}).")

    def switch_timeframe(new_tf: str) -> None:
        vm.status_message.emit(f"Cargando velas de {new_tf} para {vm.active_symbol}...")
        start_worker(current_market_holder[0], vm.active_symbol, new_tf)

    def toggle_paper(enabled: bool) -> None:
        paper_trader.enabled = enabled
        dashboard.set_paper_status(enabled, paper_trader.balance)
        vm.status_message.emit(
            f"Paper Trading {'ACTIVADO' if enabled else 'DESACTIVADO'} (Balance: ${paper_trader.balance:,.2f})"
        )

    def apply_live_preferences(new_prefs: UiPreferences) -> None:
        overlay.apply_preferences(new_prefs)
        position_monitor.apply_font_size(new_prefs.font_size)
        sound.enabled = new_prefs.sound_enabled
        position_watcher.auto_close_enabled = new_prefs.auto_close_manual_sl_tp

    def persist_preferences(new_prefs: UiPreferences) -> None:
        prefs_holder[0] = new_prefs
        apply_live_preferences(new_prefs)
        saved_path = save_ui_preferences(new_prefs, settings.storage.ui_preferences_path)
        vm.status_message.emit(f"Preferencias guardadas en {saved_path.name}.")

    def _sync_sl_tp_prefs(
        rr_risk: float,
        rr_reward: float,
        sl_atr_mult: float,
        auto_close: bool,
        lock_sl_widening: bool | None = None,
    ) -> None:
        updated_prefs = prefs_holder[0].with_sl_tp_prefs(
            rr_risk=rr_risk,
            rr_reward=rr_reward,
            sl_atr_mult=sl_atr_mult,
            auto_close_manual_sl_tp=auto_close,
            lock_sl_widening=lock_sl_widening,
        )
        prefs_holder[0] = updated_prefs
        position_watcher.auto_close_enabled = updated_prefs.auto_close_manual_sl_tp
        dashboard._settings_widget.load_preferences(updated_prefs)
        save_ui_preferences(updated_prefs, settings.storage.ui_preferences_path)

    def open_levels_dialog(edit_open: bool, trade_id: str | None = None) -> None:
        target_trade = None
        if trade_id is not None:
            target_trade = next(
                (t for t in vm.open_positions() if t.trade_id == trade_id),
                None,
            )
        elif edit_open:
            target_trade = vm.active_position

        sig = vm.signal
        ctx = vm.strategy_context
        atr = float(sig.indicators.get("atr", 0.0)) if sig is not None else 0.0
        rel_vol = float(sig.indicators.get("volume_ratio", 1.0)) if sig is not None else 1.0
        cur_prefs = prefs_holder[0]

        def _build_risk_context(ref_entry: float, target_market: MarketType, tf_str: str) -> RiskContext:
            atr_pct = (atr / ref_entry) * 100.0 if (ref_entry > 0.0 and atr > 0.0) else 0.0
            hist_hint = journal_service.historical_risk_hint_for(
                symbol=vm.active_symbol,
                timeframe=tf_str,
                strategy_group_id=vm.active_group_id,
            )
            return RiskContext(
                regime=ctx.regime if ctx is not None else "unknown",
                mtf_trend=ctx.mtf_direction if ctx is not None else "neutral",
                relative_volume=rel_vol,
                has_real_volume=(target_market is MarketType.CRYPTO),
                strategy_group_id=vm.active_group_id,
                timeframe=tf_str,
                atr_pct=atr_pct,
                historical_hint=hist_hint,
            )

        if target_trade is not None:
            live_p = vm.watchlist_prices.get(target_trade.symbol.upper(), target_trade.entry_price)
            orig_sl = float(
                target_trade.indicators_snapshot.get("original_sl", target_trade.stop_loss)
            )
            dlg = TradeLevelsDialog(
                symbol=target_trade.symbol,
                side=target_trade.side,
                entry_price=target_trade.entry_price,
                stop_loss=target_trade.stop_loss,
                take_profit=target_trade.take_profit,
                atr=atr,
                is_open_trade=True,
                current_price=live_p,
                prefs=cur_prefs,
                original_sl=orig_sl,
                risk_context=_build_risk_context(
                    target_trade.entry_price,
                    target_trade.market,
                    target_trade.timeframe,
                ),
                parent=dashboard,
            )
            try:
                if dlg.exec():
                    new_sl, new_tp, r_in, r_out, atr_m, auto_c = dlg.result_levels()
                    lock_val = dlg.lock_sl_widening_checked()
                    _sync_sl_tp_prefs(r_in, r_out, atr_m, auto_c, lock_val)
                    try:
                        updated, audit_note = journal_service.update_trade_levels(
                            target_trade.trade_id,
                            stop_loss=new_sl,
                            take_profit=new_tp,
                            lock_sl_widening=lock_val,
                        )
                        extra = f" · {audit_note}" if audit_note else ""
                        vm.status_message.emit(
                            f"SL/TP actualizados para {updated.symbol}{extra}"
                        )
                    except ValueError as exc:
                        vm.status_message.emit(f"No se pudieron guardar los niveles: {exc}")
            finally:
                dlg.deleteLater()
            return

        # Pre-operación: configurar SL/TP y R:R antes de registrar Compra/Venta
        live_p = vm.watchlist_prices.get(vm.active_symbol, sig.price if sig is not None else 0.0)
        if live_p <= 0.0:
            vm.status_message.emit("Espera a que cargue el precio actual para ajustar SL/TP.")
            return
        side = sig.side if (sig is not None and sig.side is not None) else Side.BUY
        planned = vm.planned_levels_for(vm.active_symbol, side)
        sug_sl = (
            float(sig.indicators["stop_suggest"])
            if (sig is not None and sig.side is side and "stop_suggest" in sig.indicators)
            else compute_sl_from_atr(side, live_p, atr, cur_prefs.default_sl_atr_mult)
        )
        sug_tp = compute_tp_from_rr(
            side, live_p, sug_sl, cur_prefs.default_rr_risk, cur_prefs.default_rr_reward
        )
        init_sl = planned[0] if planned is not None else sug_sl
        init_tp = planned[1] if planned is not None else sug_tp

        dlg = TradeLevelsDialog(
            symbol=vm.active_symbol,
            side=side,
            entry_price=live_p,
            stop_loss=init_sl,
            take_profit=init_tp,
            atr=atr,
            is_open_trade=False,
            current_price=live_p,
            prefs=cur_prefs,
            suggested_sl=sug_sl,
            suggested_tp=sug_tp,
            risk_context=_build_risk_context(
                live_p,
                current_market_holder[0],
                vm.active_timeframe,
            ),
            parent=dashboard,
        )
        try:
            if dlg.exec():
                new_sl, new_tp, r_in, r_out, atr_m, auto_c = dlg.result_levels()
                _sync_sl_tp_prefs(r_in, r_out, atr_m, auto_c, dlg.lock_sl_widening_checked())
                vm.set_planned_levels(vm.active_symbol, side, new_sl, new_tp)
                vm.status_message.emit(
                    f"Niveles pre-operación listos para {vm.active_symbol} ({r_in:g}:{r_out:g})."
                )
        finally:
            dlg.deleteLater()

    def test_sound() -> None:
        prev = sound.enabled
        sound.enabled = True
        sound.play("buy")
        sound.enabled = prev
        vm.status_message.emit("Sonido de prueba reproducido.")

    def reset_gym() -> None:
        deleted = journal_service.reset_gym_history()
        gym_widget.reset_view()
        journal_widget.refresh()
        dashboard._settings_widget.notify_gym_reset(deleted)
        vm.status_message.emit(
            f"Modo Gimnasio reiniciado ({deleted} práctica(s) borradas; Diario Manual intacto)."
        )

    def close_active_trade(trade_id: str) -> None:
        exc = position_watcher.excursions_for(trade_id)
        closed = journal_widget.close_trade_with_confirmation(
            trade_id,
            confirm=True,
            worst_price=exc[0] if exc is not None else None,
            best_price=exc[1] if exc is not None else None,
        )
        if closed is not None:
            vm.status_message.emit(
                f"Operación {closed.symbol} cerrada ({closed.r_multiple or 0.0:+.2f}R)."
            )

    def open_position_monitor() -> None:
        position_monitor.refresh()
        position_monitor.show()
        position_monitor.raise_()
        position_monitor.activateWindow()

    position_monitor.request_close_trade.connect(close_active_trade)
    position_monitor.request_edit_trade_levels.connect(
        lambda tid: open_levels_dialog(True, tid)
    )

    dashboard.request_toggle_overlay.connect(toggle_overlay)
    dashboard.request_toggle_ghost.connect(vm.set_ghost_mode)
    dashboard.request_select_region.connect(open_region_selector)
    dashboard.request_capture.connect(lambda: perform_capture("dashboard"))
    dashboard.request_toggle_sound.connect(toggle_sound)
    dashboard.request_change_timeframe.connect(switch_timeframe)
    dashboard.request_switch_market.connect(switch_market)
    dashboard.request_change_group.connect(switch_group)
    dashboard.request_toggle_paper.connect(toggle_paper)
    dashboard.request_quick_trade.connect(handle_hotkey_action)
    dashboard.request_close_active_trade.connect(close_active_trade)
    dashboard.request_open_position_monitor.connect(open_position_monitor)
    dashboard.request_open_levels_dialog.connect(lambda edit_open: open_levels_dialog(edit_open))
    dashboard.request_preferences_changed.connect(apply_live_preferences)
    dashboard.request_save_preferences.connect(persist_preferences)
    dashboard.request_test_sound.connect(test_sound)
    dashboard.request_reset_gym.connect(reset_gym)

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

    start_worker(market, active_symbol)

    # Posicionar overlay en esquina superior derecha
    screen = QApplication.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        overlay.move(avail.right() - overlay.width() - 20, avail.top() + 20)

    if not overlay_only:
        dashboard.show()
    if overlay_only or ui_prefs.show_overlay_on_start:
        overlay.show()
    else:
        dashboard._btn_overlay.blockSignals(True)
        dashboard._btn_overlay.setChecked(False)
        dashboard._btn_overlay.blockSignals(False)

    if auto_close_s is not None and auto_close_s > 0:
        QTimer.singleShot(int(auto_close_s * 1000), app.quit)

    try:
        return int(app.exec())
    finally:
        if hotkeys is not None:
            hotkeys.stop()
        if worker_holder[0] is not None:
            worker_holder[0].stop()
        repo.close()
