"""Ventana principal Dashboard En Vivo — diseño cognitivo, iconos vectoriales y velas 1m–1h."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.feeds.catalog import AssetInfo, default_catalog
from trader.adapters.feeds.resampling import (
    INTRADAY_TIMEFRAMES,
    QUICK_TIMEFRAMES,
    timeframe_display_label,
)
from trader.adapters.ui.chart_widget import LiveChartWidget, format_price_label
from trader.adapters.ui.icons import app_icon, app_pixmap
from trader.adapters.ui.settings_widget import SettingsWidget
from trader.adapters.ui.strategy_widget import StrategyOverviewWidget
from trader.adapters.ui.symbol_search_dialog import SymbolSearchDialog
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BG_DARK,
    BORDER_SUBTLE,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    build_app_qss,
    latency_color,
    signal_colors,
)
from trader.adapters.ui.view_model import AlertEntry, MarketViewModel
from trader.config import Settings, StrategiesCatalog, UiPreferences, load_strategies_catalog
from trader.domain.engine.rules import EngineParams
from trader.domain.events import TradeSlTpHit
from trader.domain.models import LatencyStatus, MarketType, Side, SignalStage
from trader.domain.regime.classifier import MarketRegime
from trader.domain.strategies.playbooks import PLAYBOOK_DEFAULT_CONDITIONS, playbook_style_tag
from trader.domain.strategies.protocol import ChartOverlay, OverlayKind
from trader.domain.strategies.recommender import (
    GroupMetadata,
    RecommendationStatus,
    StrategyRecommender,
)


def build_guidance_phrase(
    *,
    trend_ok: bool,
    rsi_ok: bool,
    price_ok: bool,
    vol_ok: bool,
    stage: SignalStage,
    side: Side | None,
) -> str:
    """Genera una frase simple en español sin siglas explicando qué falta o qué hacer."""
    side_txt = "compra" if side is Side.BUY else ("venta" if side is Side.SELL else "señal")
    if stage is SignalStage.CONFIRMED:
        return f"Señal de {side_txt} confirmada al cierre. Respeta tu Stop Loss."
    missing: list[str] = []
    if not trend_ok:
        missing.append("tendencia clara")
    if not rsi_ok:
        missing.append("fuerza")
    if not price_ok:
        missing.append("ubicación del precio")
    if not vol_ok:
        missing.append("volumen alto")
    if not missing:
        return f"Todo alineado para {side_txt}. Espera el cierre de la vela."
    if len(missing) == 1:
        return f"Falta solo: {missing[0]} para confirmar {side_txt}."
    return "Espera. Faltan: " + ", ".join(missing) + "."


class _RuleBadge(QFrame):
    """Píldora cognitiva con icono vectorial (✓ verde / ○ neutro) y etiqueta clara."""

    def __init__(self, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._name = name
        self._passed = False
        self._tooltip = "Esperando velas..."
        self._font_size = 13
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 7, 8, 7)
        lay.setSpacing(6)
        self._icon_lbl = QLabel()
        self._icon_lbl.setStyleSheet("background: transparent;")
        self._text_lbl = QLabel(name)
        self._text_lbl.setStyleSheet("background: transparent;")
        lay.addWidget(self._icon_lbl)
        lay.addWidget(self._text_lbl, 1)
        self.set_state(False, "Esperando velas...")

    def set_font_size(self, font_size: int) -> None:
        self._font_size = max(11, font_size - 1)
        self.set_state(self._passed, self._tooltip)

    def set_label(self, name: str) -> None:
        if name and name != self._name:
            self._name = name
            self._text_lbl.setText(name)

    def set_state(self, passed: bool, tooltip: str) -> None:
        self._passed = passed
        self._tooltip = tooltip
        self.setToolTip(tooltip)
        ico_px = max(14, self._font_size + 2)
        if passed:
            self._icon_lbl.setPixmap(app_pixmap("check", COLOR_GREEN, ico_px))
            self._text_lbl.setStyleSheet(
                f"color: {COLOR_GREEN}; font-size: {self._font_size}px; font-weight: 800; background: transparent;"
            )
            self.setStyleSheet(
                f"background-color: rgba(16, 185, 129, 0.16); border: 1px solid {COLOR_GREEN}; border-radius: 8px;"
            )
        else:
            self._icon_lbl.setPixmap(app_pixmap("pending", TEXT_MUTED, ico_px))
            self._text_lbl.setStyleSheet(
                f"color: {TEXT_MUTED}; font-size: {self._font_size}px; font-weight: 600; background: transparent;"
            )
            self.setStyleSheet(
                f"background-color: #192231; border: 1px solid {BORDER_SUBTLE}; border-radius: 8px;"
            )

    def text(self) -> str:
        return self._text_lbl.text()


class DashboardWindow(QMainWindow):
    """Panel principal cognitivo: búsqueda emergente, menú ocultable, iconos, velas 1m–1h y ajustes."""

    request_toggle_overlay = Signal(bool)
    request_toggle_ghost = Signal(bool)
    request_select_region = Signal()
    request_capture = Signal()
    request_toggle_sound = Signal(bool)
    request_change_timeframe = Signal(str)
    request_switch_market = Signal(str, str)
    request_toggle_paper = Signal(bool)
    request_toggle_favorite = Signal(str, str)
    request_quick_trade = Signal(str)
    request_close_active_trade = Signal(str)
    request_open_position_monitor = Signal()
    request_open_levels_dialog = Signal(bool)
    request_change_group = Signal(str)
    request_preferences_changed = Signal(object)
    request_save_preferences = Signal(object)
    request_test_sound = Signal()
    request_reset_gym = Signal()
    request_toggle_autopilot = Signal(bool)
    request_reset_learning = Signal()
    request_apply_paper_balance = Signal(float, float)
    request_enter_background = Signal()
    request_quit_app = Signal()
    restored_from_background = Signal()
    request_export_brain = Signal()
    request_import_brain = Signal()
    request_refresh_asset_pools = Signal()

    def __init__(
        self,
        vm: MarketViewModel,
        watchlist: Sequence[str],
        timeframes: Sequence[str],
        journal_widget: QWidget | None = None,
        backtest_widget: QWidget | None = None,
        gym_widget: QWidget | None = None,
        favorites: Sequence[tuple[str, str]] | None = None,
        engine_params: EngineParams | None = None,
        preferences: UiPreferences | None = None,
        settings: Settings | None = None,
        study_badge_provider: Callable[[str, str, str], str | None] | None = None,
    ) -> None:
        super().__init__()
        self._vm = vm
        merged_tfs: list[str] = list(timeframes) if timeframes else list(INTRADAY_TIMEFRAMES)
        if vm.active_timeframe not in merged_tfs:
            merged_tfs.insert(0, vm.active_timeframe)
        self._timeframes = merged_tfs
        self._engine_params = engine_params or EngineParams()
        self._prefs: UiPreferences = (preferences or UiPreferences()).normalized()
        self._settings = settings
        self._strategies_catalog: StrategiesCatalog = (
            settings.strategies
            if (settings is not None and settings.strategies.groups)
            else load_strategies_catalog()
        )
        self._group_recommender = StrategyRecommender(
            tuple(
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
                for g in self._strategies_catalog.groups
            )
        )
        self._last_combo_rec_key: tuple[str, str, str] | None = None
        self._dismissed_suggestion_key: tuple[str, str] | None = None
        self._suggested_group_id: str = ""
        self._position_banner_hidden: bool = False
        self._last_position_trade_id: str | None = None
        self._catalog: list[AssetInfo] = default_catalog()
        self._favorites: list[tuple[str, str]] = (
            [(s.upper(), m.lower()) for s, m in favorites]
            if favorites
            else [(s.upper(), "forex" if len(s) == 6 and not s.endswith("USDT") else "crypto") for s in watchlist]
        )
        self._active_market: MarketType = (
            MarketType.FOREX
            if any(s == vm.active_symbol and m == "forex" for s, m in self._favorites)
            else MarketType.CRYPTO
        )
        self._loading_symbol: str | None = None
        self._tf_buttons: dict[str, QPushButton] = {}
        self._live_chart_paused: bool = False
        self._window_in_background: bool = False
        self._background_close_intercept: bool = False
        self._force_quit: bool = False
        self._gym_widget = gym_widget
        self._journal_widget = journal_widget
        if self._gym_widget is not None and hasattr(self._gym_widget, "request_open_gym_journal"):
            self._gym_widget.request_open_gym_journal.connect(self._open_gym_in_journal)
        self._gym_page_idx: int = 4
        self._journal_page_idx: int = 5

        self.setWindowTitle("Trader — Copiloto de Estudio (Cripto & Forex)")
        self.setWindowIcon(app_icon("live", ACCENT_CYAN))
        self.setMinimumSize(860, 540)
        self.resize(1280, 740)
        self.setStyleSheet(build_app_qss(self._prefs.font_size))

        self._search_dialog = SymbolSearchDialog(
            catalog=self._catalog,
            favorites=self._favorites,
            prices=self._vm.watchlist_prices,
            parent=self,
        )
        self._search_dialog.asset_selected.connect(self._activate_asset)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(10)

        outer.addWidget(self._build_top_bar())

        body = QHBoxLayout()
        body.setSpacing(10)
        self._sidebar = self._build_sidebar()
        body.addWidget(self._sidebar, 0)

        self._strategy_widget = StrategyOverviewWidget(
            self._engine_params,
            self._vm,
            catalog=self._strategies_catalog,
            suggest_regime_switch=self._prefs.suggest_regime_switch,
            show_experimental=self._prefs.show_experimental_groups,
            study_badge_provider=study_badge_provider,
        )
        self._strategy_widget.request_activate_group.connect(self._on_group_selected_id)
        self._strategy_widget.request_toggle_suggest_switch.connect(self._on_toggle_suggest_switch)
        self._strategy_widget.request_toggle_experimental.connect(self._on_toggle_experimental_groups)

        self._settings_widget = SettingsWidget(
            self._prefs,
            settings=self._settings,
            timeframes=self._timeframes,
        )
        self._settings_widget.preferences_changed.connect(self._on_preferences_changed)
        self._settings_widget.save_requested.connect(self.request_save_preferences.emit)
        self._settings_widget.test_sound_requested.connect(self.request_test_sound.emit)
        self._settings_widget.reset_gym_requested.connect(self.request_reset_gym.emit)
        self._settings_widget.reset_learning_requested.connect(self.request_reset_learning.emit)
        self._settings_widget.apply_paper_balance_requested.connect(
            self.request_apply_paper_balance.emit
        )
        self._settings_widget.export_brain_requested.connect(self.request_export_brain.emit)
        self._settings_widget.import_brain_requested.connect(self.request_import_brain.emit)
        self._settings_widget.refresh_asset_pools_requested.connect(
            self.request_refresh_asset_pools.emit
        )

        self._pages = QStackedWidget()
        self._pages.setMinimumSize(0, 0)
        self._pages.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._pages.addWidget(self._build_live_page())
        self._pages.addWidget(self._build_alerts_page())
        self._pages.addWidget(self._strategy_widget)
        self._pages.addWidget(
            backtest_widget
            if backtest_widget is not None
            else self._build_placeholder_page(
                "Backtesting Histórico y Auto-Estudio",
                "Ejecuta simulaciones reproducibles desde terminal: "
                "uv run trader study --symbol BTCUSDT --timeframe 15m",
            )
        )
        self._pages.addWidget(
            gym_widget
            if gym_widget is not None
            else self._build_placeholder_page(
                "Modo Gimnasio (Replay Interactivo)",
                "Conecta GymService para practicar vela por vela sobre velas cacheadas.",
            )
        )
        self._pages.addWidget(
            journal_widget
            if journal_widget is not None
            else self._build_placeholder_page(
                "Diario de Trading y Evaluación Diaria",
                "Conecta JournalService para activar el diario interactivo.",
            )
        )
        self._pages.addWidget(self._settings_widget)
        body.addWidget(self._pages, 1)
        outer.addLayout(body, 1)

        self._status_bar = self.statusBar()
        self._status_bar.showMessage(
            "Listo · Ctrl+K buscar par · Ctrl+B ocultar menú · Doble clic en gráfico para centrar"
        )

        shortcut_search = QShortcut(QKeySequence("Ctrl+K"), self)
        shortcut_search.activated.connect(self.open_search_dialog)

        shortcut_sidebar = QShortcut(QKeySequence("Ctrl+B"), self)
        shortcut_sidebar.activated.connect(self._toggle_sidebar_shortcut)

        shortcut_fullscreen = QShortcut(QKeySequence("F11"), self)
        shortcut_fullscreen.activated.connect(self._toggle_fullscreen_shortcut)

        shortcut_bg = QShortcut(QKeySequence("Ctrl+Shift+B"), self)
        shortcut_bg.activated.connect(self.request_enter_background.emit)

        shortcut_quit = QShortcut(QKeySequence("Ctrl+Q"), self)
        shortcut_quit.activated.connect(self._on_quit_requested)

        self._vm.state_changed.connect(self.refresh_state)
        self._vm.candles_changed.connect(self.refresh_chart)
        self._vm.alert_added.connect(self._prepend_alert)
        self._vm.ghost_mode_changed.connect(self._sync_ghost_action)
        self._vm.status_message.connect(self._status_bar.showMessage)

        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(250)
        self._clock_timer.timeout.connect(self._refresh_countdown)
        self._clock_timer.start()

        self.apply_preferences(self._prefs)
        self.refresh_state()
        self.refresh_chart()

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("Panel")
        bar.setMinimumWidth(0)
        bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 8, 12, 8)
        layout.setSpacing(8)

        self._btn_toggle_sidebar = QPushButton()
        self._btn_toggle_sidebar.setIcon(app_icon("menu", TEXT_PRIMARY))
        self._btn_toggle_sidebar.setIconSize(QSize(18, 18))
        self._btn_toggle_sidebar.setCheckable(True)
        self._btn_toggle_sidebar.setChecked(True)
        self._btn_toggle_sidebar.setFixedWidth(36)
        self._btn_toggle_sidebar.setToolTip("Ocultar o mostrar menú lateral (Ctrl+B)")
        self._btn_toggle_sidebar.toggled.connect(self.toggle_sidebar)
        layout.addWidget(self._btn_toggle_sidebar)

        brand_ico = QLabel()
        brand_ico.setPixmap(app_pixmap("live", ACCENT_CYAN, 20))
        brand = QLabel("Trader")
        brand.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 17px; font-weight: 800;")
        layout.addWidget(brand_ico)
        layout.addWidget(brand)

        self._btn_open_search = QPushButton("  Buscar par (Ctrl+K)...")
        self._btn_open_search.setIcon(app_icon("search", TEXT_MUTED))
        self._btn_open_search.setIconSize(QSize(16, 16))
        self._btn_open_search.setMinimumWidth(140)
        self._btn_open_search.setMaximumWidth(240)
        self._btn_open_search.setToolTip("Abre el buscador emergente de activos (Cripto, Forex y Favoritos).")
        self._btn_open_search.setStyleSheet(
            "QPushButton { background-color: #0f172a; color: #94a3b8; border: 1px solid #334155; "
            "border-radius: 6px; padding: 6px 12px; text-align: left; font-weight: 500; }"
            f"QPushButton:hover {{ border-color: {ACCENT_CYAN}; color: {TEXT_PRIMARY}; }}"
        )
        self._btn_open_search.clicked.connect(self.open_search_dialog)
        layout.addWidget(self._btn_open_search)

        self._lbl_latency_bar = QLabel("● Conectando...")
        self._lbl_latency_bar.setStyleSheet(
            "padding: 4px 10px; border-radius: 8px; font-weight: 700;"
        )
        layout.addWidget(self._lbl_latency_bar)
        layout.addStretch(1)

        self._btn_paper = QPushButton("Paper: OFF")
        self._btn_paper.setIcon(app_icon("paper", TEXT_PRIMARY))
        self._btn_paper.setCheckable(True)
        self._btn_paper.setToolTip("Practica señales en vivo con capital virtual sin arriesgar dinero real.")
        self._btn_paper.toggled.connect(self._on_paper_toggled)
        layout.addWidget(self._btn_paper)

        self._btn_autopilot = QPushButton("Auto: OFF")
        self._btn_autopilot.setIcon(app_icon("strategy", TEXT_MUTED))
        self._btn_autopilot.setCheckable(True)
        self._btn_autopilot.setToolTip(
            "Auto (Solo Paper): filtra señales 4/4 con la Membrana Adaptativa (Fase 4), "
            "opera exclusivamente en Paper Trading y mantiene tu temporalidad fija."
        )
        self._btn_autopilot.clicked.connect(self._on_autopilot_clicked)
        layout.addWidget(self._btn_autopilot)

        self._btn_overlay = QPushButton("Overlay")
        self._btn_overlay.setIcon(app_icon("overlay", ACCENT_CYAN))
        self._btn_overlay.setCheckable(True)
        self._btn_overlay.setChecked(True)
        self._btn_overlay.setToolTip("Muestra u oculta la ventana flotante compacta sobre tus gráficos.")
        self._btn_overlay.toggled.connect(self.request_toggle_overlay.emit)
        layout.addWidget(self._btn_overlay)

        # Menú compacto Herramientas con iconos vectoriales
        self._btn_tools = QPushButton("Herramientas")
        self._btn_tools.setIcon(app_icon("tools", TEXT_PRIMARY))
        self._tools_menu = QMenu(self)

        self._act_ghost = QAction(app_icon("ghost", ACCENT_CYAN), "Modo Fantasma (Ctrl+Shift+G)", self)
        self._act_ghost.setCheckable(True)
        self._act_ghost.toggled.connect(self.request_toggle_ghost.emit)

        act_region = QAction(app_icon("region", TEXT_PRIMARY), "Seleccionar Región de Captura", self)
        act_region.triggered.connect(self.request_select_region.emit)

        act_capture = QAction(app_icon("capture", TEXT_PRIMARY), "Capturar Pantalla (Ctrl+Shift+C)", self)
        act_capture.triggered.connect(self.request_capture.emit)

        act_pos_win = QAction(app_icon("live", COLOR_GREEN), "Monitor de Operaciones (Ventana aparte)", self)
        act_pos_win.triggered.connect(self.request_open_position_monitor.emit)

        self._act_sound = QAction(app_icon("sound_on", COLOR_GREEN), "Alertas Sonoras", self)
        self._act_sound.setCheckable(True)
        self._act_sound.setChecked(True)
        self._act_sound.toggled.connect(self._on_sound_action_toggled)

        act_bg = QAction(app_icon("overlay", ACCENT_CYAN), "Enviar a segundo plano (Ctrl+Shift+B)", self)
        act_bg.triggered.connect(self.request_enter_background.emit)

        act_quit = QAction(app_icon("close", COLOR_RED), "Salir completamente (Ctrl+Q)", self)
        act_quit.triggered.connect(self._on_quit_requested)

        self._tools_menu.addAction(act_pos_win)
        self._tools_menu.addSeparator()
        self._tools_menu.addAction(self._act_ghost)
        self._tools_menu.addSeparator()
        self._tools_menu.addAction(act_region)
        self._tools_menu.addAction(act_capture)
        self._tools_menu.addSeparator()
        self._tools_menu.addAction(self._act_sound)
        self._tools_menu.addSeparator()
        self._tools_menu.addAction(act_bg)
        self._tools_menu.addAction(act_quit)
        self._btn_tools.setMenu(self._tools_menu)
        layout.addWidget(self._btn_tools)

        return bar

    def set_background_close_intercept(self, enabled: bool) -> None:
        """Activa el interceptado del botón cerrar (X) para mantener la app viva en segundo plano."""
        self._background_close_intercept = bool(enabled)

    def prepare_force_quit(self) -> None:
        """Permite cerrar la ventana definitivamente sin enviarla a segundo plano."""
        self._force_quit = True

    def _on_quit_requested(self) -> None:
        self._force_quit = True
        self.request_quit_app.emit()

    @property
    def is_in_background(self) -> bool:
        return self._window_in_background

    def set_background_mode(self, active: bool) -> None:
        """Pausa/reanuda repintados costosos del gráfico al entrar o salir de segundo plano.

        Los hilos de datos, PaperTrader, AutoPilot, Auxiliar Chartista y vigilancia SL/TP
        siguen operando al 100% en segundo plano.
        """
        new_state = bool(active)
        if new_state == self._window_in_background:
            return
        self._window_in_background = new_state
        if new_state:
            if self._clock_timer.isActive():
                self._clock_timer.stop()
        else:
            if not self._clock_timer.isActive():
                self._clock_timer.start()
            self.refresh_state()
            self.refresh_chart()
            if self._pages.currentIndex() == 0:
                self._chart.ensure_visible_repaint()
            self.restored_from_background.emit()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            if self.isMinimized():
                self.set_background_mode(True)
            elif self.isVisible():
                self.set_background_mode(False)

    def hideEvent(self, event: object) -> None:
        super().hideEvent(event)  # type: ignore[arg-type]
        self.set_background_mode(True)

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        if not self.isMinimized():
            self.set_background_mode(False)
            QTimer.singleShot(0, self._repaint_after_restore)

    def _repaint_after_restore(self) -> None:
        if not self._window_in_background and self.isVisible() and not self.isMinimized():
            self.refresh_state()
            self.refresh_chart()
            if self._pages.currentIndex() == 0:
                self._chart.ensure_visible_repaint()

    def closeEvent(self, event: object) -> None:
        if (
            not self._force_quit
            and self._background_close_intercept
            and self._prefs.run_in_background_on_close
        ):
            event.ignore()  # type: ignore[attr-defined]
            self.request_enter_background.emit()
            return
        super().closeEvent(event)  # type: ignore[arg-type]
        if self._background_close_intercept:
            self.request_quit_app.emit()

    def _on_sound_action_toggled(self, enabled: bool) -> None:
        self._act_sound.setIcon(
            app_icon("sound_on", COLOR_GREEN) if enabled else app_icon("sound_off", TEXT_MUTED)
        )
        self.request_toggle_sound.emit(enabled)

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("Panel")
        side.setFixedWidth(168)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(8, 10, 8, 10)
        layout.setSpacing(6)

        nav_items = (
            ("En Vivo", "live"),
            ("Alertas", "alerts"),
            ("Estrategia", "strategy"),
            ("Backtest", "backtest"),
            ("Gimnasio", "gym"),
            ("Diario", "journal"),
            ("Configuración", "settings"),
        )
        self._nav_buttons: list[QPushButton] = []
        for idx, (name, icon_key) in enumerate(nav_items):
            btn = QPushButton(f" {name}")
            btn.setIcon(app_icon(icon_key, ACCENT_CYAN if idx == 0 else TEXT_PRIMARY))
            btn.setIconSize(QSize(self._prefs.icon_size, self._prefs.icon_size))
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            btn.setStyleSheet(
                "QPushButton { text-align: left; padding: 8px 10px; }"
                f"QPushButton:checked {{ border-left: 3px solid {ACCENT_CYAN}; }}"
            )
            btn.clicked.connect(lambda _checked, i=idx: self._select_page(i))
            layout.addWidget(btn)
            self._nav_buttons.append(btn)
        layout.addStretch(1)

        # Tarjeta compacta en vivo del Auxiliar Chartista (pensamiento paralelo al sistema principal)
        self._chartist_card = QFrame()
        self._chartist_card.setObjectName("Card")
        self._chartist_card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        c_lay = QVBoxLayout(self._chartist_card)
        c_lay.setContentsMargins(8, 8, 8, 8)
        c_lay.setSpacing(4)

        ch_hdr = QHBoxLayout()
        ch_hdr.setSpacing(4)
        lbl_ch_title = QLabel("AUXILIAR")
        lbl_ch_title.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 10px; font-weight: 800;")
        self._lbl_chartist_badge = QLabel("SOMBRA")
        self._lbl_chartist_badge.setStyleSheet(
            f"color: {ACCENT_CYAN}; border: 1px solid {ACCENT_CYAN}; "
            "border-radius: 5px; padding: 1px 5px; font-size: 9px; font-weight: 800;"
        )
        ch_hdr.addWidget(lbl_ch_title)
        ch_hdr.addStretch(1)
        ch_hdr.addWidget(self._lbl_chartist_badge)
        c_lay.addLayout(ch_hdr)

        self._lbl_chartist_validated = QLabel("Validados: 0/10")
        self._lbl_chartist_validated.setWordWrap(True)
        self._lbl_chartist_validated.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_chartist_validated.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 700;")
        c_lay.addWidget(self._lbl_chartist_validated)

        self._lbl_chartist_thought = QLabel("Esperando cierre de vela para evaluar 10 patrones...")
        self._lbl_chartist_thought.setWordWrap(True)
        self._lbl_chartist_thought.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_chartist_thought.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 10px;")
        c_lay.addWidget(self._lbl_chartist_thought)

        layout.addWidget(self._chartist_card)
        return side

    def toggle_sidebar(self, visible: bool) -> None:
        """Oculta o despliega la barra lateral de navegación para dar más espacio al gráfico."""
        self._sidebar.setVisible(visible)
        self._btn_toggle_sidebar.blockSignals(True)
        self._btn_toggle_sidebar.setChecked(visible)
        self._btn_toggle_sidebar.blockSignals(False)

    def _toggle_sidebar_shortcut(self) -> None:
        self.toggle_sidebar(not self._sidebar.isVisible())

    def _toggle_fullscreen_shortcut(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _select_page(self, index: int) -> None:
        was_gym = self._pages.currentIndex() == self._gym_page_idx
        self._pages.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setChecked(i == index)
        # Regla de rendimiento: pausar repintados del gráfico En Vivo dentro de Gimnasio
        in_gym = index == self._gym_page_idx
        self._live_chart_paused = in_gym
        if was_gym and not in_gym:
            if self._gym_widget is not None and hasattr(self._gym_widget, "pause_playback"):
                self._gym_widget.pause_playback()
        if index == 0:
            self._chart.ensure_visible_repaint()
            self.refresh_chart()
            self._chart.ensure_visible_repaint()
        elif in_gym and self._gym_widget is not None and hasattr(self._gym_widget, "on_page_entered"):
            self._gym_widget.on_page_entered()
        elif index == self._journal_page_idx and self._journal_widget is not None and hasattr(self._journal_widget, "refresh"):
            self._journal_widget.refresh()

    def _open_gym_in_journal(self) -> None:
        if self._journal_widget is not None and hasattr(self._journal_widget, "set_origin_filter"):
            self._journal_widget.set_origin_filter("gym")
        self._select_page(self._journal_page_idx)

    def _build_alerts_page(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        hdr_row = QHBoxLayout()
        ico = QLabel()
        ico.setPixmap(app_pixmap("alerts", ACCENT_CYAN, 20))
        hdr = QLabel("Historial de Alertas de la Sesión")
        hdr.setObjectName("Title")
        hdr_row.addWidget(ico)
        hdr_row.addWidget(hdr)
        hdr_row.addStretch(1)
        lay.addLayout(hdr_row)

        sub = QLabel("Aquí se registran todas las señales PREPARANDO y CONFIRMADAS sin distraer tu gráfico.")
        sub.setObjectName("Muted")
        lay.addWidget(sub)

        self._alerts_list = QListWidget()
        lay.addWidget(self._alerts_list, 1)
        return panel

    def _build_live_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # ZONA 1 (Izquierda/Centro — MIRAR: gráfico a ancho completo)
        chart_panel = QFrame()
        chart_panel.setObjectName("Panel")
        chart_panel.setMinimumWidth(0)
        c_lay = QVBoxLayout(chart_panel)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(6)

        # Fila 1 cabecera: Símbolo + Precio en vivo + Favorito + Estrategia + EMAs + Centrar
        chart_hdr = QHBoxLayout()
        chart_hdr.setSpacing(8)
        self._lbl_chart_title = QLabel(f"{self._vm.active_symbol}")
        self._lbl_chart_title.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 17px; font-weight: 800;")
        chart_hdr.addWidget(self._lbl_chart_title)

        self._lbl_live_price = QLabel("--")
        self._lbl_live_price.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-size: 16px; font-weight: 800; padding: 0 4px;"
        )
        chart_hdr.addWidget(self._lbl_live_price)

        self._btn_fav = QPushButton()
        self._btn_fav.setCheckable(True)
        self._btn_fav.setFixedWidth(34)
        self._btn_fav.setToolTip("Fijar o quitar de favoritos.")
        self._btn_fav.clicked.connect(self._on_fav_clicked)
        chart_hdr.addWidget(self._btn_fav)

        self._lbl_loading = QLabel("")
        self._lbl_loading.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 12px; font-weight: 700;")
        chart_hdr.addWidget(self._lbl_loading)
        chart_hdr.addStretch(1)

        self._cmb_group = QComboBox()
        self._cmb_group.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._cmb_group.setMinimumContentsLength(14)
        self._cmb_group.setToolTip("Cambia el grupo/playbook activo (los overlays del gráfico se actualizan al instante).")
        for g in self._strategies_catalog.groups:
            if g.tier == "core" or self._prefs.show_experimental_groups:
                self._cmb_group.addItem(g.name, g.id)
        idx_g = self._cmb_group.findData(self._vm.active_group_id)
        if idx_g >= 0:
            self._cmb_group.setCurrentIndex(idx_g)
        self._cmb_group.currentIndexChanged.connect(self._on_group_combo_changed)
        chart_hdr.addWidget(self._cmb_group)

        self._lbl_group_style = QLabel(playbook_style_tag(self._vm.active_group_id))
        self._lbl_group_style.setToolTip(
            "Naturaleza del Playbook activo: Tendencia, Reversión (contra-extremo), Ruptura o Intradía."
        )
        self._lbl_group_style.setStyleSheet(
            f"color: {TEXT_MUTED}; background-color: rgba(15, 23, 42, 0.85); "
            f"border: 1px solid {BORDER_SUBTLE}; border-radius: 6px; "
            "padding: 2px 7px; font-size: 11px; font-weight: 700;"
        )
        chart_hdr.addWidget(self._lbl_group_style)

        self._lbl_group_rec = QLabel("Recomendado")
        self._lbl_group_rec.setStyleSheet(
            f"color: {COLOR_GREEN}; border: 1px solid {COLOR_GREEN}; "
            "border-radius: 6px; padding: 3px 8px; font-size: 11px; font-weight: 800;"
        )
        chart_hdr.addWidget(self._lbl_group_rec)

        self._btn_strategy_pill = QPushButton(" Guía")
        self._btn_strategy_pill.setIcon(app_icon("strategy", ACCENT_CYAN))
        self._btn_strategy_pill.setIconSize(QSize(14, 14))
        self._btn_strategy_pill.setToolTip(
            "Abre las tarjetas didácticas ('Cómo se trabaja') de todos los playbooks."
        )
        self._btn_strategy_pill.setStyleSheet(
            f"QPushButton {{ background-color: rgba(56, 189, 248, 0.12); color: {ACCENT_CYAN}; "
            f"border: 1px solid #263244; border-radius: 6px; padding: 4px 9px; font-size: 11px; font-weight: 700; }}"
            f"QPushButton:hover {{ border-color: {ACCENT_CYAN}; }}"
        )
        self._btn_strategy_pill.clicked.connect(lambda: self._select_page(2))
        chart_hdr.addWidget(self._btn_strategy_pill)

        btn_center = QPushButton("Centrar")
        btn_center.setIcon(app_icon("center", TEXT_PRIMARY))
        btn_center.setToolTip("Re-enfocar velas (o doble clic en el gráfico).")
        btn_center.clicked.connect(lambda: self._chart.fit_to_candles())
        chart_hdr.addWidget(btn_center)
        c_lay.addLayout(chart_hdr)

        # Fila 2 cabecera: Selector estilo broker (accesos rápidos + desplegable 1m a 12h sin días)
        tf_strip = QHBoxLayout()
        tf_strip.setSpacing(5)
        tf_ico = QLabel()
        tf_ico.setPixmap(app_pixmap("clock", TEXT_MUTED, 14))
        tf_lbl = QLabel("Velas:")
        tf_lbl.setObjectName("Muted")
        tf_strip.addWidget(tf_ico)
        tf_strip.addWidget(tf_lbl)

        self._cmb_timeframe = QComboBox()
        self._cmb_timeframe.setMinimumWidth(148)
        self._cmb_timeframe.setToolTip(
            "Selector de temporalidad (minutos y horas hasta 12h, sin velas diarias)."
        )
        minute_tfs = [tf for tf in self._timeframes if tf.endswith("m")]
        hour_tfs = [tf for tf in self._timeframes if tf.endswith("h")]
        other_tfs = [tf for tf in self._timeframes if not tf.endswith(("m", "h"))]
        for tf in minute_tfs:
            self._cmb_timeframe.addItem(timeframe_display_label(tf), tf)
        if minute_tfs and hour_tfs:
            self._cmb_timeframe.insertSeparator(self._cmb_timeframe.count())
        for tf in hour_tfs:
            self._cmb_timeframe.addItem(timeframe_display_label(tf), tf)
        for tf in other_tfs:
            self._cmb_timeframe.addItem(timeframe_display_label(tf), tf)
        idx_tf = self._cmb_timeframe.findData(self._vm.active_timeframe)
        if idx_tf >= 0:
            self._cmb_timeframe.setCurrentIndex(idx_tf)
        self._cmb_timeframe.currentIndexChanged.connect(self._on_tf_combo_changed)
        tf_strip.addWidget(self._cmb_timeframe)

        # Accesos rápidos de 1 clic para las temporalidades más usadas
        quick_tfs = [tf for tf in QUICK_TIMEFRAMES if tf in self._timeframes]
        if not quick_tfs:
            quick_tfs = list(self._timeframes[:5])
        self._tf_buttons.clear()
        for tf in quick_tfs:
            btn = QPushButton(tf)
            btn.setCheckable(True)
            btn.setChecked(tf == self._vm.active_timeframe)
            btn.setFixedHeight(26)
            btn.setStyleSheet(
                "QPushButton { padding: 2px 9px; font-size: 12px; border-radius: 5px; }"
                f"QPushButton:checked {{ background-color: rgba(56, 189, 248, 0.24); "
                f"color: {ACCENT_CYAN}; border: 1px solid {ACCENT_CYAN}; font-weight: 800; }}"
            )
            btn.clicked.connect(lambda _c, t=tf: self._on_tf_changed(t))
            tf_strip.addWidget(btn)
            self._tf_buttons[tf] = btn
        tf_strip.addStretch(1)

        # Píldora discreta para volver a mostrar el banner de operación cuando está oculto
        self._btn_pos_restore = QPushButton("● Posición abierta · Mostrar")
        self._btn_pos_restore.setFixedHeight(26)
        self._btn_pos_restore.setToolTip("Vuelve a mostrar el panel de control de tu operación abierta abajo del gráfico.")
        self._btn_pos_restore.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.16); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; border-radius: 6px; padding: 2px 10px; font-size: 11px; font-weight: 800;"
        )
        self._btn_pos_restore.clicked.connect(self._show_position_banner)
        self._btn_pos_restore.hide()
        tf_strip.addWidget(self._btn_pos_restore)
        c_lay.addLayout(tf_strip)

        # Banner no intrusivo de sugerencia de grupo al cambiar régimen (nunca cambia sin permiso)
        self._regime_banner = QFrame()
        self._regime_banner.setObjectName("Card")
        self._regime_banner.setMinimumWidth(0)
        self._regime_banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self._regime_banner.setStyleSheet(
            f"QFrame#Card {{ background-color: rgba(245, 158, 11, 0.12); "
            f"border: 1px solid {COLOR_AMBER}; border-radius: 8px; }}"
        )
        rb_lay = QHBoxLayout(self._regime_banner)
        rb_lay.setContentsMargins(10, 6, 10, 6)
        rb_lay.setSpacing(8)
        self._lbl_regime_suggest = QLabel("")
        self._lbl_regime_suggest.setWordWrap(True)
        self._lbl_regime_suggest.setMinimumWidth(0)
        self._lbl_regime_suggest.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_regime_suggest.setStyleSheet(f"color: {COLOR_AMBER}; font-weight: 700; background: transparent;")
        self._btn_accept_suggest = QPushButton("Cambiar")
        self._btn_accept_suggest.setStyleSheet(
            f"background-color: rgba(245, 158, 11, 0.22); color: {COLOR_AMBER}; border: 1px solid {COLOR_AMBER}; font-weight: 800;"
        )
        self._btn_accept_suggest.clicked.connect(self._accept_regime_suggestion)
        btn_ignore = QPushButton("Ignorar")
        btn_ignore.clicked.connect(self._dismiss_regime_suggestion)
        rb_lay.addWidget(self._lbl_regime_suggest, 1)
        rb_lay.addWidget(self._btn_accept_suggest)
        rb_lay.addWidget(btn_ignore)
        self._regime_banner.hide()

        # Banner compacto Swing: avisa si usas 1m–3m con Playbook orientado a Swing (15m/1h/4h)
        self._swing_tf_banner = QFrame()
        self._swing_tf_banner.setObjectName("Card")
        self._swing_tf_banner.setMinimumWidth(0)
        self._swing_tf_banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self._swing_tf_banner.setStyleSheet(
            f"QFrame#Card {{ background-color: rgba(56, 189, 248, 0.10); "
            f"border: 1px solid {ACCENT_CYAN}; border-radius: 8px; }}"
        )
        sw_lay = QHBoxLayout(self._swing_tf_banner)
        sw_lay.setContentsMargins(10, 5, 10, 5)
        sw_lay.setSpacing(6)
        self._lbl_swing_hint = QLabel("")
        self._lbl_swing_hint.setWordWrap(True)
        self._lbl_swing_hint.setMinimumWidth(0)
        self._lbl_swing_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_swing_hint.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 700; background: transparent;")
        self._btn_swing_15m = QPushButton("Cambiar a 15m")
        self._btn_swing_15m.clicked.connect(lambda: self._on_tf_changed("15m"))
        self._btn_swing_1h = QPushButton("Cambiar a 1h")
        self._btn_swing_1h.clicked.connect(lambda: self._on_tf_changed("1h"))
        sw_lay.addWidget(self._lbl_swing_hint, 1)
        sw_lay.addWidget(self._btn_swing_15m)
        sw_lay.addWidget(self._btn_swing_1h)
        self._swing_tf_banner.hide()

        self._chart = LiveChartWidget()
        c_lay.addWidget(self._chart, 1)
        # Banners debajo del gráfico con ancho mínimo 0 para nunca bloquear pantalla completa
        c_lay.addWidget(self._swing_tf_banner)
        c_lay.addWidget(self._regime_banner)

        # Banner de notificación en tiempo real al tocar SL o TP
        self._sl_tp_hit_banner = QFrame()
        self._sl_tp_hit_banner.setObjectName("Card")
        self._sl_tp_hit_banner.setMinimumWidth(0)
        self._sl_tp_hit_banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        hit_lay = QHBoxLayout(self._sl_tp_hit_banner)
        hit_lay.setContentsMargins(10, 6, 10, 6)
        hit_lay.setSpacing(8)
        self._lbl_hit_msg = QLabel("")
        self._lbl_hit_msg.setWordWrap(True)
        self._lbl_hit_msg.setMinimumWidth(0)
        self._lbl_hit_msg.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._btn_hit_journal = QPushButton("Ver en Diario")
        self._btn_hit_journal.setIcon(app_icon("journal", TEXT_PRIMARY))
        self._btn_hit_journal.clicked.connect(lambda: self._select_page(self._journal_page_idx))
        btn_hit_close = QPushButton("×")
        btn_hit_close.setFixedWidth(28)
        btn_hit_close.clicked.connect(self._sl_tp_hit_banner.hide)
        hit_lay.addWidget(self._lbl_hit_msg, 1)
        hit_lay.addWidget(self._btn_hit_journal)
        hit_lay.addWidget(btn_hit_close)
        self._sl_tp_hit_banner.hide()
        c_lay.addWidget(self._sl_tp_hit_banner)

        # Banner de Posición Abierta en Vivo (abajo del gráfico, ocultable y abrible en ventana aparte)
        self._position_banner = QFrame()
        self._position_banner.setObjectName("Card")
        self._position_banner.setMinimumWidth(0)
        self._position_banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self._position_banner.setStyleSheet(
            f"QFrame#Card {{ background-color: rgba(16, 185, 129, 0.12); "
            f"border: 1px solid {COLOR_GREEN}; border-radius: 8px; }}"
        )
        pb_lay = QHBoxLayout(self._position_banner)
        pb_lay.setContentsMargins(10, 6, 10, 6)
        pb_lay.setSpacing(8)

        self._lbl_pos_title = QLabel("ABIERTA")
        self._lbl_pos_title.setMinimumWidth(0)
        self._lbl_pos_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_pos_title.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-weight: 800; background: transparent;"
        )
        self._lbl_pos_pnl = QLabel("+0.00R (0.00%)")
        self._lbl_pos_pnl.setStyleSheet(
            f"color: {COLOR_GREEN}; font-weight: 900; background: transparent;"
        )
        self._pos_progress = QProgressBar()
        self._pos_progress.setRange(0, 100)
        self._pos_progress.setValue(50)
        self._pos_progress.setFixedWidth(90)
        self._pos_progress.setFixedHeight(9)
        self._pos_progress.setTextVisible(False)
        self._pos_progress.setToolTip("Progreso en vivo desde Stop Loss (0%) hasta Take Profit (100%).")

        self._btn_pos_edit_levels = QPushButton("Editar SL/TP")
        self._btn_pos_edit_levels.setIcon(app_icon("shield", ACCENT_CYAN))
        self._btn_pos_edit_levels.setToolTip("Abre el editor en vivo de SL, TP, R:R y Breakeven.")
        self._btn_pos_edit_levels.clicked.connect(lambda: self.request_open_levels_dialog.emit(True))

        self._btn_pos_popout = QPushButton("Ventana")
        self._btn_pos_popout.setIcon(app_icon("overlay", ACCENT_CYAN))
        self._btn_pos_popout.setToolTip("Abre el Monitor de Operaciones en una ventana independiente.")
        self._btn_pos_popout.clicked.connect(self.request_open_position_monitor.emit)

        self._btn_pos_journal = QPushButton("Diario")
        self._btn_pos_journal.setIcon(app_icon("journal", TEXT_PRIMARY))
        self._btn_pos_journal.clicked.connect(lambda: self._select_page(self._journal_page_idx))

        self._btn_pos_close = QPushButton("Cerrar")
        self._btn_pos_close.setIcon(app_icon("close", COLOR_RED))
        self._btn_pos_close.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.20); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; font-weight: 800;"
        )
        self._btn_pos_close.clicked.connect(self._on_close_active_position_clicked)

        self._btn_pos_hide = QPushButton("Ocultar")
        self._btn_pos_hide.setToolTip("Oculta este panel (vuelve a mostrarlo junto a las velas).")
        self._btn_pos_hide.clicked.connect(self._hide_position_banner)

        pb_lay.addWidget(self._lbl_pos_title, 1)
        pb_lay.addWidget(self._lbl_pos_pnl)
        pb_lay.addWidget(self._pos_progress)
        pb_lay.addWidget(self._btn_pos_edit_levels)
        pb_lay.addWidget(self._btn_pos_popout)
        pb_lay.addWidget(self._btn_pos_journal)
        pb_lay.addWidget(self._btn_pos_close)
        pb_lay.addWidget(self._btn_pos_hide)
        self._position_banner.hide()
        c_lay.addWidget(self._position_banner)
        layout.addWidget(chart_panel, 1)

        # ZONA 2 (Derecha — DECIDIR: flujo cognitivo scrollable para nunca trabar altura en X11)
        self._right_scroll = QScrollArea()
        self._right_scroll.setWidgetResizable(True)
        self._right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._right_scroll.setFixedWidth(306)
        self._right_scroll.setStyleSheet(f"QScrollArea {{ background-color: {BG_DARK}; border: none; }}")

        self._right_panel = QFrame()
        self._right_panel.setObjectName("Panel")
        self._right_panel.setMinimumWidth(0)
        i_lay = QVBoxLayout(self._right_panel)
        i_lay.setContentsMargins(12, 10, 12, 12)
        i_lay.setSpacing(9)

        lbl_step1 = QLabel("1 · QUÉ HACER AHORA")
        lbl_step1.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 0.8px;")
        i_lay.addWidget(lbl_step1)

        # Bloque 1: Semáforo principal grande
        self._action_card = QFrame()
        ac_lay = QVBoxLayout(self._action_card)
        ac_lay.setContentsMargins(12, 14, 12, 14)
        ac_lay.setSpacing(4)
        self._lbl_action_title = QLabel("ESPERA")
        self._lbl_action_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_action_title.setStyleSheet("font-size: 21px; font-weight: 900; background: transparent;")
        self._lbl_action_sub = QLabel("0 de 4 condiciones")
        self._lbl_action_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_action_sub.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; background: transparent;")
        ac_lay.addWidget(self._lbl_action_title)
        ac_lay.addWidget(self._lbl_action_sub)
        i_lay.addWidget(self._action_card)

        # Bloque 2: Guía humana + barra limpia + 4 condiciones
        lbl_step2 = QLabel("2 · POR QUÉ (CONFLUENCIAS)")
        lbl_step2.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 0.8px;")
        i_lay.addWidget(lbl_step2)

        self._lbl_guidance = QLabel("Observando el mercado hasta que haya una oportunidad clara.")
        self._lbl_guidance.setWordWrap(True)
        self._lbl_guidance.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_guidance.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: 13px; font-weight: 600; padding: 2px 4px;"
        )
        i_lay.addWidget(self._lbl_guidance)

        self._lbl_mtf_regime = QLabel("Régimen: -- · MTF: --")
        self._lbl_mtf_regime.setWordWrap(True)
        self._lbl_mtf_regime.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_mtf_regime.setStyleSheet(
            f"color: {ACCENT_CYAN}; background-color: #0f172a; border: 1px solid #263244; "
            "border-radius: 6px; padding: 4px 6px; font-size: 11px; font-weight: 700;"
        )
        i_lay.addWidget(self._lbl_mtf_regime)

        self._lbl_volume_mode = QLabel("")
        self._lbl_volume_mode.setWordWrap(True)
        self._lbl_volume_mode.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_volume_mode.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        self._lbl_volume_mode.hide()
        i_lay.addWidget(self._lbl_volume_mode)

        self._confl_bar = QProgressBar()
        self._confl_bar.setRange(0, 4)
        self._confl_bar.setValue(0)
        self._confl_bar.setTextVisible(False)
        self._confl_bar.setFixedHeight(8)
        i_lay.addWidget(self._confl_bar)

        pills_grid = QGridLayout()
        pills_grid.setSpacing(8)
        self._pill_trend = _RuleBadge("Tendencia")
        self._pill_rsi = _RuleBadge("Fuerza")
        self._pill_price = _RuleBadge("Precio")
        self._pill_vol = _RuleBadge("Volumen")
        pills_grid.addWidget(self._pill_trend, 0, 0)
        pills_grid.addWidget(self._pill_rsi, 0, 1)
        pills_grid.addWidget(self._pill_price, 1, 0)
        pills_grid.addWidget(self._pill_vol, 1, 1)
        i_lay.addLayout(pills_grid)

        # Tarjeta compacta Criterio IA (Fase 4 — evaluada solo en señales 4/4 cerradas)
        self._ai_card = QFrame()
        self._ai_card.setObjectName("Card")
        self._ai_card.setMinimumWidth(0)
        self._ai_card.setStyleSheet(
            f"QFrame#Card {{ background-color: rgba(15, 23, 42, 0.90); "
            f"border: 1px solid {BORDER_SUBTLE}; border-radius: 8px; }}"
        )
        ai_lay = QVBoxLayout(self._ai_card)
        ai_lay.setContentsMargins(9, 7, 9, 7)
        ai_lay.setSpacing(4)

        ai_hdr = QHBoxLayout()
        ai_hdr.setSpacing(6)
        lbl_ai_t = QLabel("CRITERIO IA")
        lbl_ai_t.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-size: 10px; font-weight: 800; letter-spacing: 0.6px; background: transparent;"
        )
        self._lbl_ai_conf = QLabel("Warmup")
        self._lbl_ai_conf.setStyleSheet(
            f"color: {TEXT_MUTED}; border: 1px solid {BORDER_SUBTLE}; border-radius: 5px; "
            "padding: 1px 6px; font-size: 10px; font-weight: 800; background: transparent;"
        )
        ai_hdr.addWidget(lbl_ai_t)
        ai_hdr.addStretch(1)
        ai_hdr.addWidget(self._lbl_ai_conf)
        ai_lay.addLayout(ai_hdr)

        self._lbl_ai_prob = QLabel("Esperando señal 4/4 cerrada para puntuar...")
        self._lbl_ai_prob.setWordWrap(True)
        self._lbl_ai_prob.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: 12px; font-weight: 800; background: transparent;"
        )
        self._lbl_ai_reasons = QLabel("")
        self._lbl_ai_reasons.setWordWrap(True)
        self._lbl_ai_reasons.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px; background: transparent;"
        )
        self._lbl_ai_reasons.hide()
        ai_lay.addWidget(self._lbl_ai_prob)
        ai_lay.addWidget(self._lbl_ai_reasons)
        i_lay.addWidget(self._ai_card)

        # Bloque 3: Cierre de vela + Niveles + Botones directos
        lbl_step3 = QLabel("3 · TIEMPO Y ACCIÓN RÁPIDA")
        lbl_step3.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 0.8px;")
        i_lay.addWidget(lbl_step3)

        timer_card = QFrame()
        timer_card.setObjectName("Card")
        tc_lay = QVBoxLayout(timer_card)
        tc_lay.setContentsMargins(10, 10, 10, 10)
        tc_lay.setSpacing(6)

        cd_row = QHBoxLayout()
        cd_row.addStretch(1)
        cd_ico = QLabel()
        cd_ico.setStyleSheet("background: transparent;")
        cd_ico.setPixmap(app_pixmap("clock", TEXT_MUTED, 14))
        lbl_cd_hdr = QLabel("CIERRE DE VELA")
        lbl_cd_hdr.setObjectName("Muted")
        lbl_cd_hdr.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 700; background: transparent;")
        cd_row.addWidget(cd_ico)
        cd_row.addWidget(lbl_cd_hdr)
        cd_row.addStretch(1)
        tc_lay.addLayout(cd_row)

        self._lbl_countdown = QLabel("--:--")
        self._lbl_countdown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_countdown.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-size: 24px; font-weight: 800; background: transparent;"
        )
        self._lbl_levels_summary = QLabel("SL --  ·  TP --  ·  R:R --")
        self._lbl_levels_summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_levels_summary.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px; background: transparent;"
        )
        self._btn_adjust_levels = QPushButton(" Ajustar SL/TP")
        self._btn_adjust_levels.setIcon(app_icon("shield", ACCENT_CYAN))
        self._btn_adjust_levels.setToolTip(
            "Abre el editor para personalizar Stop Loss, Take Profit, relación R:R y cierre automático."
        )
        self._btn_adjust_levels.setStyleSheet(
            f"QPushButton {{ background-color: rgba(56, 189, 248, 0.12); color: {ACCENT_CYAN}; "
            f"border: 1px solid #263244; border-radius: 6px; padding: 4px 10px; font-weight: 700; }}"
            f"QPushButton:hover {{ border-color: {ACCENT_CYAN}; }}"
        )
        self._btn_adjust_levels.clicked.connect(
            lambda: self.request_open_levels_dialog.emit(self._vm.active_position is not None)
        )
        tc_lay.addWidget(self._lbl_countdown)
        tc_lay.addWidget(self._lbl_levels_summary)
        tc_lay.addWidget(self._btn_adjust_levels)
        i_lay.addWidget(timer_card)

        self._lbl_bias_notice = QLabel("")
        self._lbl_bias_notice.setWordWrap(True)
        self._lbl_bias_notice.setStyleSheet(
            f"background-color: rgba(245, 158, 11, 0.14); color: {COLOR_AMBER}; "
            f"border: 1px solid {COLOR_AMBER}; border-radius: 6px; padding: 6px 8px; "
            "font-size: 11px; font-weight: 700;"
        )
        self._lbl_bias_notice.hide()
        i_lay.addWidget(self._lbl_bias_notice)

        i_lay.addStretch(1)

        self._btn_quick_buy = QPushButton(" Registrar Compra")
        self._btn_quick_buy.setIcon(app_icon("buy", COLOR_GREEN))
        self._btn_quick_buy.setIconSize(QSize(18, 18))
        self._btn_quick_buy.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.22); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; padding: 10px; font-size: 13px; font-weight: 800;"
        )
        self._btn_quick_buy.setToolTip("Registra una compra en tu Diario con captura automática Antes.")
        self._btn_quick_buy.clicked.connect(lambda: self._on_quick_trade_clicked("buy"))

        self._btn_quick_sell = QPushButton(" Registrar Venta")
        self._btn_quick_sell.setIcon(app_icon("sell", COLOR_RED))
        self._btn_quick_sell.setIconSize(QSize(18, 18))
        self._btn_quick_sell.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.22); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; padding: 10px; font-size: 13px; font-weight: 800;"
        )
        self._btn_quick_sell.setToolTip("Registra una venta en tu Diario con captura automática Antes.")
        self._btn_quick_sell.clicked.connect(lambda: self._on_quick_trade_clicked("sell"))

        i_lay.addWidget(self._btn_quick_buy)
        i_lay.addWidget(self._btn_quick_sell)
        self._right_scroll.setWidget(self._right_panel)
        layout.addWidget(self._right_scroll, 0)

        return page

    @staticmethod
    def _build_placeholder_page(title: str, subtitle: str) -> QWidget:
        w = QFrame()
        w.setObjectName("Panel")
        lay = QVBoxLayout(w)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t = QLabel(title)
        t.setObjectName("Title")
        s = QLabel(subtitle)
        s.setObjectName("Muted")
        s.setWordWrap(True)
        lay.addWidget(t)
        lay.addWidget(s)
        return w

    # --- Preferencias visuales y escalado en vivo ---

    def _on_preferences_changed(self, prefs: UiPreferences) -> None:
        self.apply_preferences(prefs)
        self.request_preferences_changed.emit(prefs)

    def apply_preferences(self, prefs: UiPreferences) -> None:
        """Aplica tamaño de fuente, iconos, visibilidad y opciones del gráfico al instante."""
        clean = prefs.normalized()
        self._prefs = clean
        px = clean.font_size
        ico_sz = QSize(clean.icon_size, clean.icon_size)

        qss = build_app_qss(px)
        self.setStyleSheet(qss)
        self._search_dialog.setStyleSheet(qss)

        # Escalar anchos laterales con techo seguro para nunca romper pantalla completa en X11
        self._sidebar.setFixedWidth(min(210, max(148, int(round(148 * (px / 13.5))))))
        self._right_scroll.setFixedWidth(min(360, max(295, int(round(295 * (px / 14.0))))))

        for btn in self._nav_buttons:
            btn.setIconSize(ico_sz)
        for btn in (
            self._btn_toggle_sidebar,
            self._btn_open_search,
            self._btn_paper,
            self._btn_autopilot,
            self._btn_overlay,
            self._btn_tools,
            self._btn_quick_buy,
            self._btn_quick_sell,
        ):
            btn.setIconSize(ico_sz)

        # Escalar cabeceras y lectura principal
        self._lbl_chart_title.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: {px + 4}px; font-weight: 800;"
        )
        self._lbl_guidance.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: {px}px; font-weight: 600; padding: 2px 4px;"
        )
        self._lbl_countdown.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-size: {px + 10}px; font-weight: 800; background: transparent;"
        )
        self._lbl_levels_summary.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: {max(11, px - 1)}px; background: transparent;"
        )
        self._btn_quick_buy.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.22); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; padding: 10px; font-size: {px}px; font-weight: 800;"
        )
        self._btn_quick_sell.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.22); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; padding: 10px; font-size: {px}px; font-weight: 800;"
        )

        for pill in (self._pill_trend, self._pill_rsi, self._pill_price, self._pill_vol):
            pill.set_font_size(px)

        tf_h = max(26, px + 14)
        for tf_btn in self._tf_buttons.values():
            tf_btn.setFixedHeight(tf_h)
            tf_btn.setStyleSheet(
                f"QPushButton {{ padding: 2px 9px; font-size: {max(11, px - 1)}px; border-radius: 5px; }}"
                f"QPushButton:checked {{ background-color: rgba(56, 189, 248, 0.24); "
                f"color: {ACCENT_CYAN}; border: 1px solid {ACCENT_CYAN}; font-weight: 800; }}"
            )

        self._chart.apply_visual_settings(
            font_size=px,
            visible_bars=clean.visible_bars,
            show_grid=clean.show_grid,
            show_levels=clean.show_levels,
        )
        self._strategy_widget.apply_font_size(px)

        self._act_sound.blockSignals(True)
        self._act_sound.setChecked(clean.sound_enabled)
        self._act_sound.setIcon(
            app_icon("sound_on", COLOR_GREEN) if clean.sound_enabled else app_icon("sound_off", TEXT_MUTED)
        )
        self._act_sound.blockSignals(False)

        self.refresh_state()

    # --- Catálogo dinámico, búsqueda emergente y favoritos ---

    def open_search_dialog(self) -> None:
        """Abre la ventana emergente de búsqueda de pares (Cripto, Forex y Favoritos)."""
        self._search_dialog.set_data(self._catalog, self._favorites, self._vm.watchlist_prices)
        self._search_dialog.prepare_open()
        self._search_dialog.open()

    def set_catalog(self, assets: Sequence[AssetInfo]) -> None:
        self._catalog = list(assets)
        self._search_dialog.set_data(self._catalog, self._favorites, self._vm.watchlist_prices)

    def set_favorites(self, favorites: Sequence[tuple[str, str]]) -> None:
        self._favorites = [(s.upper(), m.lower()) for s, m in favorites]
        self._search_dialog.set_data(self._catalog, self._favorites, self._vm.watchlist_prices)
        self._update_fav_button()

    def _is_favorite(self, symbol: str) -> bool:
        sym = symbol.upper()
        return any(s == sym for s, _ in self._favorites)

    def _update_fav_button(self) -> None:
        is_fav = self._is_favorite(self._vm.active_symbol)
        self._btn_fav.blockSignals(True)
        self._btn_fav.setChecked(is_fav)
        self._btn_fav.setIcon(
            app_icon("star_filled", COLOR_AMBER) if is_fav else app_icon("star_outline", TEXT_MUTED)
        )
        self._btn_fav.blockSignals(False)

    def _activate_asset(self, asset: AssetInfo) -> None:
        self._select_page(0)
        self._active_market = asset.market
        self._loading_symbol = asset.symbol
        self._lbl_loading.setText(f"Cargando {asset.symbol}...")
        gen = self._vm.bump_context_generation()
        self._chart.set_context_generation(gen)
        self._chart.reset_series_focus(clear_overlays=True)
        self.request_switch_market.emit(asset.market.value, asset.symbol)
        self._update_fav_button()

    def _on_fav_clicked(self) -> None:
        self.request_toggle_favorite.emit(self._active_market.value, self._vm.active_symbol)

    def _on_group_combo_changed(self, _index: int) -> None:
        gid = self._cmb_group.currentData()
        if isinstance(gid, str) and gid:
            self._on_group_selected_id(gid)

    def _on_group_selected_id(self, group_id: str) -> None:
        self.set_active_group(group_id)
        self._regime_banner.hide()
        self._chart.reset_series_focus(clear_overlays=True)
        # Redibujar overlays y banners (Swing/contexto) de inmediato sin esperar al próximo tick
        self.refresh_state()
        self.refresh_chart()
        self.request_change_group.emit(group_id)

    def _refresh_group_combo_recommendations(self) -> None:
        """Colorea cada estrategia del desplegable (verde=recomendada, ámbar=cautela, rojo=no recomendada)."""
        ctx = self._vm.strategy_context
        regime_str = ctx.regime.lower() if ctx is not None else MarketRegime.TRENDING.value
        rec_key = (self._active_market.value, self._vm.active_timeframe, regime_str)
        if rec_key == self._last_combo_rec_key:
            return
        self._last_combo_rec_key = rec_key

        try:
            regime_enum = MarketRegime(regime_str)
        except ValueError:
            regime_enum = MarketRegime.TRENDING

        has_real_vol = self._active_market is MarketType.CRYPTO
        ranked = self._group_recommender.recommend_all(
            market=self._active_market,
            has_real_volume=has_real_vol,
            timeframe=self._vm.active_timeframe,
            regime=regime_enum,
            include_experimental=True,
        )
        by_id = {r.group_id: r for r in ranked}
        status_colors = {
            RecommendationStatus.RECOMENDADO: COLOR_GREEN,
            RecommendationStatus.CAUTELA: COLOR_AMBER,
            RecommendationStatus.NO_RECOMENDADO: COLOR_RED,
            RecommendationStatus.ESPERAR_VOLATILIDAD: COLOR_RED,
        }

        self._cmb_group.blockSignals(True)
        try:
            for idx in range(self._cmb_group.count()):
                gid = self._cmb_group.itemData(idx)
                if not isinstance(gid, str):
                    continue
                rec = by_id.get(gid)
                if rec is None:
                    continue
                color = status_colors.get(rec.status, TEXT_PRIMARY)
                self._cmb_group.setItemIcon(idx, app_icon("dot", color))
                self._cmb_group.setItemData(
                    idx,
                    QBrush(QColor(color)),
                    Qt.ItemDataRole.ForegroundRole,
                )
                self._cmb_group.setItemData(
                    idx,
                    f"{rec.status.value.upper()}: {rec.reason}",
                    Qt.ItemDataRole.ToolTipRole,
                )
        finally:
            self._cmb_group.blockSignals(False)

    def set_active_group(self, group_id: str) -> None:
        gen = self._vm.set_active_group(group_id)
        self._chart.set_context_generation(gen)
        self._cmb_group.blockSignals(True)
        idx = self._cmb_group.findData(group_id)
        if idx >= 0:
            self._cmb_group.setCurrentIndex(idx)
        self._cmb_group.blockSignals(False)
        self._lbl_group_style.setText(playbook_style_tag(group_id))
        self._strategy_widget.refresh_live()

    def set_active_market_context(self, market: MarketType) -> None:
        self._active_market = market
        self._last_combo_rec_key = None
        self._strategy_widget.set_market_context(market)
        self._refresh_group_combo_recommendations()

    def _on_toggle_suggest_switch(self, enabled: bool) -> None:
        self._prefs = replace(self._prefs, suggest_regime_switch=enabled).normalized()
        if not enabled:
            self._regime_banner.hide()
        self.request_save_preferences.emit(self._prefs)

    def _on_toggle_experimental_groups(self, enabled: bool) -> None:
        self._prefs = replace(self._prefs, show_experimental_groups=enabled).normalized()
        self.request_save_preferences.emit(self._prefs)

    def show_sl_tp_hit_notice(self, event: TradeSlTpHit) -> None:
        """Muestra aviso claro en tiempo real cuando una operación toca su SL o TP."""
        is_tp = event.hit_level.upper() == "TP"
        color = COLOR_GREEN if is_tp else COLOR_RED
        bg = "rgba(16, 185, 129, 0.16)" if is_tp else "rgba(239, 68, 68, 0.16)"
        if event.auto_closed:
            r_val = event.trade.r_multiple or 0.0
            icon = "✓" if is_tp else "✕"
            msg = (
                f"{icon} {event.hit_level} alcanzado en {event.trade.symbol} "
                f"@ {format_price_label(event.hit_price)} · Cerrada automáticamente en {r_val:+.2f}R"
            )
        else:
            msg = (
                f"⚠ Precio tocó tu {event.hit_level} en {event.trade.symbol} "
                f"({format_price_label(event.hit_price)}) — confirma el cierre en tu broker/Diario."
            )
            color = COLOR_AMBER
            bg = "rgba(245, 158, 11, 0.16)"

        self._lbl_hit_msg.setText(msg)
        self._lbl_hit_msg.setStyleSheet(f"color: {color}; font-weight: 800; background: transparent;")
        self._sl_tp_hit_banner.setStyleSheet(
            f"QFrame#Card {{ background-color: {bg}; border: 1px solid {color}; border-radius: 8px; }}"
        )
        self._sl_tp_hit_banner.show()
        self._status_bar.showMessage(msg)

    def _accept_regime_suggestion(self) -> None:
        if self._suggested_group_id:
            self._on_group_selected_id(self._suggested_group_id)

    def _dismiss_regime_suggestion(self) -> None:
        ctx = self._vm.strategy_context
        if ctx is not None:
            self._dismissed_suggestion_key = (ctx.regime, ctx.recommended_group_id)
        self._regime_banner.hide()

    def _on_quick_trade_clicked(self, action: str) -> None:
        """Da confirmación visual inmediata en el botón y emite el registro de operación."""
        if action == "buy":
            self._btn_quick_buy.setText(" ✓ ¡Compra registrada!")
            QTimer.singleShot(1800, lambda: self._btn_quick_buy.setText(" Registrar Compra"))
        else:
            self._btn_quick_sell.setText(" ✓ ¡Venta registrada!")
            QTimer.singleShot(1800, lambda: self._btn_quick_sell.setText(" Registrar Venta"))
        self.request_quick_trade.emit(action)

    def _on_close_active_position_clicked(self) -> None:
        pos = self._vm.active_position
        if pos is not None:
            self.request_close_active_trade.emit(pos.trade_id)

    def _hide_position_banner(self) -> None:
        self._position_banner_hidden = True
        self._position_banner.hide()
        if self._vm.active_position is not None:
            self._btn_pos_restore.show()

    def _show_position_banner(self) -> None:
        self._position_banner_hidden = False
        self._btn_pos_restore.hide()
        if self._vm.active_position is not None:
            self._position_banner.show()

    def _refresh_chartist_sidebar_card(self) -> None:
        """Actualiza la tarjeta izquierda con lo que está pensando y validando el Auxiliar Chartista."""
        th = self._vm.chartist_thought
        if th is None:
            en = self._prefs.chartist_assistant_enabled
            allow_ex = self._prefs.chartist_assistant_allow_execution
            badge = "OFF" if not en else ("PAPER" if allow_ex else "SOMBRA")
            b_col = TEXT_MUTED if not en else (COLOR_GREEN if allow_ex else ACCENT_CYAN)
            self._lbl_chartist_badge.setText(badge)
            self._lbl_chartist_badge.setStyleSheet(
                f"color: {b_col}; border: 1px solid {b_col}; "
                "border-radius: 5px; padding: 1px 5px; font-size: 9px; font-weight: 800;"
            )
            self._lbl_chartist_validated.setText("Validados: --")
            self._lbl_chartist_thought.setText(
                "Desactivado en Configuración."
                if not en
                else f"Escuchando {self._vm.active_symbol} {self._vm.active_timeframe} al cierre de vela..."
            )
            return

        b_col = (
            TEXT_MUTED
            if th.status_badge == "OFF"
            else (
                COLOR_GREEN
                if th.status_badge in ("PAPER", "AVISO")
                else ACCENT_CYAN
            )
        )
        self._lbl_chartist_badge.setText(th.status_badge)
        self._lbl_chartist_badge.setStyleSheet(
            f"color: {b_col}; border: 1px solid {b_col}; "
            "border-radius: 5px; padding: 1px 5px; font-size: 9px; font-weight: 800;"
        )

        from trader.domain.analysis.chartist import CHARTIST_PATTERN_IDS

        total_pat = len(CHARTIST_PATTERN_IDS)
        n_val = len(th.validated_patterns)
        if n_val > 0:
            short_names = ", ".join(p.split("(")[0].strip() for p in th.validated_patterns[:2])
            if n_val > 2:
                short_names += f" +{n_val - 2}"
            self._lbl_chartist_validated.setText(f"Validados ({th.timeframe}): {n_val}/{total_pat} · {short_names}")
            self._lbl_chartist_validated.setStyleSheet(f"color: {COLOR_GREEN}; font-size: 10px; font-weight: 700;")
            self._lbl_chartist_validated.setToolTip("Patrones VALIDADO_ACTIVO:\n• " + "\n• ".join(th.validated_patterns))
        else:
            sh_extra = f" · Sombra: {th.shadow_count}" if th.shadow_count > 0 else " (cuarentena)"
            self._lbl_chartist_validated.setText(f"Validados ({th.timeframe}): 0/{total_pat}{sh_extra}")
            self._lbl_chartist_validated.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 700;")
            self._lbl_chartist_validated.setToolTip(
                f"En {th.timeframe} ningún patrón ha superado aún la cuarentena ({th.shadow_count} detecciones en Sombra). "
                "En 15m suelen validarse más rápido; ejecuta Auto-Estudio o deja aprender en Sombra."
            )

        t_col = (
            COLOR_GREEN
            if th.last_kind in ("executed", "promoted", "advisory")
            else (COLOR_AMBER if th.last_kind in ("blocked", "demoted") else (ACCENT_CYAN if th.last_kind == "shadow" else TEXT_PRIMARY))
        )
        self._lbl_chartist_thought.setText(th.thought)
        self._lbl_chartist_thought.setStyleSheet(f"color: {t_col}; font-size: 10px; font-weight: 600;")
        self._lbl_chartist_thought.setToolTip(
            f"Auxiliar Chartista · {th.symbol} {th.timeframe}\n"
            f"Modo: {th.status_badge} | Velas cerradas vistas: {th.candles_seen}\n"
            f"{th.thought}"
        )

    def _refresh_position_banner(self) -> None:
        pos = self._vm.active_position
        if pos is None:
            self._last_position_trade_id = None
            self._position_banner_hidden = False
            self._position_banner.hide()
            self._btn_pos_restore.hide()
            return
        if pos.trade_id != self._last_position_trade_id:
            self._last_position_trade_id = pos.trade_id
            self._position_banner_hidden = False

        side_txt = "COMPRA" if pos.side is Side.BUY else "VENTA"
        self._lbl_pos_title.setText(
            f"OPERACIÓN ABIERTA: {side_txt} {pos.symbol} @ {format_price_label(pos.entry_price)}"
        )
        metrics = self._vm.floating_position_metrics()
        if metrics is not None:
            pct, r_mult, prog = metrics
            winning = r_mult >= 0.0
            color = COLOR_GREEN if winning else COLOR_RED
            tag = "GANANDO" if winning else "PERDIENDO"
            self._lbl_pos_pnl.setText(f"{tag} {r_mult:+.2f}R ({pct:+.2f}%)")
            self._lbl_pos_pnl.setStyleSheet(
                f"color: {color}; font-weight: 900; background: transparent;"
            )
            self._pos_progress.setValue(prog)
            self._pos_progress.setStyleSheet(
                f"QProgressBar::chunk {{ background-color: {color}; border-radius: 4px; }}"
            )
            bg_rgba = "rgba(16, 185, 129, 0.14)" if winning else "rgba(239, 68, 68, 0.14)"
            self._position_banner.setStyleSheet(
                f"QFrame#Card {{ background-color: {bg_rgba}; border: 1px solid {color}; border-radius: 8px; }}"
            )
            self._btn_pos_restore.setText(f"● Posición ({r_mult:+.2f}R) · Mostrar")
            self._btn_pos_restore.setStyleSheet(
                f"background-color: {bg_rgba}; color: {color}; "
                f"border: 1px solid {color}; border-radius: 6px; padding: 2px 10px; font-size: 11px; font-weight: 800;"
            )

        if self._position_banner_hidden:
            self._position_banner.hide()
            self._btn_pos_restore.show()
        else:
            self._btn_pos_restore.hide()
            self._position_banner.show()

    # --- Eventos y refresco ---

    def _on_paper_toggled(self, checked: bool) -> None:
        self._btn_paper.setText("Paper: ON" if checked else "Paper: OFF")
        self.request_toggle_paper.emit(checked)

    def set_paper_status(self, enabled: bool, balance: float) -> None:
        self._btn_paper.blockSignals(True)
        self._btn_paper.setChecked(enabled)
        self._btn_paper.setText(f"Paper: ${balance:,.2f}" if enabled else "Paper: OFF")
        self._btn_paper.blockSignals(False)

    def _on_autopilot_clicked(self, checked: bool) -> None:
        if checked:
            from PySide6.QtWidgets import QMessageBox

            msg = QMessageBox(self)
            msg.setWindowTitle("Activar Auto (Solo Paper)")
            msg.setIcon(QMessageBox.Icon.Information)
            msg.setText("¿Activar modo Auto (Solo Paper — 100% Simulación)?")
            msg.setInformativeText(
                "• Opera EXCLUSIVAMENTE en Paper Trading con capital virtual (nunca dinero real).\n"
                "• Si Paper Trading estaba apagado, se activará automáticamente.\n"
                "• Tu temporalidad de velas se mantiene fija.\n"
                "• Se detiene automáticamente tras pérdidas seguidas o si se detecta Drift."
            )
            btn_ok = msg.addButton("Sí, activar Auto (Paper)", QMessageBox.ButtonRole.AcceptRole)
            msg.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole)
            msg.exec()
            if msg.clickedButton() is not btn_ok:
                self._btn_autopilot.blockSignals(True)
                self._btn_autopilot.setChecked(False)
                self._btn_autopilot.blockSignals(False)
                return
        self.request_toggle_autopilot.emit(checked)

    def set_autopilot_status(self, *, enabled: bool, braked: bool = False, reason: str = "") -> None:
        self._btn_autopilot.blockSignals(True)
        self._btn_autopilot.setChecked(enabled)
        if braked and not enabled:
            self._btn_autopilot.setText("Auto: FRENADO")
            self._btn_autopilot.setIcon(app_icon("alerts", COLOR_AMBER))
            self._btn_autopilot.setStyleSheet(
                f"background-color: rgba(245, 158, 11, 0.20); color: {COLOR_AMBER}; "
                f"border: 1px solid {COLOR_AMBER}; font-weight: 800;"
            )
            self._btn_autopilot.setToolTip(reason or "Auto frenado automáticamente por seguridad.")
        elif enabled:
            self._btn_autopilot.setText("Auto: ACTIVO (Paper)")
            self._btn_autopilot.setIcon(app_icon("strategy", COLOR_GREEN))
            self._btn_autopilot.setStyleSheet(
                f"background-color: rgba(16, 185, 129, 0.22); color: {COLOR_GREEN}; "
                f"border: 1px solid {COLOR_GREEN}; font-weight: 800;"
            )
            self._btn_autopilot.setToolTip(
                reason or "Auto activo (100% Paper Trading · temporalidad fija)."
            )
        else:
            self._btn_autopilot.setText("Auto: OFF")
            self._btn_autopilot.setIcon(app_icon("strategy", TEXT_MUTED))
            self._btn_autopilot.setStyleSheet("")
            self._btn_autopilot.setToolTip(
                "Auto (Solo Paper): filtra señales 4/4 con la Membrana Adaptativa (Fase 4)."
            )
        self._btn_autopilot.blockSignals(False)

    def _refresh_ai_card(self) -> None:
        score = self._vm.last_signal_score
        drift = self._vm.drift_status
        if score is None:
            conf_txt = drift.state if drift is not None else "Warmup"
            self._lbl_ai_conf.setText(conf_txt)
            self._lbl_ai_prob.setText("Esperando señal 4/4 cerrada para puntuar...")
            self._lbl_ai_reasons.hide()
            return

        conf_col = (
            COLOR_RED
            if score.confidence == "Drift"
            else (COLOR_GREEN if score.confidence == "Calibrado" else ACCENT_CYAN)
        )
        origin_txt = score.calibration_origin or str(score.sample_size)
        self._lbl_ai_conf.setText(f"{score.confidence} ({origin_txt})")
        self._lbl_ai_conf.setStyleSheet(
            f"color: {conf_col}; border: 1px solid {conf_col}; border-radius: 5px; "
            "padding: 1px 6px; font-size: 10px; font-weight: 800; background: transparent;"
        )
        risk_lbl = (
            "Riesgo alto (1.25×)"
            if score.risk_multiplier >= 1.2
            else ("Riesgo conservador (0.5×)" if score.risk_multiplier <= 0.6 else "Riesgo normal (1.0×)")
        )
        self._lbl_ai_prob.setText(
            f"P(TP): {score.probability_tp * 100:.0f}% · E[R]: {score.expected_r:+.2f}R · {score.suggested_action}\n"
            f"Sugerencia: {risk_lbl}"
        )
        if score.reasons:
            lines = []
            for r in score.reasons[:3]:
                sign = "+" if r.impact_pct > 0 else ""
                pct_str = f"{sign}{r.impact_pct:.0f}%: " if abs(r.impact_pct) >= 0.2 else ""
                lines.append(f"• {pct_str}{r.label}")
            self._lbl_ai_reasons.setText("\n".join(lines))
            self._lbl_ai_reasons.show()
        else:
            self._lbl_ai_reasons.hide()

    def _sync_timeframe_controls(self, tf: str) -> None:
        self._cmb_timeframe.blockSignals(True)
        idx = self._cmb_timeframe.findData(tf)
        if idx >= 0:
            self._cmb_timeframe.setCurrentIndex(idx)
        self._cmb_timeframe.blockSignals(False)
        for key, btn in self._tf_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == tf)
            btn.blockSignals(False)

    def _on_tf_combo_changed(self, _index: int) -> None:
        tf = self._cmb_timeframe.currentData()
        if isinstance(tf, str) and tf and tf != self._vm.active_timeframe:
            self._on_tf_changed(tf)

    def _on_tf_changed(self, tf: str) -> None:
        self._sync_timeframe_controls(tf)
        self._loading_symbol = self._vm.active_symbol
        self._lbl_loading.setText(f"Cargando {tf}...")
        self._vm.set_active(self._vm.active_symbol, tf)
        self._chart.set_context_generation(self._vm.context_generation)
        self._chart.reset_series_focus(clear_overlays=True)
        self.request_change_timeframe.emit(tf)

    def _sync_ghost_action(self, enabled: bool) -> None:
        self._act_ghost.blockSignals(True)
        self._act_ghost.setChecked(enabled)
        self._act_ghost.blockSignals(False)

    def _refresh_countdown(self) -> None:
        self._lbl_countdown.setText(self._vm.countdown_text())

    def _prepend_alert(self, entry: AlertEntry) -> None:
        item = QListWidgetItem(f"{entry.time_str} · {entry.symbol} {entry.timeframe} — {entry.label} ({entry.detail})")
        if entry.side is Side.BUY:
            item.setIcon(app_icon("buy", COLOR_GREEN))
        elif entry.side is Side.SELL:
            item.setIcon(app_icon("sell", COLOR_RED))
        else:
            item.setIcon(app_icon("alerts", TEXT_MUTED))
        self._alerts_list.insertItem(0, item)
        while self._alerts_list.count() > 50:
            self._alerts_list.takeItem(self._alerts_list.count() - 1)

    def set_bias_notice(self, message: str) -> None:
        """Muestra u oculta un aviso proactivo de sesgo emocional en el panel de acción."""
        clean = message.strip()
        if clean:
            self._lbl_bias_notice.setText(f"⚠ {clean}")
            self._lbl_bias_notice.show()
        else:
            self._lbl_bias_notice.hide()

    def refresh_chart(self) -> None:
        if self._live_chart_paused or self._window_in_background:
            return
        candles = self._vm.active_candles()
        if candles:
            if self._loading_symbol == self._vm.active_symbol:
                self._loading_symbol = None
                self._lbl_loading.setText("")
            last = candles[-1]
            p_color = COLOR_GREEN if last.close >= last.open else COLOR_RED
            self._lbl_live_price.setText(format_price_label(last.close))
            self._lbl_live_price.setStyleSheet(
                f"color: {p_color}; font-size: {self._prefs.font_size + 3}px; font-weight: 800; padding: 0 4px;"
            )
        ema_f, ema_s = self._vm.active_emas()
        markers = self._vm.active_markers()
        entry, sl, tp, is_pos = self._vm.active_levels_info()
        live_p = candles[-1].close if candles else self._vm.watchlist_prices.get(self._vm.active_symbol)
        self._chart.set_price_levels(entry, sl, tp, is_position=is_pos, live_price=live_p)

        # Overlays dinámicos del grupo activo (ignorar ctx si pertenece a un grupo/par/TF anterior)
        cfg = self._strategies_catalog.get(self._vm.active_group_id)
        overlay_keys: set[str] = set(cfg.overlays) if cfg is not None else {"ema_20", "ema_50"}
        fib_zone: tuple[float, float] | None = None
        horizontal_levels: list[tuple[str, str, float]] = []
        ctx = self._vm.strategy_context
        if (
            ctx is not None
            and ctx.symbol.upper() == self._vm.active_symbol
            and ctx.timeframe == self._vm.active_timeframe
            and ctx.group_id == self._vm.active_group_id
        ):
            for ov in ctx.overlays:
                if isinstance(ov, ChartOverlay):
                    if ov.kind is OverlayKind.ZONE and ov.value_low is not None and ov.value_high is not None:
                        fib_zone = (ov.value_low, ov.value_high)
                    elif ov.kind is OverlayKind.LEVEL and ov.value_low is not None:
                        horizontal_levels.append((ov.key, ov.label, ov.value_low))
                    else:
                        overlay_keys.add(ov.key)
        overlay_series = self._vm.active_overlay_series(overlay_keys)
        self._chart.set_context_generation(self._vm.context_generation)
        self._chart.update_chart(
            candles,
            ema_f,
            ema_s,
            markers,
            overlay_series=overlay_series,
            fib_zone=fib_zone,
            horizontal_levels=horizontal_levels,
            group_id=self._vm.active_group_id,
            generation=self._vm.context_generation,
        )
        self._refresh_position_banner()

    def refresh_state(self) -> None:
        self._lbl_chart_title.setText(f"{self._vm.active_symbol}")
        self._sync_timeframe_controls(self._vm.active_timeframe)
        self._refresh_group_combo_recommendations()
        self._update_fav_button()
        self._refresh_countdown()
        self._strategy_widget.refresh_live()
        self._refresh_ai_card()
        self.set_autopilot_status(
            enabled=self._vm.autopilot_enabled,
            braked=self._vm.autopilot_braked,
            reason=self._vm.autopilot_reason,
        )

        status_txt = self._vm.feed_status.value.upper()
        lat = self._vm.latency
        lcolor = latency_color(lat.status)

        if status_txt == "DISCONNECTED":
            pill_text = "● Sin conexión"
            lcolor = COLOR_RED
            if self._vm.feed_detail:
                self._status_bar.showMessage(f"Error de conexión: {self._vm.feed_detail}")
        elif status_txt == "CONNECTING":
            pill_text = "● Conectando..."
            lcolor = COLOR_AMBER
        elif lat.stale_seconds > 0:
            pill_text = f"● Congelado ({lat.stale_seconds:.0f}s)"
            lcolor = COLOR_RED
        elif lat.status is LatencyStatus.OK:
            pill_text = f"● En vivo ({lat.total_ms:.0f} ms)"
        elif lat.status is LatencyStatus.WARN:
            pill_text = f"● Lento ({lat.total_ms:.0f} ms)"
        else:
            pill_text = f"● Atrasado ({lat.total_ms:.0f} ms)"

        self._lbl_latency_bar.setText(pill_text)
        self._lbl_latency_bar.setToolTip(
            f"Estado: {status_txt}\n"
            f"Red / Internet: {lat.network_ms:.1f} ms\n"
            f"App local: {lat.app_ms:.2f} ms\n"
            f"Desfase reloj: {lat.clock_offset_ms:+.1f} ms\n"
            f"Edad de vela actual: {lat.candle_age_ms / 1000.0:.1f} s"
        )
        self._lbl_latency_bar.setStyleSheet(
            f"background-color: rgba(15, 23, 42, 220); color: {lcolor}; "
            f"border: 1px solid {lcolor}; border-radius: 8px; padding: 4px 10px; font-weight: 700;"
        )

        # Actualizar líneas SL/TP en el gráfico y banner de posición activa
        entry, sl, tp, is_pos = self._vm.active_levels_info()
        live_p = self._vm.watchlist_prices.get(self._vm.active_symbol)
        self._chart.set_price_levels(entry, sl, tp, is_position=is_pos, live_price=live_p)
        self._refresh_position_banner()
        self._refresh_chartist_sidebar_card()
        self._lbl_group_style.setText(playbook_style_tag(self._vm.active_group_id))

        # Aviso ligero Swing (0 escaneo multi-TF): solo reglas sobre Playbook activo y TF actual
        swing_groups = {"tendencia_institucional", "ruptura_volatilidad"}
        if self._vm.active_group_id in swing_groups and self._vm.active_timeframe in ("1m", "2m", "3m"):
            g_cfg = self._strategies_catalog.get(self._vm.active_group_id)
            g_name = g_cfg.name if g_cfg is not None else self._vm.active_group_id
            self._lbl_swing_hint.setText(
                f"Playbook Swing ({g_name}) en velas de {self._vm.active_timeframe}: "
                "el ruido intradía es alto; rinde mucho mejor en 15m, 1h o 4h."
            )
            self._swing_tf_banner.show()
        else:
            self._swing_tf_banner.hide()

        # Actualizar contexto de estrategia, MTF, recomendación y mentor en vivo
        ctx = self._vm.strategy_context
        if ctx is not None:
            rec_map = {
                "recomendado": ("Recomendado ahora", COLOR_GREEN),
                "cautela": ("Usar con cautela", COLOR_AMBER),
                "no_recomendado": ("No recomendado aquí", COLOR_RED),
                "esperar_volatilidad": ("Pausar volatilidad", COLOR_RED),
            }
            rec_txt, rec_col = rec_map.get(ctx.recommendation_status, ("Activo", ACCENT_CYAN))
            self._lbl_group_rec.setText(rec_txt)
            self._lbl_group_rec.setToolTip(ctx.recommendation_reason)
            self._lbl_group_rec.setStyleSheet(
                f"color: {rec_col}; border: 1px solid {rec_col}; "
                "border-radius: 6px; padding: 3px 8px; font-size: 11px; font-weight: 800;"
            )

            mtf_txt = f"MTF {ctx.mtf_timeframe}: {ctx.mtf_direction.upper()}" if ctx.mtf_timeframe else "MTF: --"
            if ctx.mtf_aligned is True:
                mtf_txt += " (A favor)"
                mtf_col = COLOR_GREEN
            elif ctx.mtf_aligned is False:
                mtf_txt += " (En contra)"
                mtf_col = COLOR_AMBER
            else:
                mtf_col = ACCENT_CYAN
            self._lbl_mtf_regime.setText(f"Régimen: {ctx.regime.upper()} · {mtf_txt}")
            self._lbl_mtf_regime.setToolTip(ctx.regime_reason)
            self._lbl_mtf_regime.setStyleSheet(
                f"color: {mtf_col}; background-color: #0f172a; border: 1px solid {mtf_col}; "
                "border-radius: 6px; padding: 4px 6px; font-size: 11px; font-weight: 700;"
            )

            if ctx.volume_mode_note:
                self._lbl_volume_mode.setText(ctx.volume_mode_note)
                self._lbl_volume_mode.show()
            else:
                self._lbl_volume_mode.hide()

            # Banner de sugerencia consciente de Auto (Solo Paper)
            prog = self._vm.autopilot_switch_progress
            auto_rotating = (
                self._vm.autopilot_enabled
                and self._prefs.auto_allow_playbook_switch
            )
            has_manual_suggestion = (
                self._prefs.suggest_regime_switch
                and ctx.recommendation_status in ("no_recomendado", "cautela")
                and bool(ctx.recommended_group_id)
                and ctx.recommended_group_id != ctx.group_id
                and self._dismissed_suggestion_key != (ctx.regime, ctx.recommended_group_id)
            )
            has_auto_target = auto_rotating and (
                (prog is not None and bool(prog.target_group_id) and prog.target_group_id != ctx.group_id)
                or (
                    ctx.recommendation_status in ("no_recomendado", "cautela")
                    and bool(ctx.recommended_group_id)
                    and ctx.recommended_group_id != ctx.group_id
                )
            )
            if has_auto_target:
                target_gid = (
                    prog.target_group_id
                    if (prog is not None and prog.target_group_id)
                    else ctx.recommended_group_id
                )
                rec_cfg = self._strategies_catalog.get(target_gid)
                rec_name = (
                    prog.target_group_name
                    if (prog is not None and prog.target_group_id == target_gid and prog.target_group_name)
                    else (rec_cfg.name if rec_cfg is not None else target_gid)
                )
                self._suggested_group_id = target_gid
                blocked_open = (self._vm.active_position is not None) or (
                    prog is not None and prog.blocked_by_open_position
                )
                if blocked_open:
                    self._lbl_regime_suggest.setText(
                        f"Auto: esperando cierre de operación abierta para rotar a '{rec_name}'..."
                    )
                else:
                    streak_cur = (
                        prog.streak
                        if (prog is not None and prog.target_group_id == target_gid)
                        else 0
                    )
                    req_bars = (
                        prog.required_candles
                        if prog is not None
                        else self._prefs.auto_playbook_confirm_candles
                    )
                    self._lbl_regime_suggest.setText(
                        f"Auto: confirmando cambio a '{rec_name}' (vela {streak_cur}/{req_bars} cerrada)..."
                    )
                self._btn_accept_suggest.setText("Cambiar ya")
                self._regime_banner.show()
            elif has_manual_suggestion:
                rec_cfg = self._strategies_catalog.get(ctx.recommended_group_id)
                rec_name = rec_cfg.name if rec_cfg is not None else ctx.recommended_group_id
                self._suggested_group_id = ctx.recommended_group_id
                self._lbl_regime_suggest.setText(
                    f"Régimen {ctx.regime.upper()}: se recomienda cambiar a '{rec_name}'. {ctx.recommendation_reason}"
                )
                self._btn_accept_suggest.setText("Cambiar")
                self._regime_banner.show()
            else:
                self._regime_banner.hide()

        # Panel derecho cognitivo
        sig = self._vm.signal
        p = self._engine_params
        action_px = self._prefs.font_size + 7
        default_labels = PLAYBOOK_DEFAULT_CONDITIONS.get(
            self._vm.active_group_id, ("Tendencia", "Precio", "Fuerza", "Volumen")
        )
        pills = (self._pill_trend, self._pill_rsi, self._pill_price, self._pill_vol)
        if sig is None:
            border_c, bg_c = signal_colors(SignalStage.NEUTRAL, None)
            self._action_card.setStyleSheet(
                f"background-color: {bg_c}; border: 2px solid {border_c}; border-radius: 10px;"
            )
            self._lbl_action_title.setText("ESPERA")
            self._lbl_action_title.setStyleSheet(
                f"color: {border_c}; font-size: {action_px}px; font-weight: 900; background: transparent;"
            )
            self._lbl_action_sub.setText("0 de 4 condiciones")
            self._lbl_guidance.setText("Observando el mercado hasta que haya una oportunidad clara.")
            self._confl_bar.setValue(0)
            for pill, lbl in zip(pills, default_labels, strict=True):
                pill.set_label(lbl)
                pill.set_state(False, "Esperando velas...")
            if sl is not None and tp is not None and entry is not None and abs(entry - sl) > 0:
                rr = abs(tp - entry) / abs(entry - sl)
                self._lbl_levels_summary.setText(
                    f"SL {format_price_label(sl)}  ·  TP {format_price_label(tp)}  ·  1:{rr:.2f}"
                )
            elif sl is not None and tp is not None:
                self._lbl_levels_summary.setText(
                    f"SL {format_price_label(sl)} (BE)  ·  TP {format_price_label(tp)}"
                )
            else:
                self._lbl_levels_summary.setText("SL --  ·  TP --  ·  R:R --")
        else:
            border_c, bg_c = signal_colors(sig.stage, sig.side)
            self._action_card.setStyleSheet(
                f"background-color: {bg_c}; border: 2px solid {border_c}; border-radius: 10px;"
            )
            self._lbl_action_title.setStyleSheet(
                f"color: {border_c}; font-size: {action_px}px; font-weight: 900; background: transparent;"
            )
            if sig.stage is SignalStage.CONFIRMED and sig.side is Side.BUY:
                self._lbl_action_title.setText("COMPRAR AHORA")
                self._lbl_action_sub.setText(f"Confirmada · {sig.confluences}/{sig.max_confluences}")
            elif sig.stage is SignalStage.CONFIRMED and sig.side is Side.SELL:
                self._lbl_action_title.setText("VENDER AHORA")
                self._lbl_action_sub.setText(f"Confirmada · {sig.confluences}/{sig.max_confluences}")
            elif sig.stage is SignalStage.PREPARING and sig.side is Side.BUY:
                self._lbl_action_title.setText("CASI LISTO · COMPRA")
                self._lbl_action_sub.setText(f"{sig.confluences}/{sig.max_confluences} · espera cierre")
            elif sig.stage is SignalStage.PREPARING and sig.side is Side.SELL:
                self._lbl_action_title.setText("CASI LISTO · VENTA")
                self._lbl_action_sub.setText(f"{sig.confluences}/{sig.max_confluences} · espera cierre")
            else:
                self._lbl_action_title.setText("ESPERA")
                self._lbl_action_sub.setText(f"{sig.confluences} de {sig.max_confluences} condiciones")

            self._confl_bar.setValue(sig.confluences)
            self._confl_bar.setStyleSheet(
                f"QProgressBar::chunk {{ background-color: {border_c}; border-radius: 4px; }}"
            )

            use_playbook_votes = (
                ctx is not None
                and ctx.group_id == self._vm.active_group_id
                and len(ctx.votes) == 4
            )
            if use_playbook_votes:
                assert ctx is not None
                if ctx.mentor_message:
                    self._lbl_guidance.setText(ctx.mentor_message)
                for pill, vote, fallback_lbl in zip(pills, ctx.votes, default_labels, strict=True):
                    lbl = getattr(vote, "short_label", "") or fallback_lbl
                    passed = bool(getattr(vote, "passed", False))
                    reason_txt = str(getattr(vote, "reason", "")) or lbl
                    pill.set_label(lbl)
                    pill.set_state(passed, reason_txt)
            else:
                ind = sig.indicators
                ema_f = ind.get("ema_fast", 0.0)
                ema_s = ind.get("ema_slow", 0.0)
                rsi = ind.get("rsi", 0.0)
                vol_ratio = ind.get("volume_ratio", 0.0)
                buy_s = int(ind.get("buy_score", 0))
                sell_s = int(ind.get("sell_score", 0))
                target_side = sig.side or (Side.BUY if buy_s >= sell_s else Side.SELL)

                trend_ok = (ema_f > ema_s) if target_side is Side.BUY else (ema_f < ema_s)
                rsi_ok = (
                    (p.rsi_buy_min <= rsi < p.rsi_buy_max)
                    if target_side is Side.BUY
                    else (p.rsi_sell_min < rsi <= p.rsi_sell_max)
                )
                price_ok = (sig.price > ema_f) if target_side is Side.BUY else (sig.price < ema_f)
                vol_ok = vol_ratio >= p.volume_multiplier

                if ctx is not None and ctx.mentor_message:
                    self._lbl_guidance.setText(ctx.mentor_message)
                else:
                    self._lbl_guidance.setText(
                        build_guidance_phrase(
                            trend_ok=trend_ok,
                            rsi_ok=rsi_ok,
                            price_ok=price_ok,
                            vol_ok=vol_ok,
                            stage=sig.stage,
                            side=target_side,
                        )
                    )
                self._pill_trend.set_label(default_labels[0])
                self._pill_rsi.set_label(default_labels[2])
                self._pill_price.set_label(default_labels[1])
                self._pill_vol.set_label(default_labels[3])
                self._pill_trend.set_state(
                    trend_ok,
                    f"EMA {p.ema_fast}: {format_price_label(ema_f)} | EMA {p.ema_slow}: {format_price_label(ema_s)}",
                )
                self._pill_rsi.set_state(
                    rsi_ok,
                    f"RSI ({p.rsi_period}) actual: {rsi:.1f} "
                    f"(compra {p.rsi_buy_min:.0f}–{p.rsi_buy_max:.0f}, venta {p.rsi_sell_min:.0f}–{p.rsi_sell_max:.0f})",
                )
                self._pill_price.set_state(
                    price_ok,
                    f"Precio: {format_price_label(sig.price)} vs EMA {p.ema_fast}: {format_price_label(ema_f)}",
                )
                self._pill_vol.set_state(
                    vol_ok,
                    f"Volumen actual: {vol_ratio:.2f}× (mínimo {p.volume_multiplier:.2f}×)",
                )

            if sl is not None and tp is not None and entry is not None and abs(entry - sl) > 0:
                rr = abs(tp - entry) / abs(entry - sl)
                self._lbl_levels_summary.setText(
                    f"SL {format_price_label(sl)}  ·  TP {format_price_label(tp)}  ·  1:{rr:.2f}"
                )
            elif sl is not None and tp is not None:
                self._lbl_levels_summary.setText(
                    f"SL {format_price_label(sl)} (BE)  ·  TP {format_price_label(tp)}"
                )
            else:
                self._lbl_levels_summary.setText("SL --  ·  TP --  ·  R:R --")
