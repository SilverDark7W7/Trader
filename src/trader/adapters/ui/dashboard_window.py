"""Ventana principal Dashboard En Vivo — diseño cognitivo despejado (Fase 1)."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.feeds.catalog import (
    AssetInfo,
    default_catalog,
    resolve_custom_symbol,
    search_assets,
)
from trader.adapters.ui.chart_widget import LiveChartWidget, format_price_label
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    APP_QSS,
    BORDER_SUBTLE,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    latency_color,
    signal_colors,
)
from trader.adapters.ui.view_model import AlertEntry, MarketViewModel
from trader.domain.models import LatencyStatus, MarketType, Side, SignalStage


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


class DashboardWindow(QMainWindow):
    """Panel principal minimalista con menú Herramientas, horas reales y 4 bloques claros."""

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

    def __init__(
        self,
        vm: MarketViewModel,
        watchlist: Sequence[str],
        timeframes: Sequence[str],
        journal_widget: QWidget | None = None,
        favorites: Sequence[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__()
        self._vm = vm
        self._timeframes = list(timeframes)
        self._catalog: list[AssetInfo] = default_catalog()
        self._favorites: list[tuple[str, str]] = (
            [(s.upper(), m.lower()) for s, m in favorites]
            if favorites
            else [(s.upper(), "forex" if len(s) == 6 and not s.endswith("USDT") else "crypto") for s in watchlist]
        )
        self._market_filter: MarketType | None = None
        self._displayed_assets: list[AssetInfo] = []
        self._active_market: MarketType = (
            MarketType.FOREX
            if any(s == vm.active_symbol and m == "forex" for s, m in self._favorites)
            else MarketType.CRYPTO
        )
        self._loading_symbol: str | None = None

        self.setWindowTitle("Trader — Copiloto de Estudio (Cripto & Forex)")
        self.resize(1320, 780)
        self.setStyleSheet(APP_QSS)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(10)

        outer.addWidget(self._build_top_bar())

        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._build_sidebar(), 0)

        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_live_page())
        self._pages.addWidget(self._build_alerts_page())
        self._pages.addWidget(
            self._build_placeholder_page(
                "Backtesting Histórico",
                "Ejecuta simulaciones reproducibles desde terminal: "
                "uv run trader backtest --symbol BTCUSDT --timeframe 15m --days 120 --compare",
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
        body.addWidget(self._pages, 1)
        outer.addLayout(body, 1)

        self._status_bar = self.statusBar()
        self._status_bar.showMessage(
            "Listo · Ctrl+K buscar par · Doble clic en gráfico para centrar"
        )

        shortcut_search = QShortcut(QKeySequence("Ctrl+K"), self)
        shortcut_search.activated.connect(self._focus_search)

        self._vm.state_changed.connect(self.refresh_state)
        self._vm.candles_changed.connect(self.refresh_chart)
        self._vm.alert_added.connect(self._prepend_alert)
        self._vm.ghost_mode_changed.connect(self._sync_ghost_action)
        self._vm.status_message.connect(self._status_bar.showMessage)

        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(250)
        self._clock_timer.timeout.connect(self._refresh_countdown)
        self._clock_timer.start()

        self._rebuild_asset_list()
        self.refresh_state()
        self.refresh_chart()

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("Panel")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(12)

        brand = QLabel("Trader")
        brand.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 17px; font-weight: 800;")
        layout.addWidget(brand)

        self._top_search = QLineEdit()
        self._top_search.setPlaceholderText("Buscar par (Ctrl+K): BTC, SOL, EURUSD, Oro...")
        self._top_search.setFixedWidth(300)
        self._top_search.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 6px 10px;"
        )
        self._top_search.textChanged.connect(self._on_search_text_changed)
        self._top_search.returnPressed.connect(self._on_search_enter)
        layout.addWidget(self._top_search)

        self._lbl_latency_bar = QLabel("● Conectando...")
        self._lbl_latency_bar.setStyleSheet(
            "padding: 4px 10px; border-radius: 8px; font-weight: 700;"
        )
        layout.addWidget(self._lbl_latency_bar)
        layout.addStretch(1)

        self._btn_paper = QPushButton("Paper: OFF")
        self._btn_paper.setCheckable(True)
        self._btn_paper.setToolTip("Practica señales en vivo con capital virtual sin arriesgar dinero real.")
        self._btn_paper.toggled.connect(self._on_paper_toggled)
        layout.addWidget(self._btn_paper)

        self._btn_overlay = QPushButton("Overlay")
        self._btn_overlay.setCheckable(True)
        self._btn_overlay.setChecked(True)
        self._btn_overlay.setToolTip("Muestra u oculta la ventana flotante compacta sobre tus gráficos.")
        self._btn_overlay.toggled.connect(self.request_toggle_overlay.emit)
        layout.addWidget(self._btn_overlay)

        # Menú compacto Herramientas ▾ (agrupa acciones secundarias para limpiar la barra)
        self._btn_tools = QPushButton("Herramientas ▾")
        self._tools_menu = QMenu(self)

        self._act_ghost = QAction("Modo Fantasma (Ctrl+Shift+G)", self)
        self._act_ghost.setCheckable(True)
        self._act_ghost.toggled.connect(self.request_toggle_ghost.emit)

        act_region = QAction("Seleccionar Región de Captura", self)
        act_region.triggered.connect(self.request_select_region.emit)

        act_capture = QAction("Capturar Pantalla (Ctrl+Shift+C)", self)
        act_capture.triggered.connect(self.request_capture.emit)

        self._act_sound = QAction("Alertas Sonoras", self)
        self._act_sound.setCheckable(True)
        self._act_sound.setChecked(True)
        self._act_sound.toggled.connect(self.request_toggle_sound.emit)

        self._tools_menu.addAction(self._act_ghost)
        self._tools_menu.addSeparator()
        self._tools_menu.addAction(act_region)
        self._tools_menu.addAction(act_capture)
        self._tools_menu.addSeparator()
        self._tools_menu.addAction(self._act_sound)
        self._btn_tools.setMenu(self._tools_menu)
        layout.addWidget(self._btn_tools)

        return bar

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("Panel")
        side.setFixedWidth(128)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(8, 10, 8, 10)
        layout.setSpacing(6)

        self._nav_buttons: list[QPushButton] = []
        for idx, name in enumerate(("En Vivo", "Alertas", "Backtest", "Diario")):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            btn.clicked.connect(lambda _checked, i=idx: self._select_page(i))
            layout.addWidget(btn)
            self._nav_buttons.append(btn)
        layout.addStretch(1)
        return side

    def _select_page(self, index: int) -> None:
        self._pages.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setChecked(i == index)

    def _build_alerts_page(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        hdr = QLabel("Historial de Alertas de la Sesión")
        hdr.setObjectName("Title")
        sub = QLabel("Aquí se registran todas las señales PREPARANDO y CONFIRMADAS sin distraer tu gráfico.")
        sub.setObjectName("Muted")
        lay.addWidget(hdr)
        lay.addWidget(sub)

        self._alerts_list = QListWidget()
        lay.addWidget(self._alerts_list, 1)
        return panel

    def _build_live_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # ZONA 1 (Izquierda — ELEGIR)
        watch_panel = QFrame()
        watch_panel.setObjectName("Panel")
        watch_panel.setFixedWidth(220)
        w_lay = QVBoxLayout(watch_panel)
        w_lay.setContentsMargins(10, 10, 10, 10)
        w_lay.setSpacing(8)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(4)
        self._btn_f_all = QPushButton("Todos")
        self._btn_f_crypto = QPushButton("Cripto")
        self._btn_f_forex = QPushButton("Forex")
        for btn, filt in (
            (self._btn_f_all, None),
            (self._btn_f_crypto, MarketType.CRYPTO),
            (self._btn_f_forex, MarketType.FOREX),
        ):
            btn.setCheckable(True)
            btn.setChecked(filt is None)
            btn.clicked.connect(lambda _c, f=filt: self._set_market_filter(f))
            filter_row.addWidget(btn)
        w_lay.addLayout(filter_row)

        tf_row = QHBoxLayout()
        tf_row.addWidget(QLabel("Velas:"))
        self._cmb_tf = QComboBox()
        self._cmb_tf.addItems(self._timeframes)
        self._cmb_tf.setCurrentText(self._vm.active_timeframe)
        self._cmb_tf.currentTextChanged.connect(self._on_tf_changed)
        tf_row.addWidget(self._cmb_tf, 1)
        w_lay.addLayout(tf_row)

        self._watchlist_widget = QListWidget()
        self._watchlist_widget.itemClicked.connect(self._on_asset_item_clicked)
        w_lay.addWidget(self._watchlist_widget, 1)

        self._lbl_catalog_hint = QLabel("Busca arriba y pulsa Enter.")
        self._lbl_catalog_hint.setObjectName("Muted")
        self._lbl_catalog_hint.setWordWrap(True)
        w_lay.addWidget(self._lbl_catalog_hint)
        layout.addWidget(watch_panel, 0)

        # ZONA 2 (Centro — MIRAR)
        chart_panel = QFrame()
        chart_panel.setObjectName("Panel")
        c_lay = QVBoxLayout(chart_panel)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(6)

        chart_hdr = QHBoxLayout()
        self._lbl_chart_title = QLabel(f"{self._vm.active_symbol} · {self._vm.active_timeframe}")
        self._lbl_chart_title.setObjectName("Title")
        chart_hdr.addWidget(self._lbl_chart_title)

        self._btn_fav = QPushButton("☆")
        self._btn_fav.setCheckable(True)
        self._btn_fav.setFixedWidth(36)
        self._btn_fav.setToolTip("Fijar o quitar de favoritos.")
        self._btn_fav.clicked.connect(self._on_fav_clicked)
        chart_hdr.addWidget(self._btn_fav)

        self._lbl_loading = QLabel("")
        self._lbl_loading.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 12px; font-weight: 700;")
        chart_hdr.addWidget(self._lbl_loading)
        chart_hdr.addStretch(1)

        lbl_ema20 = QLabel("— EMA 20")
        lbl_ema20.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 11px; font-weight: 700;")
        lbl_ema20.setToolTip("Media móvil rápida de 20 velas.")
        lbl_ema50 = QLabel("— EMA 50")
        lbl_ema50.setStyleSheet(f"color: {COLOR_AMBER}; font-size: 11px; font-weight: 700;")
        lbl_ema50.setToolTip("Media móvil lenta de 50 velas.")
        chart_hdr.addWidget(lbl_ema20)
        chart_hdr.addWidget(lbl_ema50)

        btn_center = QPushButton("Centrar")
        btn_center.setToolTip("Re-enfocar velas (o doble clic en el gráfico).")
        btn_center.clicked.connect(lambda: self._chart.fit_to_candles())
        chart_hdr.addWidget(btn_center)
        c_lay.addLayout(chart_hdr)

        self._chart = LiveChartWidget()
        c_lay.addWidget(self._chart, 1)
        layout.addWidget(chart_panel, 1)

        # ZONA 3 (Derecha — DECIDIR: 4 bloques limpios y aireados)
        insp = QFrame()
        insp.setObjectName("Panel")
        insp.setFixedWidth(290)
        i_lay = QVBoxLayout(insp)
        i_lay.setContentsMargins(14, 14, 14, 14)
        i_lay.setSpacing(14)

        # Bloque 1: Semáforo principal grande
        self._action_card = QFrame()
        ac_lay = QVBoxLayout(self._action_card)
        ac_lay.setContentsMargins(12, 16, 12, 16)
        ac_lay.setSpacing(4)
        self._lbl_action_title = QLabel("ESPERA")
        self._lbl_action_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_action_title.setStyleSheet("font-size: 22px; font-weight: 900; background: transparent;")
        self._lbl_action_sub = QLabel("0 de 4 condiciones")
        self._lbl_action_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_action_sub.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; background: transparent;")
        ac_lay.addWidget(self._lbl_action_title)
        ac_lay.addWidget(self._lbl_action_sub)
        i_lay.addWidget(self._action_card)

        # Bloque 2: 1 frase simple en lenguaje humano + barra limpia
        self._lbl_guidance = QLabel("Observando el mercado hasta que haya una oportunidad clara.")
        self._lbl_guidance.setWordWrap(True)
        self._lbl_guidance.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_guidance.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: 13px; font-weight: 600; padding: 2px 4px;"
        )
        i_lay.addWidget(self._lbl_guidance)

        self._confl_bar = QProgressBar()
        self._confl_bar.setRange(0, 4)
        self._confl_bar.setValue(0)
        self._confl_bar.setTextVisible(False)
        self._confl_bar.setFixedHeight(8)
        i_lay.addWidget(self._confl_bar)

        # Bloque 3: 4 píldoras simples (números técnicos solo en tooltip)
        pills_grid = QGridLayout()
        pills_grid.setSpacing(8)
        self._pill_trend = self._make_rule_pill("○ Tendencia")
        self._pill_rsi = self._make_rule_pill("○ Fuerza")
        self._pill_price = self._make_rule_pill("○ Precio")
        self._pill_vol = self._make_rule_pill("○ Volumen")
        pills_grid.addWidget(self._pill_trend, 0, 0)
        pills_grid.addWidget(self._pill_rsi, 0, 1)
        pills_grid.addWidget(self._pill_price, 1, 0)
        pills_grid.addWidget(self._pill_vol, 1, 1)
        i_lay.addLayout(pills_grid)

        # Bloque 4: Cuenta regresiva grande + niveles compactos + botones directos
        timer_card = QFrame()
        timer_card.setObjectName("Card")
        tc_lay = QVBoxLayout(timer_card)
        tc_lay.setContentsMargins(10, 10, 10, 10)
        tc_lay.setSpacing(6)

        lbl_cd_hdr = QLabel("CIERRE DE VELA")
        lbl_cd_hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_cd_hdr.setObjectName("Muted")
        self._lbl_countdown = QLabel("--:--")
        self._lbl_countdown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_countdown.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 24px; font-weight: 800;")
        self._lbl_levels_summary = QLabel("SL --  ·  TP --  ·  R:R --")
        self._lbl_levels_summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_levels_summary.setObjectName("Muted")
        tc_lay.addWidget(lbl_cd_hdr)
        tc_lay.addWidget(self._lbl_countdown)
        tc_lay.addWidget(self._lbl_levels_summary)
        i_lay.addWidget(timer_card)

        i_lay.addStretch(1)

        self._btn_quick_buy = QPushButton("▲ Registrar Compra")
        self._btn_quick_buy.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.22); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; padding: 10px; font-size: 13px; font-weight: 800;"
        )
        self._btn_quick_buy.setToolTip("Registra una compra en tu Diario con captura automática Antes.")
        self._btn_quick_buy.clicked.connect(lambda: self.request_quick_trade.emit("buy"))

        self._btn_quick_sell = QPushButton("▼ Registrar Venta")
        self._btn_quick_sell.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.22); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; padding: 10px; font-size: 13px; font-weight: 800;"
        )
        self._btn_quick_sell.setToolTip("Registra una venta en tu Diario con captura automática Antes.")
        self._btn_quick_sell.clicked.connect(lambda: self.request_quick_trade.emit("sell"))

        i_lay.addWidget(self._btn_quick_buy)
        i_lay.addWidget(self._btn_quick_sell)
        layout.addWidget(insp, 0)

        return page

    @staticmethod
    def _make_rule_pill(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(
            f"background-color: #192231; color: {TEXT_MUTED}; border: 1px solid {BORDER_SUBTLE}; "
            "border-radius: 8px; padding: 8px 6px; font-size: 12px; font-weight: 600;"
        )
        return lbl

    @staticmethod
    def _set_rule_pill(label: QLabel, passed: bool, name: str, tooltip: str) -> None:
        mark = "✓" if passed else "○"
        label.setText(f"{mark} {name}")
        label.setToolTip(tooltip)
        if passed:
            label.setStyleSheet(
                f"background-color: rgba(16, 185, 129, 0.18); color: {COLOR_GREEN}; "
                f"border: 1px solid {COLOR_GREEN}; border-radius: 8px; "
                "padding: 8px 6px; font-size: 12px; font-weight: 800;"
            )
        else:
            label.setStyleSheet(
                f"background-color: #192231; color: {TEXT_MUTED}; border: 1px solid {BORDER_SUBTLE}; "
                "border-radius: 8px; padding: 8px 6px; font-size: 12px; font-weight: 600;"
            )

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

    # --- Catálogo dinámico y favoritos ---

    def set_catalog(self, assets: Sequence[AssetInfo]) -> None:
        self._catalog = list(assets)
        self._lbl_catalog_hint.setText(f"{len(self._catalog)} pares disponibles (Cripto + Forex).")
        self._rebuild_asset_list()

    def set_favorites(self, favorites: Sequence[tuple[str, str]]) -> None:
        self._favorites = [(s.upper(), m.lower()) for s, m in favorites]
        self._rebuild_asset_list()
        self._update_fav_button()

    def _is_favorite(self, symbol: str) -> bool:
        sym = symbol.upper()
        return any(s == sym for s, _ in self._favorites)

    def _update_fav_button(self) -> None:
        is_fav = self._is_favorite(self._vm.active_symbol)
        self._btn_fav.blockSignals(True)
        self._btn_fav.setChecked(is_fav)
        self._btn_fav.setText("★" if is_fav else "☆")
        self._btn_fav.blockSignals(False)

    def _focus_search(self) -> None:
        self._select_page(0)
        self._top_search.setFocus()
        self._top_search.selectAll()

    def _set_market_filter(self, filt: MarketType | None) -> None:
        self._market_filter = filt
        self._btn_f_all.setChecked(filt is None)
        self._btn_f_crypto.setChecked(filt is MarketType.CRYPTO)
        self._btn_f_forex.setChecked(filt is MarketType.FOREX)
        self._rebuild_asset_list()

    def _on_search_text_changed(self, _text: str) -> None:
        self._rebuild_asset_list()

    def _on_search_enter(self) -> None:
        raw = self._top_search.text().strip()
        if not raw:
            return
        if self._displayed_assets:
            chosen = self._displayed_assets[0]
        else:
            chosen = resolve_custom_symbol(raw, self._catalog, preferred_market=self._market_filter)
        if chosen is not None:
            self._activate_asset(chosen)
            self._top_search.clear()

    def _on_asset_item_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, AssetInfo):
            self._activate_asset(data)

    def _activate_asset(self, asset: AssetInfo) -> None:
        self._active_market = asset.market
        self._loading_symbol = asset.symbol
        self._lbl_loading.setText(f"Cargando {asset.symbol}...")
        self._chart.reset_series_focus()
        self.request_switch_market.emit(asset.market.value, asset.symbol)
        self._update_fav_button()

    def _on_fav_clicked(self) -> None:
        self.request_toggle_favorite.emit(self._active_market.value, self._vm.active_symbol)

    def _rebuild_asset_list(self) -> None:
        query = self._top_search.text().strip()
        matches = search_assets(self._catalog, query, market_filter=self._market_filter, limit=45)

        if not query:
            by_sym = {a.symbol: a for a in self._catalog}
            ordered: list[AssetInfo] = []
            seen: set[str] = set()
            for sym, mkt in self._favorites:
                info = by_sym.get(sym) or AssetInfo(sym, MarketType(mkt), sym)
                if self._market_filter is not None and info.market is not self._market_filter:
                    continue
                ordered.append(info)
                seen.add(sym)
            for asset in matches:
                if asset.symbol not in seen:
                    ordered.append(asset)
                    seen.add(asset.symbol)
            self._displayed_assets = ordered[:45]
        else:
            self._displayed_assets = matches

        self._watchlist_widget.clear()
        for asset in self._displayed_assets:
            star = "★ " if self._is_favorite(asset.symbol) else ""
            price = self._vm.watchlist_prices.get(asset.symbol)
            p_txt = f" · {format_price_label(price)}" if price is not None else ""
            item = QListWidgetItem(f"{star}{asset.symbol}{p_txt}\n{asset.display_name}")
            item.setData(Qt.ItemDataRole.UserRole, asset)
            self._watchlist_widget.addItem(item)

    # --- Eventos y refresco ---

    def _on_paper_toggled(self, checked: bool) -> None:
        self._btn_paper.setText("Paper: ON" if checked else "Paper: OFF")
        self.request_toggle_paper.emit(checked)

    def set_paper_status(self, enabled: bool, balance: float) -> None:
        self._btn_paper.blockSignals(True)
        self._btn_paper.setChecked(enabled)
        self._btn_paper.setText(f"Paper: ${balance:,.0f}" if enabled else "Paper: OFF")
        self._btn_paper.blockSignals(False)

    def _on_tf_changed(self, tf: str) -> None:
        self._chart.reset_series_focus()
        self._vm.set_active(self._vm.active_symbol, tf)
        self.request_change_timeframe.emit(tf)

    def _sync_ghost_action(self, enabled: bool) -> None:
        self._act_ghost.blockSignals(True)
        self._act_ghost.setChecked(enabled)
        self._act_ghost.blockSignals(False)

    def _refresh_countdown(self) -> None:
        self._lbl_countdown.setText(self._vm.countdown_text())

    def _prepend_alert(self, entry: AlertEntry) -> None:
        item = QListWidgetItem(f"{entry.time_str} · {entry.symbol} {entry.timeframe} — {entry.label} ({entry.detail})")
        self._alerts_list.insertItem(0, item)
        while self._alerts_list.count() > 50:
            self._alerts_list.takeItem(self._alerts_list.count() - 1)

    def refresh_chart(self) -> None:
        candles = self._vm.active_candles()
        if candles and self._loading_symbol == self._vm.active_symbol:
            self._loading_symbol = None
            self._lbl_loading.setText("")
        ema_f, ema_s = self._vm.active_emas()
        markers = self._vm.active_markers()
        entry, sl, tp = self._vm.active_price_levels()
        self._chart.set_price_levels(entry, sl, tp)
        self._chart.update_chart(candles, ema_f, ema_s, markers)

    def refresh_state(self) -> None:
        self._lbl_chart_title.setText(f"{self._vm.active_symbol} · {self._vm.active_timeframe}")
        self._update_fav_button()
        self._refresh_countdown()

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

        # Actualizar líneas SL/TP en el gráfico
        entry, sl, tp = self._vm.active_price_levels()
        self._chart.set_price_levels(entry, sl, tp)

        # Panel derecho minimalista
        sig = self._vm.signal
        if sig is None:
            border_c, bg_c = signal_colors(SignalStage.NEUTRAL, None)
            self._action_card.setStyleSheet(
                f"background-color: {bg_c}; border: 2px solid {border_c}; border-radius: 10px;"
            )
            self._lbl_action_title.setText("ESPERA")
            self._lbl_action_title.setStyleSheet(
                f"color: {border_c}; font-size: 22px; font-weight: 900; background: transparent;"
            )
            self._lbl_action_sub.setText("0 de 4 condiciones")
            self._lbl_guidance.setText("Observando el mercado hasta que haya una oportunidad clara.")
            self._confl_bar.setValue(0)
            self._set_rule_pill(self._pill_trend, False, "Tendencia", "Esperando velas...")
            self._set_rule_pill(self._pill_rsi, False, "Fuerza", "Esperando velas...")
            self._set_rule_pill(self._pill_price, False, "Precio", "Esperando velas...")
            self._set_rule_pill(self._pill_vol, False, "Volumen", "Esperando velas...")
            self._lbl_levels_summary.setText("SL --  ·  TP --  ·  R:R --")
        else:
            border_c, bg_c = signal_colors(sig.stage, sig.side)
            self._action_card.setStyleSheet(
                f"background-color: {bg_c}; border: 2px solid {border_c}; border-radius: 10px;"
            )
            self._lbl_action_title.setStyleSheet(
                f"color: {border_c}; font-size: 22px; font-weight: 900; background: transparent;"
            )
            if sig.stage is SignalStage.CONFIRMED and sig.side is Side.BUY:
                self._lbl_action_title.setText("▲ COMPRAR AHORA")
                self._lbl_action_sub.setText(f"Confirmada · {sig.confluences}/{sig.max_confluences}")
            elif sig.stage is SignalStage.CONFIRMED and sig.side is Side.SELL:
                self._lbl_action_title.setText("▼ VENDER AHORA")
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

            ind = sig.indicators
            ema_f = ind.get("ema_fast", 0.0)
            ema_s = ind.get("ema_slow", 0.0)
            rsi = ind.get("rsi", 0.0)
            vol_ratio = ind.get("volume_ratio", 0.0)
            buy_s = int(ind.get("buy_score", 0))
            sell_s = int(ind.get("sell_score", 0))
            target_side = sig.side or (Side.BUY if buy_s >= sell_s else Side.SELL)

            trend_ok = (ema_f > ema_s) if target_side is Side.BUY else (ema_f < ema_s)
            rsi_ok = (50.0 <= rsi < 70.0) if target_side is Side.BUY else (30.0 < rsi <= 50.0)
            price_ok = (sig.price > ema_f) if target_side is Side.BUY else (sig.price < ema_f)
            vol_ok = vol_ratio >= 1.5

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
            self._set_rule_pill(
                self._pill_trend,
                trend_ok,
                "Tendencia",
                f"EMA 20: {format_price_label(ema_f)} | EMA 50: {format_price_label(ema_s)}",
            )
            self._set_rule_pill(
                self._pill_rsi,
                rsi_ok,
                "Fuerza",
                f"RSI actual: {rsi:.1f} (compra 50–70, venta 30–50)",
            )
            self._set_rule_pill(
                self._pill_price,
                price_ok,
                "Precio",
                f"Precio: {format_price_label(sig.price)} vs EMA 20: {format_price_label(ema_f)}",
            )
            self._set_rule_pill(
                self._pill_vol,
                vol_ok,
                "Volumen",
                f"Volumen actual: {vol_ratio:.2f}× (mínimo 1.50×)",
            )

            if sl is not None and tp is not None and entry is not None and abs(entry - sl) > 0:
                rr = abs(tp - entry) / abs(entry - sl)
                self._lbl_levels_summary.setText(
                    f"SL {format_price_label(sl)}  ·  TP {format_price_label(tp)}  ·  1:{rr:.1f}"
                )
            else:
                self._lbl_levels_summary.setText("SL --  ·  TP --  ·  R:R --")
