"""Ventana principal Dashboard En Vivo con buscador dinámico y diseño cognitivo."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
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
from trader.adapters.ui.chart_widget import LiveChartWidget
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    APP_QSS,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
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
    """Genera una frase clara en español explicando qué falta o qué hacer."""
    side_txt = "compra" if side is Side.BUY else ("venta" if side is Side.SELL else "señal")
    if stage is SignalStage.CONFIRMED:
        return f"Señal de {side_txt} confirmada al cierre. Respeta tu Stop Loss."
    missing: list[str] = []
    if not trend_ok:
        missing.append("tendencia EMA")
    if not rsi_ok:
        missing.append("fuerza RSI")
    if not price_ok:
        missing.append("precio sobre/bajo EMA20")
    if not vol_ok:
        missing.append("volumen alto")
    if not missing:
        return f"Todas las reglas alineadas para {side_txt}: espera el cierre de vela."
    if len(missing) == 1:
        return f"Falta solo: {missing[0]} para confirmar {side_txt}."
    return "Faltan: " + ", ".join(missing) + "."


class DashboardWindow(QMainWindow):
    """Panel principal multiplataforma de Trader con buscador dinámico y UX cognitiva."""

    request_toggle_overlay = Signal(bool)
    request_toggle_ghost = Signal(bool)
    request_select_region = Signal()
    request_capture = Signal()
    request_toggle_sound = Signal(bool)
    request_change_timeframe = Signal(str)
    request_switch_market = Signal(str, str)
    request_toggle_paper = Signal(bool)
    request_toggle_favorite = Signal(str, str)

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

        self.setWindowTitle("Trader — Asistente de Estudio (Cripto & Forex)")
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
            "Listo · Ctrl+K buscar par · Doble clic en gráfico para centrar · Ctrl+Shift+C capturar"
        )

        # Atajo Ctrl+K para ir directo al buscador
        shortcut_search = QShortcut(QKeySequence("Ctrl+K"), self)
        shortcut_search.activated.connect(self._focus_search)

        self._vm.state_changed.connect(self.refresh_state)
        self._vm.candles_changed.connect(self.refresh_chart)
        self._vm.alert_added.connect(self._prepend_alert)
        self._vm.ghost_mode_changed.connect(self._sync_ghost_button)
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
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        brand = QLabel("Trader")
        brand.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 17px; font-weight: 800;")
        layout.addWidget(brand)

        # Buscador rápido Ctrl+K
        self._top_search = QLineEdit()
        self._top_search.setPlaceholderText("Buscar par (Ctrl+K): SOL, XRP, EURUSD, Oro...")
        self._top_search.setFixedWidth(285)
        self._top_search.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 5px 10px;"
        )
        self._top_search.textChanged.connect(self._on_search_text_changed)
        self._top_search.returnPressed.connect(self._on_search_enter)
        layout.addWidget(self._top_search)

        # Semáforo humano de conexión (tooltip tiene el desglose técnico)
        self._lbl_latency_bar = QLabel("● Conexión: Conectando...")
        self._lbl_latency_bar.setStyleSheet(
            "padding: 4px 10px; border-radius: 8px; font-weight: 700;"
        )
        layout.addWidget(self._lbl_latency_bar)
        layout.addStretch(1)

        self._btn_paper = QPushButton("Paper: OFF")
        self._btn_paper.setCheckable(True)
        self._btn_paper.setToolTip(
            "Modo simulación (Paper Trading): practica señales en vivo con dinero virtual sin arriesgar capital real."
        )
        self._btn_paper.toggled.connect(self._on_paper_toggled)

        self._btn_overlay = QPushButton("Overlay")
        self._btn_overlay.setCheckable(True)
        self._btn_overlay.setChecked(True)
        self._btn_overlay.setToolTip("Muestra u oculta la ventana flotante compacta sobre tus gráficos.")
        self._btn_overlay.toggled.connect(self.request_toggle_overlay.emit)

        self._btn_ghost = QPushButton("Fantasma")
        self._btn_ghost.setCheckable(True)
        self._btn_ghost.setToolTip(
            "Modo Fantasma (Ctrl+Shift+G): tus clics atraviesan el overlay para dibujar en el gráfico de atrás."
        )
        self._btn_ghost.toggled.connect(self.request_toggle_ghost.emit)

        btn_region = QPushButton("Región")
        btn_region.setToolTip("Dibuja un recuadro sobre la zona de velas que quieres capturar.")
        btn_region.clicked.connect(self.request_select_region.emit)

        btn_capture = QPushButton("Capturar")
        btn_capture.setToolTip("Guarda una foto instantánea de la región seleccionada (Ctrl+Shift+C).")
        btn_capture.clicked.connect(self.request_capture.emit)

        self._btn_sound = QPushButton("Sonido ON")
        self._btn_sound.setCheckable(True)
        self._btn_sound.setChecked(True)
        self._btn_sound.setToolTip("Activa o silencia las alertas sonoras de compra, venta y conexión.")
        self._btn_sound.toggled.connect(self._on_sound_toggled)

        for btn in (self._btn_paper, self._btn_overlay, self._btn_ghost, btn_region, btn_capture, self._btn_sound):
            layout.addWidget(btn)
        return bar

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("Panel")
        side.setFixedWidth(135)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(8, 10, 8, 10)
        layout.setSpacing(6)

        self._nav_buttons: list[QPushButton] = []
        for idx, name in enumerate(("En Vivo", "Backtest", "Diario")):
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

    def _build_live_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # ZONA 1 (Izquierda — ELEGIR): Buscador + Filtros + Lista dinámica
        watch_panel = QFrame()
        watch_panel.setObjectName("Panel")
        watch_panel.setFixedWidth(235)
        w_lay = QVBoxLayout(watch_panel)
        w_lay.setContentsMargins(10, 10, 10, 10)
        w_lay.setSpacing(8)

        lbl_w = QLabel("1. ELEGIR MERCADO")
        lbl_w.setObjectName("Muted")
        w_lay.addWidget(lbl_w)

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
        tf_lbl = QLabel("Velas:")
        tf_lbl.setToolTip("Duración de cada vela en el gráfico (1m, 5m, 15m).")
        tf_row.addWidget(tf_lbl)
        self._cmb_tf = QComboBox()
        self._cmb_tf.addItems(self._timeframes)
        self._cmb_tf.setCurrentText(self._vm.active_timeframe)
        self._cmb_tf.currentTextChanged.connect(self._on_tf_changed)
        tf_row.addWidget(self._cmb_tf, 1)
        w_lay.addLayout(tf_row)

        self._watchlist_widget = QListWidget()
        self._watchlist_widget.itemClicked.connect(self._on_asset_item_clicked)
        w_lay.addWidget(self._watchlist_widget, 1)

        self._lbl_catalog_hint = QLabel("Escribe arriba y pulsa Enter para abrir cualquier par.")
        self._lbl_catalog_hint.setObjectName("Muted")
        self._lbl_catalog_hint.setWordWrap(True)
        w_lay.addWidget(self._lbl_catalog_hint)
        layout.addWidget(watch_panel, 0)

        # ZONA 2 (Centro — MIRAR): Gráfico + Leyenda EMA + Favorito + Centrar
        chart_panel = QFrame()
        chart_panel.setObjectName("Panel")
        c_lay = QVBoxLayout(chart_panel)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(6)

        chart_hdr = QHBoxLayout()
        self._lbl_chart_title = QLabel(f"{self._vm.active_symbol} · {self._vm.active_timeframe}")
        self._lbl_chart_title.setObjectName("Title")
        chart_hdr.addWidget(self._lbl_chart_title)

        self._btn_fav = QPushButton("☆ Favorito")
        self._btn_fav.setCheckable(True)
        self._btn_fav.setToolTip("Fija o quita este par de tu lista rápida de favoritos.")
        self._btn_fav.clicked.connect(self._on_fav_clicked)
        chart_hdr.addWidget(self._btn_fav)

        self._lbl_loading = QLabel("")
        self._lbl_loading.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 12px; font-weight: 700;")
        chart_hdr.addWidget(self._lbl_loading)
        chart_hdr.addStretch(1)

        lbl_ema20 = QLabel("— EMA 20")
        lbl_ema20.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 11px; font-weight: 700;")
        lbl_ema20.setToolTip("Media móvil rápida de 20 velas (dirección inmediata del precio).")
        lbl_ema50 = QLabel("— EMA 50")
        lbl_ema50.setStyleSheet(f"color: {COLOR_AMBER}; font-size: 11px; font-weight: 700;")
        lbl_ema50.setToolTip("Media móvil lenta de 50 velas (tendencia principal).")
        chart_hdr.addWidget(lbl_ema20)
        chart_hdr.addWidget(lbl_ema50)

        btn_center = QPushButton("Centrar")
        btn_center.setToolTip("Re-enfocar en las últimas velas (o haz doble clic en el gráfico).")
        btn_center.clicked.connect(lambda: self._chart.fit_to_candles())
        chart_hdr.addWidget(btn_center)
        c_lay.addLayout(chart_hdr)

        self._chart = LiveChartWidget()
        c_lay.addWidget(self._chart, 1)
        layout.addWidget(chart_panel, 1)

        # ZONA 3 (Derecha — DECIDIR): Acción principal + Qué falta + 4 reglas + Niveles R:R
        insp = QFrame()
        insp.setObjectName("Panel")
        insp.setFixedWidth(315)
        i_lay = QVBoxLayout(insp)
        i_lay.setContentsMargins(10, 10, 10, 10)
        i_lay.setSpacing(8)

        lbl_dec = QLabel("3. DECISIÓN EN VIVO")
        lbl_dec.setObjectName("Muted")
        i_lay.addWidget(lbl_dec)

        self._action_card = QFrame()
        ac_lay = QVBoxLayout(self._action_card)
        ac_lay.setContentsMargins(10, 10, 10, 10)
        ac_lay.setSpacing(2)
        self._lbl_action_title = QLabel("ESPERAR")
        self._lbl_action_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_action_title.setStyleSheet("font-size: 20px; font-weight: 900; background: transparent;")
        self._lbl_action_sub = QLabel("Sin señal clara todavía · 0/4")
        self._lbl_action_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_action_sub.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; background: transparent;")
        ac_lay.addWidget(self._lbl_action_title)
        ac_lay.addWidget(self._lbl_action_sub)
        i_lay.addWidget(self._action_card)

        self._lbl_guidance = QLabel("Observando el mercado hasta que se alineen las reglas.")
        self._lbl_guidance.setWordWrap(True)
        self._lbl_guidance.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-size: 12px; font-weight: 600; padding: 2px 4px;"
        )
        i_lay.addWidget(self._lbl_guidance)

        self._confl_bar = QProgressBar()
        self._confl_bar.setRange(0, 4)
        self._confl_bar.setValue(0)
        self._confl_bar.setTextVisible(False)
        self._confl_bar.setFixedHeight(8)
        i_lay.addWidget(self._confl_bar)

        chk_card = QFrame()
        chk_card.setObjectName("Card")
        chk_lay = QVBoxLayout(chk_card)
        chk_lay.setContentsMargins(10, 8, 10, 8)
        chk_lay.setSpacing(4)
        lbl_chk_hdr = QLabel("POR QUÉ (4 REGLAS)")
        lbl_chk_hdr.setObjectName("Muted")
        chk_lay.addWidget(lbl_chk_hdr)

        self._lbl_rule_trend = QLabel("○ Tendencia (EMA 20/50): esperando...")
        self._lbl_rule_trend.setToolTip("Compara EMA 20 vs EMA 50 para confirmar la dirección de la tendencia.")
        self._lbl_rule_rsi = QLabel("○ Fuerza (RSI): --")
        self._lbl_rule_rsi.setToolTip("RSI mide la fuerza sin agotamiento: 50–70 favorece compra, 30–50 favorece venta.")
        self._lbl_rule_price = QLabel("○ Precio vs EMA 20: --")
        self._lbl_rule_price.setToolTip("Confirma que el precio acompaña la tendencia por arriba o debajo de EMA 20.")
        self._lbl_rule_vol = QLabel("○ Volumen: --")
        self._lbl_rule_vol.setToolTip("Confirma interés real cuando el volumen supera 1.5× su promedio reciente.")
        for lbl in (self._lbl_rule_trend, self._lbl_rule_rsi, self._lbl_rule_price, self._lbl_rule_vol):
            lbl.setStyleSheet("font-size: 12px;")
            chk_lay.addWidget(lbl)
        i_lay.addWidget(chk_card)

        lvl_card = QFrame()
        lvl_card.setObjectName("Card")
        lvl_lay = QVBoxLayout(lvl_card)
        lvl_lay.setContentsMargins(10, 8, 10, 8)
        lvl_lay.setSpacing(4)
        lvl_row = QHBoxLayout()
        self._lbl_entry = QLabel("Entrada\n--")
        self._lbl_sl = QLabel("Stop Loss\n--")
        self._lbl_tp = QLabel("Take Profit\n--")
        self._lbl_entry.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_sl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_tp.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_sl.setStyleSheet(f"color: {COLOR_RED}; font-weight: 700; font-size: 12px;")
        self._lbl_tp.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700; font-size: 12px;")
        self._lbl_entry.setStyleSheet("font-weight: 700; font-size: 12px;")
        for lbl in (self._lbl_entry, self._lbl_sl, self._lbl_tp):
            lvl_row.addWidget(lbl, 1)
        lvl_lay.addLayout(lvl_row)

        meta_row = QHBoxLayout()
        self._lbl_rr = QLabel("R:R --")
        self._lbl_rr.setObjectName("Muted")
        self._lbl_rr.setToolTip("Relación Riesgo/Beneficio sugerida según ATR.")
        self._lbl_countdown = QLabel("Cierre vela: --:--")
        self._lbl_countdown.setObjectName("Muted")
        meta_row.addWidget(self._lbl_rr)
        meta_row.addStretch(1)
        meta_row.addWidget(self._lbl_countdown)
        lvl_lay.addLayout(meta_row)
        i_lay.addWidget(lvl_card)

        self._lbl_region = QLabel("Región captura: sin seleccionar")
        self._lbl_region.setObjectName("Muted")
        self._lbl_region.setWordWrap(True)
        i_lay.addWidget(self._lbl_region)

        lbl_alerts = QLabel("ALERTAS RECIENTES")
        lbl_alerts.setObjectName("Muted")
        i_lay.addWidget(lbl_alerts)

        self._alerts_list = QListWidget()
        i_lay.addWidget(self._alerts_list, 1)
        layout.addWidget(insp, 0)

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

    # --- Gestión del catálogo dinámico y favoritos ---

    def set_catalog(self, assets: Sequence[AssetInfo]) -> None:
        self._catalog = list(assets)
        self._lbl_catalog_hint.setText(f"Catálogo listo: {len(self._catalog)} pares disponibles (Cripto + Forex).")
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
        self._btn_fav.setText("★ Favorito" if is_fav else "☆ Favorito")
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
        self._lbl_loading.setText(f"Cargando velas de {asset.symbol}...")
        self._chart.reset_series_focus()
        self.request_switch_market.emit(asset.market.value, asset.symbol)
        self._update_fav_button()

    def _on_fav_clicked(self) -> None:
        self.request_toggle_favorite.emit(self._active_market.value, self._vm.active_symbol)

    def _rebuild_asset_list(self) -> None:
        query = self._top_search.text().strip()
        matches = search_assets(self._catalog, query, market_filter=self._market_filter, limit=45)

        if not query:
            # Mostrar favoritos primero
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
            tag = "Cripto" if asset.market is MarketType.CRYPTO else "Forex"
            price = self._vm.watchlist_prices.get(asset.symbol)
            p_txt = f"  {price:,.4f}" if (price is not None and price < 10) else (f"  {price:,.2f}" if price is not None else "")
            stage_info = self._vm.watchlist_stages.get(asset.symbol)
            stage_badge = ""
            if stage_info is not None and stage_info[0] is not SignalStage.NEUTRAL:
                stage_badge = f" · {stage_info[0].value.upper()}"
            item = QListWidgetItem(f"{star}{asset.symbol}{p_txt}\n{asset.display_name} ({tag}){stage_badge}")
            item.setData(Qt.ItemDataRole.UserRole, asset)
            self._watchlist_widget.addItem(item)

    # --- Eventos y refresco ---

    def _on_sound_toggled(self, checked: bool) -> None:
        self._btn_sound.setText("Sonido ON" if checked else "Sonido OFF")
        self.request_toggle_sound.emit(checked)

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

    def _sync_ghost_button(self, enabled: bool) -> None:
        self._btn_ghost.blockSignals(True)
        self._btn_ghost.setChecked(enabled)
        self._btn_ghost.blockSignals(False)

    @staticmethod
    def _set_rule_label(label: QLabel, passed: bool, text: str) -> None:
        mark = "✓" if passed else "○"
        color = COLOR_GREEN if passed else TEXT_MUTED
        label.setText(f"{mark} {text}")
        label.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: {'700' if passed else '400'};")

    def _refresh_countdown(self) -> None:
        self._lbl_countdown.setText(f"Cierre vela: {self._vm.countdown_text()}")

    def _prepend_alert(self, entry: AlertEntry) -> None:
        item = QListWidgetItem(f"{entry.time_str} · {entry.symbol} {entry.timeframe}\n{entry.label} — {entry.detail}")
        self._alerts_list.insertItem(0, item)
        while self._alerts_list.count() > 40:
            self._alerts_list.takeItem(self._alerts_list.count() - 1)

    def refresh_chart(self) -> None:
        candles = self._vm.active_candles()
        if candles and self._loading_symbol == self._vm.active_symbol:
            self._loading_symbol = None
            self._lbl_loading.setText("")
        ema_f, ema_s = self._vm.active_emas()
        markers = self._vm.active_markers()
        self._chart.update_chart(candles, ema_f, ema_s, markers)

    def refresh_state(self) -> None:
        self._lbl_chart_title.setText(f"{self._vm.active_symbol} · {self._vm.active_timeframe}")
        self._update_fav_button()
        self._refresh_countdown()

        status_txt = self._vm.feed_status.value.upper()
        lat = self._vm.latency
        lcolor = latency_color(lat.status)

        if status_txt == "DISCONNECTED":
            pill_text = "● Conexión: Desconectado"
            lcolor = COLOR_RED
            if self._vm.feed_detail:
                self._status_bar.showMessage(f"Error de conexión: {self._vm.feed_detail}")
        elif status_txt == "CONNECTING":
            pill_text = "● Conexión: Conectando..."
            lcolor = COLOR_AMBER
        elif lat.stale_seconds > 0:
            pill_text = f"● Conexión: Congelada ({lat.stale_seconds:.1f}s) — No operar"
            lcolor = COLOR_RED
        elif lat.status is LatencyStatus.OK:
            pill_text = f"● Conexión: Rápida ({lat.total_ms:.0f} ms)"
        elif lat.status is LatencyStatus.WARN:
            pill_text = f"● Conexión: Algo lenta ({lat.total_ms:.0f} ms)"
        else:
            pill_text = f"● Conexión: Atrasada ({lat.total_ms:.0f} ms) — No operar"

        self._lbl_latency_bar.setText(pill_text)
        self._lbl_latency_bar.setToolTip(
            f"Estado feed: {status_txt}\n"
            f"Red / Internet: {lat.network_ms:.1f} ms\n"
            f"Procesamiento App: {lat.app_ms:.2f} ms\n"
            f"Desfase reloj: {lat.clock_offset_ms:+.1f} ms"
        )
        self._lbl_latency_bar.setStyleSheet(
            f"background-color: rgba(15, 23, 42, 220); color: {lcolor}; "
            f"border: 1px solid {lcolor}; border-radius: 8px; padding: 4px 10px; font-weight: 700;"
        )

        # Panel derecho: acción principal + frase guía + 4 reglas + niveles R:R
        sig = self._vm.signal
        if sig is None:
            border_c, bg_c = signal_colors(SignalStage.NEUTRAL, None)
            self._action_card.setStyleSheet(
                f"background-color: {bg_c}; border: 2px solid {border_c}; border-radius: 10px;"
            )
            self._lbl_action_title.setText("ESPERAR")
            self._lbl_action_title.setStyleSheet(
                f"color: {border_c}; font-size: 20px; font-weight: 900; background: transparent;"
            )
            self._lbl_action_sub.setText("Sin señal clara todavía · 0/4")
            self._lbl_guidance.setText("Observando el mercado hasta que se alineen las reglas.")
            self._confl_bar.setValue(0)
            self._lbl_rule_trend.setText("○ Tendencia (EMA 20/50): esperando...")
            self._lbl_rule_rsi.setText("○ Fuerza (RSI): --")
            self._lbl_rule_price.setText("○ Precio vs EMA 20: --")
            self._lbl_rule_vol.setText("○ Volumen: --")
            self._lbl_entry.setText("Entrada\n--")
            self._lbl_sl.setText("Stop Loss\n--")
            self._lbl_tp.setText("Take Profit\n--")
            self._lbl_rr.setText("R:R --")
        else:
            border_c, bg_c = signal_colors(sig.stage, sig.side)
            self._action_card.setStyleSheet(
                f"background-color: {bg_c}; border: 2px solid {border_c}; border-radius: 10px;"
            )
            self._lbl_action_title.setStyleSheet(
                f"color: {border_c}; font-size: 20px; font-weight: 900; background: transparent;"
            )
            if sig.stage is SignalStage.CONFIRMED and sig.side is Side.BUY:
                self._lbl_action_title.setText("▲ COMPRAR")
                self._lbl_action_sub.setText(f"Confirmada {sig.confluences}/{sig.max_confluences} · vela cerrada")
            elif sig.stage is SignalStage.CONFIRMED and sig.side is Side.SELL:
                self._lbl_action_title.setText("▼ VENDER")
                self._lbl_action_sub.setText(f"Confirmada {sig.confluences}/{sig.max_confluences} · vela cerrada")
            elif sig.stage is SignalStage.PREPARING and sig.side is Side.BUY:
                self._lbl_action_title.setText("PREPARANDO COMPRA")
                self._lbl_action_sub.setText(
                    f"Casi listo ({sig.confluences}/{sig.max_confluences}) · espera cierre"
                )
            elif sig.stage is SignalStage.PREPARING and sig.side is Side.SELL:
                self._lbl_action_title.setText("PREPARANDO VENTA")
                self._lbl_action_sub.setText(
                    f"Casi listo ({sig.confluences}/{sig.max_confluences}) · espera cierre"
                )
            else:
                self._lbl_action_title.setText("ESPERAR")
                self._lbl_action_sub.setText(
                    f"Sin confluencia suficiente ({sig.confluences}/{sig.max_confluences})"
                )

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
            trend_txt = "Alcista (EMA20 > EMA50)" if ema_f >= ema_s else "Bajista (EMA20 < EMA50)"
            rsi_ok = (50.0 <= rsi < 70.0) if target_side is Side.BUY else (30.0 < rsi <= 50.0)
            price_ok = (sig.price > ema_f) if target_side is Side.BUY else (sig.price < ema_f)
            price_txt = "Arriba de EMA20" if sig.price >= ema_f else "Debajo de EMA20"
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
            self._set_rule_label(self._lbl_rule_trend, trend_ok, f"Tendencia: {trend_txt}")
            self._set_rule_label(self._lbl_rule_rsi, rsi_ok, f"Fuerza RSI: {rsi:.1f}")
            self._set_rule_label(self._lbl_rule_price, price_ok, f"Precio: {price_txt}")
            self._set_rule_label(self._lbl_rule_vol, vol_ok, f"Volumen: x{vol_ratio:.2f}")

            sl = ind.get("stop_suggest")
            tp = ind.get("target_suggest")
            fmt = ",.4f" if sig.price < 10 else ",.2f"
            self._lbl_entry.setText(f"Entrada\n{sig.price:{fmt}}")
            self._lbl_sl.setText(f"Stop Loss\n{sl:{fmt}}" if sl is not None else "Stop Loss\n--")
            self._lbl_tp.setText(f"Take Profit\n{tp:{fmt}}" if tp is not None else "Take Profit\n--")
            if sl is not None and tp is not None and abs(sig.price - sl) > 0:
                rr = abs(tp - sig.price) / abs(sig.price - sl)
                self._lbl_rr.setText(f"Riesgo/Beneficio: 1 : {rr:.1f}")
            else:
                self._lbl_rr.setText("R:R --")

        if self._vm.capture_region is not None:
            r = self._vm.capture_region
            extra = f" · última {self._vm.last_capture_ms:.1f} ms" if self._vm.last_capture_ms > 0 else ""
            self._lbl_region.setText(f"Región: {r.width}x{r.height} @ ({r.left},{r.top}){extra}")
