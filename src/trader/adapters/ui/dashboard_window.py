"""Ventana principal Dashboard En Vivo (Boceto 2) con PyQtGraph, semáforo y alertas."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.ui.chart_widget import LiveChartWidget
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    APP_QSS,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    latency_color,
    signal_colors,
)
from trader.adapters.ui.view_model import AlertEntry, MarketViewModel
from trader.domain.models import LatencyStatus, Side, SignalStage


class DashboardWindow(QMainWindow):
    """Panel principal multiplataforma de Trader (En Vivo + pestañas de estudio)."""

    request_toggle_overlay = Signal(bool)
    request_toggle_ghost = Signal(bool)
    request_select_region = Signal()
    request_capture = Signal()
    request_toggle_sound = Signal(bool)
    request_change_timeframe = Signal(str)
    request_switch_market = Signal(str, str)
    request_toggle_paper = Signal(bool)

    def __init__(
        self,
        vm: MarketViewModel,
        watchlist: Sequence[str],
        timeframes: Sequence[str],
        journal_widget: QWidget | None = None,
    ) -> None:
        super().__init__()
        self._vm = vm
        self._watchlist = [s.upper() for s in watchlist]
        self._timeframes = list(timeframes)

        self.setWindowTitle("Trader — Panel En Vivo (Cripto & Forex)")
        self.resize(1280, 760)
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
                "Ya disponible por CLI: uv run trader backtest --symbol BTCUSDT --timeframe 15m --days 120 --compare",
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
        self._status_bar.showMessage("Listo · Atajos: Ctrl+Shift+C (capturar), Ctrl+Shift+G (fantasma)")

        self._vm.state_changed.connect(self.refresh_state)
        self._vm.candles_changed.connect(self.refresh_chart)
        self._vm.alert_added.connect(self._prepend_alert)
        self._vm.ghost_mode_changed.connect(self._sync_ghost_button)
        self._vm.status_message.connect(self._status_bar.showMessage)

        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(250)
        self._clock_timer.timeout.connect(self._refresh_countdown)
        self._clock_timer.start()

        self.refresh_state()
        self.refresh_chart()

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("Panel")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)

        brand = QLabel("Trader")
        brand.setObjectName("Title")
        brand.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 17px; font-weight: 800;")
        layout.addWidget(brand)

        self._lbl_conn = QLabel("● CONECTANDO")
        self._lbl_conn.setStyleSheet("font-weight: 700; padding: 2px 8px;")
        layout.addWidget(self._lbl_conn)

        self._lbl_latency_bar = QLabel("Retraso: Red -- ms | App -- ms | Total -- ms")
        self._lbl_latency_bar.setStyleSheet(
            "padding: 4px 10px; border-radius: 8px; font-weight: 700;"
        )
        layout.addWidget(self._lbl_latency_bar)
        layout.addStretch(1)

        self._btn_overlay = QPushButton("Overlay")
        self._btn_overlay.setCheckable(True)
        self._btn_overlay.setChecked(True)
        self._btn_overlay.toggled.connect(self.request_toggle_overlay.emit)

        self._btn_ghost = QPushButton("Modo Fantasma")
        self._btn_ghost.setCheckable(True)
        self._btn_ghost.toggled.connect(self.request_toggle_ghost.emit)

        btn_region = QPushButton("Región")
        btn_region.clicked.connect(self.request_select_region.emit)

        btn_capture = QPushButton("Capturar")
        btn_capture.clicked.connect(self.request_capture.emit)

        self._btn_sound = QPushButton("Sonido ON")
        self._btn_sound.setCheckable(True)
        self._btn_sound.setChecked(True)
        self._btn_sound.toggled.connect(self._on_sound_toggled)

        self._cmb_market = QComboBox()
        self._cmb_market.addItem("Cripto · BTCUSDT", ("crypto", "BTCUSDT"))
        self._cmb_market.addItem("Forex · EURUSD", ("forex", "EURUSD"))
        self._cmb_market.currentIndexChanged.connect(self._on_market_changed)

        self._btn_paper = QPushButton("Paper: OFF")
        self._btn_paper.setCheckable(True)
        self._btn_paper.toggled.connect(self._on_paper_toggled)

        layout.addWidget(self._cmb_market)
        layout.addWidget(self._btn_paper)
        for btn in (self._btn_overlay, self._btn_ghost, btn_region, btn_capture, self._btn_sound):
            layout.addWidget(btn)
        return bar

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("Panel")
        side.setFixedWidth(145)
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

        # Panel watchlist
        watch_panel = QFrame()
        watch_panel.setObjectName("Panel")
        watch_panel.setFixedWidth(210)
        w_lay = QVBoxLayout(watch_panel)
        w_lay.setContentsMargins(10, 10, 10, 10)
        w_lay.setSpacing(8)
        lbl_w = QLabel("MERCADO SINCRONIZADO")
        lbl_w.setObjectName("Muted")
        w_lay.addWidget(lbl_w)

        tf_row = QHBoxLayout()
        tf_row.addWidget(QLabel("TF:"))
        self._cmb_tf = QComboBox()
        self._cmb_tf.addItems(self._timeframes)
        self._cmb_tf.setCurrentText(self._vm.active_timeframe)
        self._cmb_tf.currentTextChanged.connect(self._on_tf_changed)
        tf_row.addWidget(self._cmb_tf, 1)
        w_lay.addLayout(tf_row)

        self._watchlist_widget = QListWidget()
        for sym in self._watchlist:
            self._watchlist_widget.addItem(QListWidgetItem(f"{sym}   --"))
        w_lay.addWidget(self._watchlist_widget, 1)
        layout.addWidget(watch_panel, 0)

        # Panel central gráfico
        chart_panel = QFrame()
        chart_panel.setObjectName("Panel")
        c_lay = QVBoxLayout(chart_panel)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(6)
        chart_hdr = QHBoxLayout()
        self._lbl_chart_title = QLabel(f"{self._vm.active_symbol} · {self._vm.active_timeframe}")
        self._lbl_chart_title.setObjectName("Title")
        chart_hdr.addWidget(self._lbl_chart_title)
        chart_hdr.addStretch(1)
        btn_center = QPushButton("Centrar gráfico")
        btn_center.setToolTip("Re-enfocar en las últimas velas (también puedes hacer doble clic en el gráfico)")
        btn_center.clicked.connect(lambda: self._chart.fit_to_candles())
        chart_hdr.addWidget(btn_center)
        c_lay.addLayout(chart_hdr)

        self._chart = LiveChartWidget()
        c_lay.addWidget(self._chart, 1)
        layout.addWidget(chart_panel, 1)

        # Panel derecho inspector
        insp = QFrame()
        insp.setObjectName("Panel")
        insp.setFixedWidth(280)
        i_lay = QVBoxLayout(insp)
        i_lay.setContentsMargins(10, 10, 10, 10)
        i_lay.setSpacing(10)

        self._lbl_confl_title = QLabel("Confluencia: 0/4")
        self._lbl_confl_title.setObjectName("Title")
        i_lay.addWidget(self._lbl_confl_title)

        self._confl_bar = QProgressBar()
        self._confl_bar.setRange(0, 4)
        self._confl_bar.setValue(0)
        self._confl_bar.setTextVisible(False)
        self._confl_bar.setFixedHeight(10)
        i_lay.addWidget(self._confl_bar)

        self._lbl_signal_state = QLabel("Estado: NEUTRAL")
        self._lbl_signal_state.setWordWrap(True)
        i_lay.addWidget(self._lbl_signal_state)

        self._lbl_countdown = QLabel("Cierre vela: --:--")
        self._lbl_countdown.setObjectName("Muted")
        i_lay.addWidget(self._lbl_countdown)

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

    def _on_sound_toggled(self, checked: bool) -> None:
        self._btn_sound.setText("Sonido ON" if checked else "Sonido OFF")
        self.request_toggle_sound.emit(checked)

    def _on_market_changed(self, idx: int) -> None:
        data = self._cmb_market.itemData(idx)
        if isinstance(data, tuple) and len(data) == 2:
            market_str, symbol = str(data[0]), str(data[1])
            self._chart.reset_series_focus()
            self.request_switch_market.emit(market_str, symbol)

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

    def _refresh_countdown(self) -> None:
        self._lbl_countdown.setText(f"Cierre vela: {self._vm.countdown_text()}")

    def _prepend_alert(self, entry: AlertEntry) -> None:
        item = QListWidgetItem(f"{entry.time_str} · {entry.symbol} {entry.timeframe}\n{entry.label} — {entry.detail}")
        self._alerts_list.insertItem(0, item)
        while self._alerts_list.count() > 40:
            self._alerts_list.takeItem(self._alerts_list.count() - 1)

    def refresh_chart(self) -> None:
        candles = self._vm.active_candles()
        ema_f, ema_s = self._vm.active_emas()
        markers = self._vm.active_markers()
        self._chart.update_chart(candles, ema_f, ema_s, markers)

    def refresh_state(self) -> None:
        self._lbl_chart_title.setText(f"{self._vm.active_symbol} · {self._vm.active_timeframe}")
        self._refresh_countdown()

        status_txt = self._vm.feed_status.value.upper()
        conn_color = COLOR_GREEN if status_txt == "CONNECTED" else COLOR_RED
        self._lbl_conn.setText(f"● {status_txt}")
        self._lbl_conn.setStyleSheet(f"color: {conn_color}; font-weight: 700; padding: 2px 8px;")

        lat = self._vm.latency
        lcolor = latency_color(lat.status)
        stale_txt = f" · STALE {lat.stale_seconds:.1f}s" if lat.stale_seconds > 0 else ""
        self._lbl_latency_bar.setText(
            f"Retraso [{lat.status.value.upper()}]: Red {lat.network_ms:.0f} ms | "
            f"App {lat.app_ms:.2f} ms | Total {lat.total_ms:.0f} ms | "
            f"Offset {lat.clock_offset_ms:+.0f} ms{stale_txt}"
        )
        self._lbl_latency_bar.setStyleSheet(
            f"background-color: rgba(15, 23, 42, 220); color: {lcolor}; "
            f"border: 1px solid {lcolor}; border-radius: 8px; padding: 4px 10px; font-weight: 700;"
        )

        # Watchlist
        for idx, sym in enumerate(self._watchlist):
            price = self._vm.watchlist_prices.get(sym)
            stage_info = self._vm.watchlist_stages.get(sym, (SignalStage.NEUTRAL, None))
            p_txt = f"{price:,.2f}" if price is not None else "--"
            stage_lbl = stage_info[0].value.upper()
            if stage_info[1] is Side.BUY:
                stage_lbl += " COMPRA"
            elif stage_info[1] is Side.SELL:
                stage_lbl += " VENTA"
            item = self._watchlist_widget.item(idx)
            if item is not None:
                item.setText(f"{sym}  {p_txt}\n{stage_lbl}")

        # Confluencia
        sig = self._vm.signal
        if sig is None:
            self._lbl_confl_title.setText("Confluencia: 0/4")
            self._confl_bar.setValue(0)
            self._lbl_signal_state.setText("Estado: NEUTRAL")
        else:
            border_c, _ = signal_colors(sig.stage, sig.side)
            self._lbl_confl_title.setText(f"Confluencia: {sig.confluences}/{sig.max_confluences}")
            self._confl_bar.setValue(sig.confluences)
            self._confl_bar.setStyleSheet(
                f"QProgressBar::chunk {{ background-color: {border_c}; border-radius: 4px; }}"
            )
            self._lbl_signal_state.setText(
                f"Estado: {sig.stage.value.upper()} ({sig.reason})"
            )

        if self._vm.capture_region is not None:
            r = self._vm.capture_region
            extra = f" · última {self._vm.last_capture_ms:.1f} ms" if self._vm.last_capture_ms > 0 else ""
            self._lbl_region.setText(f"Región: {r.width}x{r.height} @ ({r.left},{r.top}){extra}")
