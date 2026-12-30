"""Ventana flotante compacta Always-on-Top (Boceto 1) con Modo Fantasma y semáforo."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.ui.icons import app_icon, app_pixmap
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BORDER_SUBTLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    latency_color,
    signal_colors,
)
from trader.adapters.ui.view_model import MarketViewModel
from trader.config import UiPreferences
from trader.domain.models import LatencyStatus, Side, SignalStage


class OverlayWindow(QWidget):
    """Overlay flotante semitransparente que no roba foco al gráfico."""

    request_select_region = Signal()
    request_capture = Signal()
    request_toggle_ghost = Signal(bool)
    request_quick_register = Signal()

    def __init__(self, vm: MarketViewModel) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedWidth(310)

        self._vm = vm
        self._drag_offset: QPoint | None = None
        self._normal_opacity: float = 0.96
        self._ghost_opacity: float = 0.68
        self._font_size: int = 14

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)

        self._container = QFrame()
        self._container.setObjectName("OverlayContainer")
        self._container.setStyleSheet(
            f"""
            QFrame#OverlayContainer {{
                background-color: rgba(19, 26, 36, 232);
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 12px;
            }}
            """
        )
        root_layout.addWidget(self._container)

        layout = QVBoxLayout(self._container)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)

        # Fila 1: Título y botón cerrar/ocultar
        top_bar = QHBoxLayout()
        top_bar.setSpacing(5)
        lbl_ico = QLabel()
        lbl_ico.setStyleSheet("background: transparent;")
        lbl_ico.setPixmap(app_pixmap("live", ACCENT_CYAN, 14))
        lbl_brand = QLabel("Trader")
        lbl_brand.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 700; background: transparent;")
        top_bar.addWidget(lbl_ico)
        top_bar.addWidget(lbl_brand)
        top_bar.addStretch(1)
        self._lbl_ghost_tag = QLabel("")
        self._lbl_ghost_tag.setStyleSheet("color: #38bdf8; font-size: 11px; font-weight: 700; background: transparent;")
        top_bar.addWidget(self._lbl_ghost_tag)
        layout.addLayout(top_bar)

        # Fila 2: Par + Semáforo de retraso
        header = QHBoxLayout()
        self._lbl_pair = QLabel(f"{vm.active_symbol} • {vm.active_timeframe}")
        self._lbl_pair.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 15px; font-weight: 700;")
        header.addWidget(self._lbl_pair)
        header.addStretch(1)

        self._lbl_latency = QLabel("-- ms • EN VIVO")
        self._lbl_latency.setStyleSheet(
            "padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 700;"
        )
        header.addWidget(self._lbl_latency)
        layout.addLayout(header)

        # Fila 3: Cuenta regresiva + desglose Red/App
        sub_row = QHBoxLayout()
        self._lbl_countdown = QLabel("Cierre vela: --:--")
        self._lbl_countdown.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        sub_row.addWidget(self._lbl_countdown)
        sub_row.addStretch(1)
        self._lbl_lat_detail = QLabel("Red -- | App --")
        self._lbl_lat_detail.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        sub_row.addWidget(self._lbl_lat_detail)
        layout.addLayout(sub_row)

        # Tarjeta de señal destacada
        self._signal_card = QFrame()
        card_layout = QVBoxLayout(self._signal_card)
        card_layout.setContentsMargins(10, 10, 10, 10)
        card_layout.setSpacing(2)
        self._lbl_signal = QLabel("SEÑAL: NEUTRAL")
        self._lbl_signal.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_signal.setStyleSheet("font-size: 15px; font-weight: 800; background: transparent;")
        self._lbl_confl = QLabel("Confluencia 0/4")
        self._lbl_confl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_confl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; background: transparent;")
        card_layout.addWidget(self._lbl_signal)
        card_layout.addWidget(self._lbl_confl)
        layout.addWidget(self._signal_card)

        # Chips de indicadores
        chips_row = QHBoxLayout()
        chips_row.setSpacing(6)
        self._chip_ema = self._make_chip("EMA --")
        self._chip_rsi = self._make_chip("RSI --")
        self._chip_vol = self._make_chip("Vol --")
        chips_row.addWidget(self._chip_ema)
        chips_row.addWidget(self._chip_rsi)
        chips_row.addWidget(self._chip_vol)
        layout.addLayout(chips_row)

        # Botones inferiores con iconos vectoriales
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self._btn_region = QPushButton("Región")
        self._btn_region.setIcon(app_icon("region", TEXT_PRIMARY))
        self._btn_capture = QPushButton("Capturar")
        self._btn_capture.setIcon(app_icon("capture", TEXT_PRIMARY))
        self._btn_ghost = QPushButton("Fantasma")
        self._btn_ghost.setIcon(app_icon("ghost", ACCENT_CYAN))
        self._btn_ghost.setCheckable(True)

        self._btn_region.clicked.connect(self.request_select_region.emit)
        self._btn_capture.clicked.connect(self.request_capture.emit)
        self._btn_ghost.toggled.connect(self.request_toggle_ghost.emit)

        btn_row.addWidget(self._btn_region)
        btn_row.addWidget(self._btn_capture)
        btn_row.addWidget(self._btn_ghost)
        layout.addLayout(btn_row)

        # Conexiones reactivas
        self._vm.state_changed.connect(self.refresh)
        self._vm.ghost_mode_changed.connect(self.apply_ghost_mode)

        # Timer ligero de cuenta regresiva sincronizada
        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(250)
        self._countdown_timer.timeout.connect(self._refresh_countdown)
        self._countdown_timer.start()

        self.refresh()

    @staticmethod
    def _make_chip(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(
            f"background-color: rgba(30, 41, 59, 210); border: 1px solid {BORDER_SUBTLE}; "
            f"border-radius: 6px; padding: 3px 6px; font-size: 11px; color: {TEXT_PRIMARY};"
        )
        return lbl

    def _refresh_countdown(self) -> None:
        self._lbl_countdown.setText(f"Cierre vela: {self._vm.countdown_text()}")

    def hideEvent(self, event: object) -> None:
        super().hideEvent(event)  # type: ignore[arg-type]
        if self._countdown_timer.isActive():
            self._countdown_timer.stop()

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        if not self._countdown_timer.isActive():
            self._countdown_timer.start()
        self.refresh()

    def apply_preferences(self, prefs: UiPreferences) -> None:
        """Actualiza escala tipográfica y opacidades del overlay en vivo."""
        clean = prefs.normalized()
        self._font_size = clean.font_size
        self._normal_opacity = clean.overlay_opacity
        self._ghost_opacity = clean.ghost_opacity
        pair_px = max(13, clean.font_size + 2)
        sub_px = max(11, clean.font_size - 1)
        chip_px = max(10, clean.font_size - 2)
        self.setFixedWidth(max(310, int(round(310 * (clean.font_size / 13.0)))))
        self._lbl_pair.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: {pair_px}px; font-weight: 700;")
        self._lbl_countdown.setStyleSheet(f"color: {TEXT_MUTED}; font-size: {sub_px}px;")
        self._lbl_lat_detail.setStyleSheet(f"color: {TEXT_MUTED}; font-size: {chip_px}px;")
        self._lbl_confl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: {sub_px}px; background: transparent;")
        for chip in (self._chip_ema, self._chip_rsi, self._chip_vol):
            chip.setStyleSheet(
                f"background-color: rgba(30, 41, 59, 210); border: 1px solid {BORDER_SUBTLE}; "
                f"border-radius: 6px; padding: 3px 6px; font-size: {chip_px}px; color: {TEXT_PRIMARY};"
            )
        self.setWindowOpacity(self._ghost_opacity if self._vm.ghost_mode else self._normal_opacity)
        self.refresh()

    def apply_ghost_mode(self, enabled: bool) -> None:
        """Activa/desactiva click-through (Modo Fantasma) preservando visibilidad."""
        was_visible = self.isVisible()
        self._btn_ghost.blockSignals(True)
        self._btn_ghost.setChecked(enabled)
        self._btn_ghost.blockSignals(False)
        self._lbl_ghost_tag.setText("FANTASMA (Ctrl+Shift+G)" if enabled else "")
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, enabled)
        self.setWindowOpacity(self._ghost_opacity if enabled else self._normal_opacity)
        if was_visible:
            self.show()

    def refresh(self) -> None:
        self._lbl_pair.setText(f"{self._vm.active_symbol} • {self._vm.active_timeframe}")
        self._refresh_countdown()

        lat = self._vm.latency
        lcolor = latency_color(lat.status)
        if lat.stale_seconds > 0:
            pill_txt = f"STALE {lat.stale_seconds:.1f}s"
        elif lat.status is LatencyStatus.CRITICAL:
            pill_txt = f"{lat.total_ms:.0f} ms • ALTO"
        else:
            pill_txt = f"{lat.total_ms:.0f} ms • EN VIVO"

        self._lbl_latency.setText(pill_txt)
        self._lbl_latency.setStyleSheet(
            f"background-color: rgba(15, 23, 42, 220); color: {lcolor}; "
            f"border: 1px solid {lcolor}; border-radius: 10px; "
            f"padding: 2px 8px; font-size: 11px; font-weight: 700;"
        )
        self._lbl_lat_detail.setText(f"Red {lat.network_ms:.0f}ms | App {lat.app_ms:.2f}ms")

        sig = self._vm.signal
        if sig is None:
            border_c, bg_c = signal_colors(SignalStage.NEUTRAL, None)
            self._lbl_signal.setText("SEÑAL: NEUTRAL")
            self._lbl_confl.setText("Esperando confluencias...")
            self._chip_ema.setText("EMA --")
            self._chip_rsi.setText("RSI --")
            self._chip_vol.setText("Vol --")
        else:
            border_c, bg_c = signal_colors(sig.stage, sig.side)
            side_txt = "COMPRA" if sig.side is Side.BUY else ("VENTA" if sig.side is Side.SELL else "NEUTRAL")
            if sig.stage is SignalStage.CONFIRMED:
                self._lbl_signal.setText(f"SEÑAL: {side_txt}")
            elif sig.stage is SignalStage.PREPARING:
                self._lbl_signal.setText(f"PREPARANDO: {side_txt}")
            else:
                self._lbl_signal.setText("SEÑAL: NEUTRAL")
            self._lbl_confl.setText(f"Confluencia {sig.confluences}/{sig.max_confluences}")

            ind = sig.indicators
            ema_f = ind.get("ema_fast", 0.0)
            ema_s = ind.get("ema_slow", 0.0)
            arrow = "↑" if ema_f >= ema_s else "↓"
            self._chip_ema.setText(f"EMA {arrow}")
            self._chip_rsi.setText(f"RSI {ind.get('rsi', 0.0):.1f}")
            self._chip_vol.setText(f"Vol x{ind.get('volume_ratio', 0.0):.1f}")

        self._signal_card.setStyleSheet(
            f"background-color: {bg_c}; border: 1px solid {border_c}; border-radius: 8px;"
        )
        sig_px = max(14, self._font_size + 2)
        self._lbl_signal.setStyleSheet(
            f"color: {border_c}; font-size: {sig_px}px; font-weight: 800; background: transparent;"
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._drag_offset = None
