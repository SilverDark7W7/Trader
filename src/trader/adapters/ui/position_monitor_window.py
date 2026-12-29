"""Ventana independiente de Monitor de Operaciones Abiertas (ganando/perdiendo en vivo)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.ui.chart_widget import format_price_label
from trader.adapters.ui.icons import app_icon, app_pixmap
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BG_DARK,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    build_app_qss,
)
from trader.adapters.ui.view_model import MarketViewModel
from trader.domain.models import Side, TradeRecord


class PositionMonitorWindow(QWidget):
    """Ventana independiente para vigilar operaciones abiertas en vivo (PnL, R, SL/TP y cierre)."""

    request_close_trade = Signal(str)
    request_edit_trade_levels = Signal(str)

    def __init__(self, vm: MarketViewModel, font_size: int = 14) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self._vm = vm
        self.setWindowTitle("Trader — Monitor de Operaciones en Vivo")
        self.setWindowIcon(app_icon("live", ACCENT_CYAN))
        self.resize(520, 380)
        self.setStyleSheet(build_app_qss(font_size))

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Cabecera
        hdr = QHBoxLayout()
        ico = QLabel()
        ico.setPixmap(app_pixmap("live", ACCENT_CYAN, 20))
        title = QLabel("Operaciones Abiertas en Vivo")
        title.setObjectName("Title")
        self._lbl_count = QLabel("0 abiertas")
        self._lbl_count.setObjectName("Muted")
        hdr.addWidget(ico)
        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(self._lbl_count)
        root.addLayout(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background-color: {BG_DARK}; border: none; }}")

        self._container = QWidget()
        self._cards_lay = QVBoxLayout(self._container)
        self._cards_lay.setContentsMargins(0, 0, 0, 0)
        self._cards_lay.setSpacing(10)
        scroll.setWidget(self._container)
        root.addWidget(scroll, 1)

        self._vm.state_changed.connect(self.refresh)
        self._vm.candles_changed.connect(self.refresh)
        self.refresh()

    def apply_font_size(self, font_size: int) -> None:
        self.setStyleSheet(build_app_qss(font_size))

    def _clear_cards(self) -> None:
        while self._cards_lay.count():
            item = self._cards_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _build_trade_card(self, trade: TradeRecord) -> QFrame:
        live_price, pct, r_mult, prog = self._vm.floating_metrics_for(trade)
        winning = r_mult >= 0.0
        color = COLOR_GREEN if winning else COLOR_RED
        bg_rgba = "rgba(16, 185, 129, 0.12)" if winning else "rgba(239, 68, 68, 0.12)"
        side_txt = "COMPRA" if trade.side is Side.BUY else "VENTA"
        status_txt = "GANANDO" if winning else "PERDIENDO"

        card = QFrame()
        card.setObjectName("Card")
        card.setStyleSheet(
            f"QFrame#Card {{ background-color: {bg_rgba}; border: 1px solid {color}; border-radius: 10px; }}"
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        # Fila 1: Par + Dirección + Estado GANANDO/PERDIENDO
        top = QHBoxLayout()
        lbl_sym = QLabel(f"{side_txt} · {trade.symbol} ({trade.timeframe})")
        lbl_sym.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 800; background: transparent;")
        lbl_badge = QLabel(f"{status_txt}  {r_mult:+.2f}R ({pct:+.2f}%)")
        lbl_badge.setStyleSheet(
            f"color: {color}; border: 1px solid {color}; border-radius: 6px; "
            "padding: 3px 9px; font-weight: 900; background: rgba(13, 17, 23, 180);"
        )
        top.addWidget(lbl_sym)
        top.addStretch(1)
        top.addWidget(lbl_badge)
        lay.addLayout(top)

        # Fila 2: Precios exactos
        prices_lbl = QLabel(
            f"Entrada: {format_price_label(trade.entry_price)}   ·   "
            f"Actual: {format_price_label(live_price)}   ·   "
            f"SL: {format_price_label(trade.stop_loss)}   ·   "
            f"TP: {format_price_label(trade.take_profit)}"
        )
        prices_lbl.setWordWrap(True)
        prices_lbl.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent;")
        lay.addWidget(prices_lbl)

        # Fila 3: Barra visual SL -> TP + Botón Cerrar
        bot = QHBoxLayout()
        lbl_sl = QLabel("SL")
        lbl_sl.setStyleSheet(f"color: {COLOR_RED}; font-weight: 700; background: transparent;")
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(prog)
        bar.setFixedHeight(10)
        bar.setTextVisible(False)
        bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {color}; border-radius: 4px; }}")
        lbl_tp = QLabel("TP")
        lbl_tp.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700; background: transparent;")

        btn_edit = QPushButton(" Editar SL/TP")
        btn_edit.setIcon(app_icon("shield", ACCENT_CYAN))
        btn_edit.clicked.connect(lambda _c, tid=trade.trade_id: self.request_edit_trade_levels.emit(tid))

        btn_close = QPushButton(" Cerrar operación")
        btn_close.setIcon(app_icon("close", COLOR_RED))
        btn_close.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.22); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; font-weight: 800;"
        )
        btn_close.clicked.connect(lambda _c, tid=trade.trade_id: self.request_close_trade.emit(tid))

        bot.addWidget(lbl_sl)
        bot.addWidget(bar, 1)
        bot.addWidget(lbl_tp)
        bot.addSpacing(8)
        bot.addWidget(btn_edit)
        bot.addWidget(btn_close)
        lay.addLayout(bot)
        return card

    def refresh(self) -> None:
        positions = self._vm.open_positions()
        self._lbl_count.setText(
            f"{len(positions)} abierta{'s' if len(positions) != 1 else ''}"
        )
        self._clear_cards()
        if not positions:
            empty = QFrame()
            empty.setObjectName("Panel")
            e_lay = QVBoxLayout(empty)
            e_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
            e_lay.setContentsMargins(20, 40, 20, 40)
            lbl = QLabel("No tienes operaciones abiertas en este momento.")
            lbl.setObjectName("Muted")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sub = QLabel(
                "Cuando registres una Compra/Venta o se active Paper Trading, "
                "aparecerá aquí en tiempo real para ver si vas ganando o perdiendo."
            )
            sub.setObjectName("Muted")
            sub.setWordWrap(True)
            sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
            e_lay.addWidget(lbl)
            e_lay.addWidget(sub)
            self._cards_lay.addWidget(empty)
        else:
            for trade in positions:
                self._cards_lay.addWidget(self._build_trade_card(trade))
        self._cards_lay.addStretch(1)
