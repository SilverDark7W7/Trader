"""Selector visual de región de pantalla multiplataforma (con escalado DPI)."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QApplication, QWidget

from trader.adapters.ui.theme import ACCENT_CYAN
from trader.ports.capture import CaptureRegion


def logical_rect_to_capture_region(
    rect: QRect,
    screen_origin: QPoint,
    dpr: float,
) -> CaptureRegion:
    """Convierte un QRect lógico de Qt a coordenadas físicas para mss (Windows DPI / X11)."""
    normalized = rect.normalized()
    left = int(round((screen_origin.x() + normalized.x()) * dpr))
    top = int(round((screen_origin.y() + normalized.y()) * dpr))
    width = max(1, int(round(normalized.width() * dpr)))
    height = max(1, int(round(normalized.height() * dpr)))
    return CaptureRegion(left=left, top=top, width=width, height=height)


class RegionSelectorOverlay(QWidget):
    """Ventana fullscreen semitransparente para arrastrar y marcar la zona de velas."""

    region_selected = Signal(object)
    selection_cancelled = Signal()

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._origin = QPoint()
        self._current = QPoint()
        self._selecting = False

        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self._selecting = True
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._selecting:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._selecting:
            self._selecting = False
            rect = QRect(self._origin, event.position().toPoint()).normalized()
            if rect.width() >= 10 and rect.height() >= 10:
                screen = self.screen() or QApplication.primaryScreen()
                dpr = float(screen.devicePixelRatio()) if screen is not None else 1.0
                region = logical_rect_to_capture_region(rect, self.pos(), dpr)
                self.region_selected.emit(region)
            else:
                self.selection_cancelled.emit()
            self.close()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._selecting = False
            self.selection_cancelled.emit()
            self.close()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(13, 17, 23, 110))
        if self._selecting:
            rect = QRect(self._origin, self._current).normalized()
            painter.fillRect(rect, QColor(56, 189, 248, 35))
            pen = QPen(QColor(ACCENT_CYAN), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(rect)
        painter.end()
