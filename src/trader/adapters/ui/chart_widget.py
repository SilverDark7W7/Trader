"""Gráfico de velas japonés de alto rendimiento sobre PyQtGraph + EMAs + marcadores."""

from __future__ import annotations

from collections.abc import Sequence

import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPicture
from PySide6.QtWidgets import QVBoxLayout, QWidget

from trader.adapters.ui.theme import ACCENT_CYAN, BG_PANEL, COLOR_AMBER, COLOR_GREEN, COLOR_RED
from trader.adapters.ui.view_model import ChartMarker
from trader.domain.models import Candle, Side


class CandlestickItem(pg.GraphicsObject):
    """Renderiza velas japonesas con QPicture cacheada para fluidez a 60+ FPS."""

    def __init__(self) -> None:
        super().__init__()
        self._picture = QPicture()
        self._candles: list[Candle] = []

    def set_candles(self, candles: Sequence[Candle]) -> None:
        self._candles = list(candles)
        self._generate_picture()
        self.prepareGeometryChange()
        self.update()

    def _generate_picture(self) -> None:
        self._picture = QPicture()
        if not self._candles:
            return
        painter = QPainter(self._picture)
        pen_up = pg.mkPen(COLOR_GREEN, width=1.2)
        brush_up = pg.mkBrush(COLOR_GREEN)
        pen_down = pg.mkPen(COLOR_RED, width=1.2)
        brush_down = pg.mkBrush(COLOR_RED)
        half_w = 0.32

        for idx, c in enumerate(self._candles):
            bullish = c.close >= c.open
            painter.setPen(pen_up if bullish else pen_down)
            painter.setBrush(brush_up if bullish else brush_down)
            painter.drawLine(QPointF(idx, c.low), QPointF(idx, c.high))
            top = max(c.open, c.close)
            bottom = min(c.open, c.close)
            height = max(top - bottom, (c.high - c.low) * 0.04 or 0.01)
            painter.drawRect(QRectF(idx - half_w, bottom, half_w * 2.0, height))
        painter.end()

    def paint(self, painter: QPainter, *args: object) -> None:
        painter.drawPicture(0, 0, self._picture)

    def boundingRect(self) -> QRectF:
        return QRectF(self._picture.boundingRect())


class LiveChartWidget(QWidget):
    """Widget de gráfico en vivo con auto-enfoque, límites finitos y centrado rápido."""

    def __init__(self, parent: QWidget | None = None, visible_bars: int = 90) -> None:
        super().__init__(parent)
        pg.setConfigOptions(antialias=True)
        self._visible_bars = max(20, visible_bars)
        self._last_series_key: tuple[str, str] | None = None
        self._candles: list[Candle] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._plot = pg.PlotWidget()
        self._plot.setBackground(QColor(BG_PANEL))
        self._plot.showGrid(x=True, y=True, alpha=0.18)
        self._plot.setMouseEnabled(x=True, y=True)
        self._plot.setMenuEnabled(False)
        self._plot.getAxis("left").setTextPen("#94a3b8")
        self._plot.getAxis("bottom").setTextPen("#94a3b8")

        self._candles_item = CandlestickItem()
        self._plot.addItem(self._candles_item)

        self._ema_fast_curve = self._plot.plot(pen=pg.mkPen(ACCENT_CYAN, width=1.6), name="EMA rápida")
        self._ema_slow_curve = self._plot.plot(pen=pg.mkPen(COLOR_AMBER, width=1.6), name="EMA lenta")
        self._buy_scatter = pg.ScatterPlotItem(
            size=12, symbol="t1", brush=pg.mkBrush(COLOR_GREEN), pen=pg.mkPen("#ffffff", width=0.8)
        )
        self._sell_scatter = pg.ScatterPlotItem(
            size=12, symbol="t", brush=pg.mkBrush(COLOR_RED), pen=pg.mkPen("#ffffff", width=0.8)
        )
        self._plot.addItem(self._buy_scatter)
        self._plot.addItem(self._sell_scatter)

        layout.addWidget(self._plot)

    def _apply_bounds(self, candles: Sequence[Candle]) -> None:
        """Restringe el ViewBox alrededor de las velas reales para no perderse en el vacío."""
        if not candles:
            return
        n = len(candles)
        min_low = min(c.low for c in candles)
        max_high = max(c.high for c in candles)
        span_y = max(max_high - min_low, abs(max_high) * 0.002, 1e-4)
        pad_y = span_y * 0.40

        vb = self._plot.getViewBox()
        vb.setLimits(
            xMin=-5.0,
            xMax=float(n + 12),
            minXRange=10.0,
            maxXRange=float(max(n + 18, 40)),
            yMin=min_low - pad_y * 2.0,
            yMax=max_high + pad_y * 2.0,
            minYRange=max(span_y * 0.05, 1e-5),
            maxYRange=span_y * 4.0,
        )

    def fit_to_candles(self) -> None:
        """Enfoca la vista directamente en las últimas velas y su rango de precios."""
        if not self._candles:
            return
        n = len(self._candles)
        x_start = max(0, n - self._visible_bars)
        visible = self._candles[x_start:]
        min_low = min(c.low for c in visible)
        max_high = max(c.high for c in visible)
        span_y = max(max_high - min_low, abs(max_high) * 0.002, 1e-4)
        pad_y = span_y * 0.10

        self._plot.setXRange(float(x_start) - 1.0, float(n) + 2.0, padding=0.0)
        self._plot.setYRange(min_low - pad_y, max_high + pad_y, padding=0.0)

    def reset_series_focus(self) -> None:
        """Fuerza re-enfoque automático en la próxima llegada de velas."""
        self._last_series_key = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.fit_to_candles()
        super().mouseDoubleClickEvent(event)

    def update_chart(
        self,
        candles: Sequence[Candle],
        ema_fast: Sequence[float | None],
        ema_slow: Sequence[float | None],
        markers: Sequence[ChartMarker],
        *,
        force_focus: bool = False,
    ) -> None:
        had_candles = bool(self._candles)
        self._candles = list(candles)
        self._candles_item.set_candles(self._candles)

        fx = [i for i, v in enumerate(ema_fast) if v is not None]
        fy = [float(v) for v in ema_fast if v is not None]
        self._ema_fast_curve.setData(fx, fy)

        sx = [i for i, v in enumerate(ema_slow) if v is not None]
        sy = [float(v) for v in ema_slow if v is not None]
        self._ema_slow_curve.setData(sx, sy)

        buy_pts = [{"pos": (m.index, m.price)} for m in markers if m.side is Side.BUY]
        sell_pts = [{"pos": (m.index, m.price)} for m in markers if m.side is Side.SELL]
        self._buy_scatter.setData(buy_pts)
        self._sell_scatter.setData(sell_pts)

        if not self._candles:
            return

        series_key = (self._candles[0].symbol.upper(), self._candles[0].timeframe)
        self._apply_bounds(self._candles)
        if force_focus or not had_candles or series_key != self._last_series_key:
            self._last_series_key = series_key
            self.fit_to_candles()
