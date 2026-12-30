"""Gráfico de velas en PyQtGraph con eje horario real, precio actual y niveles SL/TP."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
import math
import time

import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPicture
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BG_PANEL,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_PRIMARY,
)
from trader.adapters.ui.view_model import ChartMarker
from trader.domain.models import Candle, Side


def format_price_label(price: float) -> str:
    """Formatea precios con 5/4 decimales en Forex (<10) y 2 en Cripto/Metales."""
    if abs(price) < 10.0:
        return f"{price:,.5f}"
    return f"{price:,.2f}"


class CandleTimeAxis(pg.AxisItem):
    """Eje X que traduce índices de velas a horas reales legibles (HH:MM o DD/MM HH:MM)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(orientation="bottom", *args, **kwargs)
        self._timestamps_ms: list[int] = []

    def set_timestamps(self, timestamps_ms: Sequence[int]) -> None:
        self._timestamps_ms = list(timestamps_ms)

    def tickValues(
        self,
        minVal: float,
        maxVal: float,
        size: float,
    ) -> list[tuple[float, list[float]]]:
        """Espacia las etiquetas horarias según ancho en píxeles para que nunca se encimen."""
        n = len(self._timestamps_ms)
        if n == 0 or size <= 0:
            return []
        lo = max(0, int(math.ceil(minVal)))
        hi = min(n - 1, int(math.floor(maxVal)))
        if hi < lo:
            return []
        span = max(1, hi - lo)
        max_labels = max(2, int(size / 88.0))
        step = max(1, int(math.ceil(span / max_labels)))
        # Redondear paso a múltiplos legibles (1, 2, 5, 10, 15, 30, 60...)
        for nice in (1, 2, 3, 5, 10, 15, 20, 30, 60, 120):
            if step <= nice:
                step = nice
                break
        first = ((lo + step - 1) // step) * step
        ticks = [float(i) for i in range(first, hi + 1, step)]
        if not ticks:
            ticks = [float(lo)]
        return [(float(step), ticks)]

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        _ = scale, spacing
        n = len(self._timestamps_ms)
        if n == 0:
            return ["" for _ in values]

        span_ms = self._timestamps_ms[-1] - self._timestamps_ms[0]
        fmt = "%d/%m %H:%M" if span_ms >= 86_400_000 else "%H:%M"
        labels: list[str] = []
        for v in values:
            idx = int(round(v))
            if 0 <= idx < n:
                dt = datetime.fromtimestamp(self._timestamps_ms[idx] / 1000.0)
                labels.append(dt.strftime(fmt))
            else:
                labels.append("")
        return labels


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
            pen = pen_up if bullish else pen_down
            brush = brush_up if bullish else brush_down
            # Evitar drawLine de longitud cero (bug de QPicture en Qt6 con escala Y alta en Forex)
            if c.high > c.low:
                painter.setPen(pen)
                painter.drawLine(QPointF(idx, c.low), QPointF(idx, c.high))
            top = max(c.open, c.close)
            bottom = min(c.open, c.close)
            body_h = top - bottom
            if body_h > 0.0:
                painter.fillRect(QRectF(idx - half_w, bottom, half_w * 2.0, body_h), brush)
            else:
                # Vela doji/plana: trazo horizontal limpio sin explotar verticalmente
                painter.setPen(pen)
                painter.drawLine(QPointF(idx - half_w, bottom), QPointF(idx + half_w, bottom))
        painter.end()

    def paint(self, painter: QPainter, *args: object) -> None:
        painter.drawPicture(0, 0, self._picture)

    def boundingRect(self) -> QRectF:
        return QRectF(self._picture.boundingRect())


_OVERLAY_META: dict[str, tuple[str, str, str]] = {
    # key -> (etiqueta clara en español, color único de alto contraste, símbolo de trazo)
    "ema_20": ("EMA 20 (rápida)", "#38bdf8", "━"),
    "ema_50": ("EMA 50 (lenta)", "#f59e0b", "━"),
    "sma_50": ("SMA 50 (media)", "#22d3ee", "━"),
    "sma_200": ("SMA 200 (macro)", "#c084fc", "━"),
    "bb_upper": ("Bollinger (Sup/Inf)", "#60a5fa", "╍"),
    "bb_mid": ("Media Bollinger 20", "#facc15", "┈"),
    "kc_upper": ("Canal Keltner", "#fb7185", "┈"),
    "vwap": ("VWAP intradía", "#f472b6", "━"),
}


class LiveChartWidget(QWidget):
    """Widget de gráfico en vivo con horas reales, leyenda dinámica, SL/TP estáticos y límites finitos."""

    def __init__(self, parent: QWidget | None = None, visible_bars: int = 90) -> None:
        super().__init__(parent)
        pg.setConfigOptions(antialias=True)
        self._visible_bars = max(20, visible_bars)
        self._show_levels: bool = True
        self._last_series_key: tuple[str, str] | None = None
        self._last_intrabar_paint_ts: float = 0.0
        self._min_intrabar_interval_s: float = 1.0 / 12.0  # máx. ~12 FPS intravela
        self._last_closed_count: int = 0
        self._last_overlay_group: str = ""
        self._last_overlay_keys: frozenset[str] = frozenset()
        self._last_fib_zone: tuple[float, float] | None = None
        self._candles: list[Candle] = []
        self._levels: tuple[float | None, float | None, float | None] = (None, None, None)
        self._levels_is_position: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Leyenda compacta y dinámica de líneas activas (actualizada solo al cambiar overlays: 0% FPS)
        legend_row = QHBoxLayout()
        legend_row.setContentsMargins(6, 2, 6, 0)
        legend_row.setSpacing(8)
        self._lbl_legend = QLabel("")
        self._lbl_legend.setTextFormat(Qt.TextFormat.RichText)
        self._lbl_legend.setMinimumWidth(0)
        self._lbl_legend.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_legend.setStyleSheet("color: #94a3b8; font-size: 12px; font-weight: 700; background: transparent;")
        legend_row.addWidget(self._lbl_legend, 1)
        layout.addLayout(legend_row)

        self._time_axis = CandleTimeAxis()
        self._plot = pg.PlotWidget(axisItems={"bottom": self._time_axis})
        self._plot.setBackground(QColor(BG_PANEL))
        self._plot.showGrid(x=True, y=True, alpha=0.16)
        self._plot.setMouseEnabled(x=True, y=True)
        self._plot.setMenuEnabled(False)
        self._plot.getAxis("left").setTextPen("#94a3b8")
        self._plot.getAxis("bottom").setTextPen("#94a3b8")

        self._candles_item = CandlestickItem()
        self._plot.addItem(self._candles_item)

        self._ema_fast_curve = self._plot.plot(pen=pg.mkPen("#38bdf8", width=1.8), name="EMA 20 (rápida)")
        self._ema_slow_curve = self._plot.plot(pen=pg.mkPen("#f59e0b", width=1.8), name="EMA 50 (lenta)")

        # Overlays dinámicos con colores únicos bien diferenciados (sin colores repetidos en pantalla)
        self._overlay_curves: dict[str, pg.PlotDataItem] = {
            "ema_20": self._ema_fast_curve,
            "ema_50": self._ema_slow_curve,
            "sma_50": self._plot.plot(pen=pg.mkPen("#22d3ee", width=1.8), name="SMA 50 (media)"),
            "sma_200": self._plot.plot(pen=pg.mkPen("#c084fc", width=2.1), name="SMA 200 (macro)"),
            "bb_upper": self._plot.plot(pen=pg.mkPen("#60a5fa", width=1.4, style=Qt.PenStyle.DashLine)),
            "bb_mid": self._plot.plot(pen=pg.mkPen("#facc15", width=1.4, style=Qt.PenStyle.DotLine)),
            "bb_lower": self._plot.plot(pen=pg.mkPen("#60a5fa", width=1.4, style=Qt.PenStyle.DashLine)),
            "kc_upper": self._plot.plot(pen=pg.mkPen("#fb7185", width=1.4, style=Qt.PenStyle.DotLine)),
            "kc_lower": self._plot.plot(pen=pg.mkPen("#fb7185", width=1.4, style=Qt.PenStyle.DotLine)),
            "vwap": self._plot.plot(pen=pg.mkPen("#f472b6", width=2.0), name="VWAP intradía"),
        }
        for key, curve in self._overlay_curves.items():
            if key not in ("ema_20", "ema_50"):
                curve.hide()
        self._refresh_legend(("ema_20", "ema_50"), has_fib=False)

        # Zona sombreada causal para Zona Dorada Fibonacci (0.50–0.618)
        self._fib_zone = pg.LinearRegionItem(
            orientation="horizontal",
            movable=False,
            brush=pg.mkBrush(245, 158, 11, 36),
            pen=pg.mkPen("#f59e0b", width=1.0, style=Qt.PenStyle.DotLine),
        )
        self._fib_zone.hide()
        self._plot.addItem(self._fib_zone)
        self._buy_scatter = pg.ScatterPlotItem(
            size=12, symbol="t1", brush=pg.mkBrush(COLOR_GREEN), pen=pg.mkPen("#ffffff", width=0.8)
        )
        self._sell_scatter = pg.ScatterPlotItem(
            size=12, symbol="t", brush=pg.mkBrush(COLOR_RED), pen=pg.mkPen("#ffffff", width=0.8)
        )
        self._plot.addItem(self._buy_scatter)
        self._plot.addItem(self._sell_scatter)

        # Línea horizontal del precio actual
        self._price_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen(TEXT_PRIMARY, width=1.1, style=Qt.PenStyle.DashLine),
            label="",
            labelOpts={"position": 0.96, "color": TEXT_PRIMARY, "fill": (15, 23, 42, 210)},
        )
        self._price_line.hide()
        self._plot.addItem(self._price_line)

        # Líneas visuales de Entrada, Stop Loss (roja) y Take Profit (verde)
        self._entry_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen(ACCENT_CYAN, width=1.1, style=Qt.PenStyle.DotLine),
            label="",
            labelOpts={"position": 0.06, "color": ACCENT_CYAN, "fill": (15, 23, 42, 200)},
        )
        self._sl_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen(COLOR_RED, width=1.4, style=Qt.PenStyle.DashLine),
            label="",
            labelOpts={"position": 0.94, "color": COLOR_RED, "fill": (15, 23, 42, 210)},
        )
        self._tp_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen(COLOR_GREEN, width=1.4, style=Qt.PenStyle.DashLine),
            label="",
            labelOpts={"position": 0.94, "color": COLOR_GREEN, "fill": (15, 23, 42, 210)},
        )
        for line in (self._entry_line, self._sl_line, self._tp_line):
            line.hide()
            self._plot.addItem(line)

        layout.addWidget(self._plot)

    def apply_visual_settings(
        self,
        *,
        font_size: int = 14,
        visible_bars: int = 90,
        show_grid: bool = True,
        show_levels: bool = True,
    ) -> None:
        """Aplica en vivo tamaño de ejes, cuadrícula, velas visibles y visibilidad SL/TP."""
        axis_font = QFont("Inter", max(9, font_size - 2))
        self._plot.getAxis("left").setTickFont(axis_font)
        self._plot.getAxis("bottom").setTickFont(axis_font)
        self._lbl_legend.setStyleSheet(
            f"color: #94a3b8; font-size: {max(11, font_size - 2)}px; font-weight: 700; background: transparent;"
        )
        self._plot.showGrid(x=show_grid, y=show_grid, alpha=0.16 if show_grid else 0.0)
        self._visible_bars = max(30, min(200, int(visible_bars)))
        self._show_levels = bool(show_levels)
        self.set_price_levels(*self._levels, is_position=self._levels_is_position)
        if self._candles:
            self.fit_to_candles()

    def set_price_levels(
        self,
        entry: float | None,
        stop_loss: float | None,
        take_profit: float | None,
        *,
        is_position: bool = False,
    ) -> None:
        """Muestra u oculta las líneas visuales de Entrada, SL (rojo) y TP (verde)."""
        self._levels = (entry, stop_loss, take_profit)
        self._levels_is_position = is_position
        if not self._show_levels:
            for line in (self._entry_line, self._sl_line, self._tp_line):
                line.hide()
            return

        prefix_entry = "MI ENTRADA" if is_position else "Señal"
        prefix_sl = "MI SL" if is_position else "Sug. SL"
        prefix_tp = "MI TP" if is_position else "Sug. TP"
        style_sl_tp = Qt.PenStyle.SolidLine if is_position else Qt.PenStyle.DashLine
        width_sl_tp = 1.8 if is_position else 1.2

        self._sl_line.setPen(pg.mkPen(COLOR_RED, width=width_sl_tp, style=style_sl_tp))
        self._tp_line.setPen(pg.mkPen(COLOR_GREEN, width=width_sl_tp, style=style_sl_tp))
        # Líneas estrictamente estáticas (movable=False) para preservar 0% de costo en FPS
        self._sl_line.setMovable(False)
        self._tp_line.setMovable(False)

        if entry is not None and entry > 0:
            self._entry_line.setValue(entry)
            self._entry_line.label.setFormat(f"{prefix_entry} {format_price_label(entry)}")
            self._entry_line.show()
        else:
            self._entry_line.hide()

        if stop_loss is not None and stop_loss > 0:
            self._sl_line.setValue(stop_loss)
            self._sl_line.label.setFormat(f"{prefix_sl} {format_price_label(stop_loss)}")
            self._sl_line.show()
        else:
            self._sl_line.hide()

        if take_profit is not None and take_profit > 0:
            self._tp_line.setValue(take_profit)
            self._tp_line.label.setFormat(f"{prefix_tp} {format_price_label(take_profit)}")
            self._tp_line.show()
        else:
            self._tp_line.hide()

    def _apply_bounds(self, candles: Sequence[Candle]) -> None:
        """Restringe el ViewBox alrededor de las velas reales para no perderse en el vacío."""
        if not candles:
            return
        n = len(candles)
        lows = [c.low for c in candles]
        highs = [c.high for c in candles]
        for lvl in self._levels:
            if lvl is not None and lvl > 0:
                lows.append(lvl)
                highs.append(lvl)
        min_low = min(lows)
        max_high = max(highs)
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
        pad_y = span_y * 0.12

        self._plot.setXRange(float(x_start) - 1.0, float(n) + 2.0, padding=0.0)
        self._plot.setYRange(min_low - pad_y, max_high + pad_y, padding=0.0)

    def reset_series_focus(self) -> None:
        """Fuerza re-enfoque automático y redibujado de overlays en la próxima llegada."""
        self._last_series_key = None
        self._last_overlay_group = ""
        self._last_overlay_keys = frozenset()
        self._last_fib_zone = None
        self._last_intrabar_paint_ts = 0.0

    def _refresh_legend(self, active_keys: Sequence[str], *, has_fib: bool) -> None:
        parts: list[str] = []
        seen: set[str] = set()
        for key in active_keys:
            meta = _OVERLAY_META.get(key)
            if meta is None or key in seen:
                continue
            seen.add(key)
            label, color, sym = meta
            parts.append(f"<span style='color:{color};'>{sym} {label}</span>")
        if has_fib:
            parts.append("<span style='color:#f59e0b;'>■ Zona Dorada Fib (0.50–0.618)</span>")
        self._lbl_legend.setText("   ·   ".join(parts))

    def update_dynamic_overlays(
        self,
        overlay_series: dict[str, Sequence[float | None]],
        *,
        fib_zone: tuple[float, float] | None = None,
    ) -> None:
        """Dibuja únicamente los overlays del grupo activo (oculta el resto) y actualiza leyenda."""
        visible_keys: list[str] = []
        for key, curve in self._overlay_curves.items():
            vals = overlay_series.get(key)
            if vals:
                xs = [i for i, v in enumerate(vals) if v is not None]
                ys = [float(v) for v in vals if v is not None]
                curve.setData(xs, ys)
                curve.show()
                visible_keys.append(key)
            else:
                curve.setData([], [])
                curve.hide()

        has_fib = fib_zone is not None and fib_zone[1] > fib_zone[0]
        if has_fib:
            assert fib_zone is not None
            self._fib_zone.setRegion(fib_zone)
            self._fib_zone.show()
        else:
            self._fib_zone.hide()
        self._refresh_legend(visible_keys, has_fib=has_fib)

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
        overlay_series: dict[str, Sequence[float | None]] | None = None,
        fib_zone: tuple[float, float] | None = None,
        group_id: str = "",
    ) -> None:
        had_candles = bool(self._candles)
        new_candles = list(candles)
        series_key = (
            (new_candles[0].symbol.upper(), new_candles[0].timeframe)
            if new_candles
            else None
        )
        closed_count = sum(1 for c in new_candles if c.is_closed)
        current_overlay_keys = (
            frozenset(overlay_series.keys())
            if overlay_series is not None
            else frozenset({"ema_20", "ema_50"})
        )
        structure_changed = (
            force_focus
            or not had_candles
            or series_key != self._last_series_key
            or closed_count != self._last_closed_count
            or (group_id and group_id != self._last_overlay_group)
            or current_overlay_keys != self._last_overlay_keys
            or fib_zone != self._last_fib_zone
        )

        # Throttling intravela: máx ~12 FPS cuando solo cambia el último precio
        now = time.monotonic()
        if not structure_changed and (now - self._last_intrabar_paint_ts) < self._min_intrabar_interval_s:
            return
        self._last_intrabar_paint_ts = now

        self._candles = new_candles
        self._time_axis.set_timestamps([c.open_time_ms for c in self._candles])
        self._candles_item.set_candles(self._candles)

        # Overlays pesados solo se recalculan/dibujan al cierre de vela o cambio de par/grupo
        if structure_changed:
            self._last_closed_count = closed_count
            self._last_overlay_group = group_id
            self._last_overlay_keys = current_overlay_keys
            self._last_fib_zone = fib_zone
            if overlay_series is not None:
                self.update_dynamic_overlays(overlay_series, fib_zone=fib_zone)
            else:
                self.update_dynamic_overlays(
                    {"ema_20": ema_fast, "ema_50": ema_slow},
                    fib_zone=fib_zone,
                )

        buy_pts = [{"pos": (m.index, m.price)} for m in markers if m.side is Side.BUY]
        sell_pts = [{"pos": (m.index, m.price)} for m in markers if m.side is Side.SELL]
        self._buy_scatter.setData(buy_pts)
        self._sell_scatter.setData(sell_pts)

        if not self._candles:
            self._price_line.hide()
            return

        last_price = self._candles[-1].close
        self._price_line.setValue(last_price)
        self._price_line.label.setFormat(format_price_label(last_price))
        self._price_line.show()

        self._apply_bounds(self._candles)
        if force_focus or not had_candles or series_key != self._last_series_key:
            self._last_series_key = series_key
            self.fit_to_candles()
