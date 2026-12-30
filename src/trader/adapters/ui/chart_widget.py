"""Gráfico de velas en PyQtGraph con paleta centralizada, Z-Order y gestor determinístico de overlays."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
import math
import time

import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QMouseEvent, QPainter, QPen, QPicture
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BG_PANEL,
    CHART_ENTRY_LABEL_BG_RGBA,
    CHART_LABEL_BG_RGBA,
    CHART_LEGEND_BG_CSS,
    CHART_LEGEND_BORDER,
    CHART_MARKER_BORDER,
    COLOR_GREEN,
    COLOR_RED,
    INDICATOR_STYLES,
    TEXT_MUTED,
    TEXT_PRIMARY,
    Z_CANDLES,
    Z_FILL,
    Z_GRID,
    Z_INDICATORS,
    Z_OVERLAYS_TOP,
    IndicatorStyle,
)
from trader.adapters.ui.view_model import ChartMarker
from trader.domain.models import Candle, Side

_PEN_STYLE_MAP: dict[str, Qt.PenStyle] = {
    "solid": Qt.PenStyle.SolidLine,
    "dash": Qt.PenStyle.DashLine,
    "dot": Qt.PenStyle.DotLine,
}


def format_price_label(price: float) -> str:
    """Formatea precios con 5 decimales en Forex (<10) y 2 en Cripto/Metales."""
    if abs(price) < 10.0:
        return f"{price:,.5f}"
    return f"{price:,.2f}"


def _build_pen(color: str, width: float, line_style: str = "solid") -> QPen:
    return pg.mkPen(color=color, width=width, style=_PEN_STYLE_MAP.get(line_style, Qt.PenStyle.SolidLine))


def _build_alpha_brush(hex_color: str, alpha: int) -> QBrush:
    c = QColor(hex_color)
    c.setAlpha(max(0, min(255, int(alpha))))
    return pg.mkBrush(c)


class CandleTimeAxis(pg.AxisItem):
    """Eje X que traduce índices de velas a horas reales legibles (HH:MM o DD/MM HH:MM)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(orientation="bottom", *args, **kwargs)
        self._timestamps_ms: list[int] = []
        self._tick_font_px: int = 12

    def set_timestamps(self, timestamps_ms: Sequence[int]) -> None:
        self._timestamps_ms = list(timestamps_ms)

    def set_tick_font_px(self, px: int) -> None:
        self._tick_font_px = max(9, int(px))

    def _is_multi_day(self) -> bool:
        return len(self._timestamps_ms) >= 2 and (
            self._timestamps_ms[-1] - self._timestamps_ms[0] >= 86_400_000
        )

    def tickValues(
        self,
        minVal: float,
        maxVal: float,
        size: float,
    ) -> list[tuple[float, list[float]]]:
        """Espacia etiquetas midiendo ancho real en píxeles (HH:MM vs DD/MM HH:MM) para cero encime."""
        n = len(self._timestamps_ms)
        if n == 0 or size <= 0:
            return []
        lo = max(0, int(math.ceil(minVal)))
        hi = min(n - 1, int(math.floor(maxVal)))
        if hi < lo:
            return []
        span = max(1, hi - lo)
        sample = "29/12 23:59" if self._is_multi_day() else "23:59"
        fm = QFontMetrics(QFont("Inter", self._tick_font_px))
        min_label_px = max(145.0 if self._is_multi_day() else 88.0, float(fm.horizontalAdvance(sample) + 34))
        max_labels = max(2, int(size / min_label_px))
        step = max(1, int(math.ceil(span / max_labels)))
        for nice in (1, 2, 3, 5, 10, 15, 20, 30, 60, 120, 240, 480):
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

        fmt = "%d/%m %H:%M" if self._is_multi_day() else "%H:%M"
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
    """Renderiza velas japonesas con QPicture y QPen/QBrush pre-cacheados (60+ FPS)."""

    def __init__(self) -> None:
        super().__init__()
        self._picture = QPicture()
        self._candles: list[Candle] = []
        self._pen_up: QPen = pg.mkPen(COLOR_GREEN, width=1.2)
        self._brush_up: QBrush = pg.mkBrush(COLOR_GREEN)
        self._pen_down: QPen = pg.mkPen(COLOR_RED, width=1.2)
        self._brush_down: QBrush = pg.mkBrush(COLOR_RED)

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
        pen_up = self._pen_up
        brush_up = self._brush_up
        pen_down = self._pen_down
        brush_down = self._brush_down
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
                painter.setPen(pen)
                painter.drawLine(QPointF(idx - half_w, bottom), QPointF(idx + half_w, bottom))
        painter.end()

    def paint(self, painter: QPainter, *args: object) -> None:
        painter.drawPicture(0, 0, self._picture)

    def boundingRect(self) -> QRectF:
        return QRectF(self._picture.boundingRect())


class LiveChartWidget(QWidget):
    """Gráfico financiero con capas Z explícitas, gestor determinístico y leyenda flotante TradingView."""

    def __init__(self, parent: QWidget | None = None, visible_bars: int = 90) -> None:
        super().__init__(parent)
        pg.setConfigOptions(antialias=False)
        self._visible_bars = max(20, visible_bars)
        self._show_levels: bool = True
        self._font_size: int = 14
        self._context_generation: int = 0
        self._last_series_key: tuple[str, str] | None = None
        self._last_intrabar_paint_ts: float = 0.0
        self._min_intrabar_interval_s: float = 1.0 / 12.0  # máx. ~12 FPS intravela
        self._last_closed_count: int = 0
        self._last_overlay_group: str = ""
        self._last_overlay_keys: frozenset[str] = frozenset()
        self._last_fib_zone: tuple[float, float] | None = None
        self._last_hlevels: tuple[tuple[str, str, float], ...] = ()
        self._candles: list[Candle] = []
        self._levels: tuple[float | None, float | None, float | None] = (None, None, None)
        self._levels_is_position: bool = False

        # Registro exclusivo de ítems de estrategia (separado de capas protegidas)
        self._strategy_overlay_items: dict[str, pg.GraphicsObject] = {}

        # Pre-cache de todos los QPen y QBrush desde theme.py (0 llamadas en el hot path)
        self._indicator_pens: dict[str, QPen] = {
            key: _build_pen(st.color, st.width, st.line_style)
            for key, st in INDICATOR_STYLES.items()
        }
        self._indicator_brushes: dict[str, QBrush] = {
            key: _build_alpha_brush(st.color, st.fill_alpha)
            for key, st in INDICATOR_STYLES.items()
            if st.fill_alpha > 0
        }
        self._sl_pen_pos: QPen = _build_pen(COLOR_RED, 1.8, "solid")
        self._sl_pen_sug: QPen = _build_pen(COLOR_RED, 1.2, "dash")
        self._tp_pen_pos: QPen = _build_pen(COLOR_GREEN, 1.8, "solid")
        self._tp_pen_sug: QPen = _build_pen(COLOR_GREEN, 1.2, "dash")
        self._entry_pen: QPen = _build_pen(ACCENT_CYAN, 1.1, "dot")
        self._price_pen: QPen = _build_pen(TEXT_PRIMARY, 1.1, "dash")
        self._marker_pen: QPen = _build_pen(CHART_MARKER_BORDER, 0.8, "solid")
        self._buy_brush: QBrush = pg.mkBrush(COLOR_GREEN)
        self._sell_brush: QBrush = pg.mkBrush(COLOR_RED)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._time_axis = CandleTimeAxis()
        self._plot = pg.PlotWidget(axisItems={"bottom": self._time_axis})
        self._plot.setBackground(QColor(BG_PANEL))
        self._plot.showGrid(x=True, y=True, alpha=0.16)
        self._plot.setMouseEnabled(x=True, y=True)
        self._plot.setMenuEnabled(False)
        self._plot.enableAutoRange(x=False, y=False)
        self._plot.getAxis("left").setTextPen(TEXT_MUTED)
        self._plot.getAxis("bottom").setTextPen(TEXT_MUTED)
        self._plot.getAxis("left").setZValue(Z_GRID)
        self._plot.getAxis("bottom").setZValue(Z_GRID)

        # --- CAPAS PROTEGIDAS (nunca eliminadas por clear_strategy_overlays) ---
        self._candles_item = CandlestickItem()
        self._candles_item.setZValue(Z_CANDLES)
        self._plot.addItem(self._candles_item)

        self._buy_scatter = pg.ScatterPlotItem(
            size=12, symbol="t1", brush=self._buy_brush, pen=self._marker_pen
        )
        self._sell_scatter = pg.ScatterPlotItem(
            size=12, symbol="t", brush=self._sell_brush, pen=self._marker_pen
        )
        self._buy_scatter.setZValue(Z_OVERLAYS_TOP)
        self._sell_scatter.setZValue(Z_OVERLAYS_TOP)
        self._plot.addItem(self._buy_scatter)
        self._plot.addItem(self._sell_scatter)

        self._price_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=self._price_pen,
            label="",
            labelOpts={"position": 0.96, "color": TEXT_PRIMARY, "fill": CHART_LABEL_BG_RGBA},
        )
        self._price_line.setZValue(Z_OVERLAYS_TOP)
        self._price_line.hide()
        self._plot.addItem(self._price_line)

        self._entry_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=self._entry_pen,
            label="",
            labelOpts={"position": 0.06, "color": ACCENT_CYAN, "fill": CHART_ENTRY_LABEL_BG_RGBA},
        )
        self._sl_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=self._sl_pen_sug,
            label="",
            labelOpts={"position": 0.94, "color": COLOR_RED, "fill": CHART_LABEL_BG_RGBA},
        )
        self._tp_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=self._tp_pen_sug,
            label="",
            labelOpts={"position": 0.94, "color": COLOR_GREEN, "fill": CHART_LABEL_BG_RGBA},
        )
        for line in (self._entry_line, self._sl_line, self._tp_line):
            line.setZValue(Z_OVERLAYS_TOP)
            line.hide()
            self._plot.addItem(line)

        layout.addWidget(self._plot)

        # Leyenda flotante limpia tipo TradingView (arriba a la izquierda, atraviesa clics)
        self._lbl_legend = QLabel(self._plot)
        self._lbl_legend.setTextFormat(Qt.TextFormat.RichText)
        self._lbl_legend.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._lbl_legend.setWordWrap(True)
        self._lbl_legend.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._apply_legend_style(self._font_size)
        self._lbl_legend.hide()
        self._plot.installEventFilter(self)

    def _apply_legend_style(self, font_size: int) -> None:
        px = max(11, int(font_size) - 2)
        self._lbl_legend.setStyleSheet(
            f"background-color: {CHART_LEGEND_BG_CSS}; "
            f"border: 1px solid {CHART_LEGEND_BORDER}; "
            "border-radius: 6px; padding: 4px 8px; "
            f"color: {TEXT_MUTED}; font-size: {px}px; font-weight: 700;"
        )

    def _position_legend(self) -> None:
        if not self._lbl_legend.text():
            self._lbl_legend.hide()
            return
        axis_w = int(self._plot.getAxis("left").width())
        left_x = max(56, axis_w + 8) if axis_w > 0 else 64
        plot_w = self._plot.width()
        max_w = max(320, plot_w - left_x - 20) if plot_w > 200 else 760
        self._lbl_legend.setMinimumWidth(0)
        self._lbl_legend.setMaximumWidth(16_777_215)
        self._lbl_legend.setWordWrap(False)
        self._lbl_legend.adjustSize()
        hint_w = self._lbl_legend.sizeHint().width()
        if hint_w > max_w:
            self._lbl_legend.setWordWrap(True)
            self._lbl_legend.setFixedWidth(max_w)
            self._lbl_legend.adjustSize()
        else:
            self._lbl_legend.setMaximumWidth(max_w)
            self._lbl_legend.adjustSize()
        self._lbl_legend.move(left_x, 8)
        self._lbl_legend.show()
        self._lbl_legend.raise_()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._plot and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._position_legend()
        return super().eventFilter(watched, event)

    @property
    def context_generation(self) -> int:
        return self._context_generation

    def set_context_generation(self, generation: int) -> None:
        """Actualiza la generación de contexto para descartar eventos/redibujos rezagados."""
        if generation >= self._context_generation:
            self._context_generation = generation

    def bump_context_generation(self) -> int:
        """Incrementa internamente la generación de contexto y la devuelve."""
        self._context_generation += 1
        return self._context_generation

    def active_strategy_overlay_keys(self) -> frozenset[str]:
        """Devuelve las claves actualmente registradas en el PlotItem para la estrategia activa."""
        return frozenset(self._strategy_overlay_items.keys())

    def clear_strategy_overlays(self) -> None:
        """Elimina determinísticamente TODOS los ítems de estrategia sin tocar capas protegidas."""
        # Remover primero rellenos (FillBetweenItem) antes de las curvas que referencian
        ordered_keys = sorted(
            self._strategy_overlay_items.keys(),
            key=lambda k: (0 if k == "bb_fill" else 1, k),
        )
        for key in ordered_keys:
            item = self._strategy_overlay_items.pop(key, None)
            if item is not None:
                self._plot.removeItem(item)
        self._strategy_overlay_items.clear()
        self._last_overlay_group = ""
        self._last_overlay_keys = frozenset()
        self._last_fib_zone = None
        self._last_hlevels = ()
        self._lbl_legend.setText("")
        self._lbl_legend.hide()

    def apply_visual_settings(
        self,
        *,
        font_size: int = 14,
        visible_bars: int = 90,
        show_grid: bool = True,
        show_levels: bool = True,
    ) -> None:
        """Aplica en vivo tamaño de ejes, leyenda flotante, cuadrícula y visibilidad SL/TP."""
        self._font_size = max(11, min(22, int(font_size)))
        tick_px = max(9, self._font_size - 2)
        axis_font = QFont("Inter", tick_px)
        self._time_axis.set_tick_font_px(tick_px)
        self._plot.getAxis("left").setTickFont(axis_font)
        self._plot.getAxis("bottom").setTickFont(axis_font)
        self._apply_legend_style(self._font_size)
        self._position_legend()
        self._plot.showGrid(x=show_grid, y=show_grid, alpha=0.16 if show_grid else 0.0)
        self._visible_bars = max(30, min(200, int(visible_bars)))
        self._show_levels = bool(show_levels)
        self.set_price_levels(*self._levels, is_position=self._levels_is_position)
        if self._candles:
            self.fit_to_candles()

    @staticmethod
    def _is_suggested_level_crossed(
        entry: float | None,
        stop_loss: float | None,
        take_profit: float | None,
        live_price: float | None,
    ) -> bool:
        """Verifica en O(1) si el precio vivo ya atravesó el Sug. SL o Sug. TP de una pre-alerta."""
        if live_price is None or live_price <= 0.0:
            return False
        if stop_loss is None or stop_loss <= 0.0:
            return False
        if take_profit is not None and take_profit > 0.0:
            is_buy = stop_loss < take_profit
            if is_buy:
                return live_price <= stop_loss or live_price >= take_profit
            return live_price >= stop_loss or live_price <= take_profit
        if entry is not None and entry > 0.0:
            if stop_loss < entry:
                return live_price <= stop_loss
            if stop_loss > entry:
                return live_price >= stop_loss
        return False

    def _apply_levels_visibility(self, live_price: float | None) -> None:
        entry, stop_loss, take_profit = self._levels
        if not self._show_levels:
            for line in (self._entry_line, self._sl_line, self._tp_line):
                line.hide()
            return
        if not self._levels_is_position and self._is_suggested_level_crossed(
            entry, stop_loss, take_profit, live_price
        ):
            for line in (self._entry_line, self._sl_line, self._tp_line):
                line.hide()
            return

        if entry is not None and entry > 0:
            self._entry_line.show()
        else:
            self._entry_line.hide()

        if stop_loss is not None and stop_loss > 0:
            self._sl_line.show()
        else:
            self._sl_line.hide()

        if take_profit is not None and take_profit > 0:
            self._tp_line.show()
        else:
            self._tp_line.hide()

    def set_price_levels(
        self,
        entry: float | None,
        stop_loss: float | None,
        take_profit: float | None,
        *,
        is_position: bool = False,
        live_price: float | None = None,
    ) -> None:
        """Muestra u oculta las líneas estáticas de Entrada, SL (rojo) y TP (verde) con pens cacheados."""
        self._levels = (entry, stop_loss, take_profit)
        self._levels_is_position = is_position
        if not self._show_levels:
            for line in (self._entry_line, self._sl_line, self._tp_line):
                line.hide()
            return

        prefix_entry = "MI ENTRADA" if is_position else "Señal"
        prefix_sl = "MI SL" if is_position else "Sug. SL"
        prefix_tp = "MI TP" if is_position else "Sug. TP"

        self._sl_line.setPen(self._sl_pen_pos if is_position else self._sl_pen_sug)
        self._tp_line.setPen(self._tp_pen_pos if is_position else self._tp_pen_sug)
        # Líneas estrictamente estáticas (movable=False) para preservar 0% de costo en FPS
        self._sl_line.setMovable(False)
        self._tp_line.setMovable(False)

        if entry is not None and entry > 0:
            self._entry_line.setValue(entry)
            self._entry_line.label.setFormat(f"{prefix_entry} {format_price_label(entry)}")
        if stop_loss is not None and stop_loss > 0:
            self._sl_line.setValue(stop_loss)
            self._sl_line.label.setFormat(f"{prefix_sl} {format_price_label(stop_loss)}")
        if take_profit is not None and take_profit > 0:
            self._tp_line.setValue(take_profit)
            self._tp_line.label.setFormat(f"{prefix_tp} {format_price_label(take_profit)}")

        ref_price = live_price if live_price is not None else (
            self._candles[-1].close if self._candles else None
        )
        self._apply_levels_visibility(ref_price)

    def _apply_bounds(self, candles: Sequence[Candle]) -> None:
        """Restringe el ViewBox alrededor de velas y SL/TP activos (sin aplastar por indicadores lejanos)."""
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
        pad_y = span_y * 0.45

        vb = self._plot.getViewBox()
        vb.setLimits(
            xMin=-5.0,
            xMax=float(n + 12),
            minXRange=10.0,
            maxXRange=float(max(n + 18, 40)),
            yMin=min_low - pad_y * 2.5,
            yMax=max_high + pad_y * 2.5,
            minYRange=max(span_y * 0.05, 1e-5),
            maxYRange=span_y * 5.0,
        )

    def fit_to_candles(self) -> None:
        """Auto-encuadre inteligente: prioriza velas visibles y SL/TP activos sin que SMA 200/Fib aplasten."""
        if not self._candles:
            return
        n = len(self._candles)
        x_start = max(0, n - self._visible_bars)
        visible = self._candles[x_start:]
        min_low = min(c.low for c in visible)
        max_high = max(c.high for c in visible)
        candle_span = max(max_high - min_low, abs(max_high) * 0.002, 1e-4)

        # Incluir niveles SL/TP activos si están dentro de un margen razonable (o siempre en posición abierta)
        if self._show_levels:
            for lvl in self._levels:
                if lvl is None or lvl <= 0:
                    continue
                if self._levels_is_position or (
                    min_low - candle_span * 1.5 <= lvl <= max_high + candle_span * 1.5
                ):
                    min_low = min(min_low, lvl)
                    max_high = max(max_high, lvl)

        span_y = max(max_high - min_low, abs(max_high) * 0.002, 1e-4)
        pad_y = span_y * 0.12

        self._plot.setXRange(float(x_start) - 1.0, float(n) + 2.0, padding=0.0)
        self._plot.setYRange(min_low - pad_y, max_high + pad_y, padding=0.0)

    def ensure_visible_repaint(self) -> None:
        """Asegura repintado limpio al cambiar de pestaña y re-enfoca si la vista quedó fuera de rango."""
        self._last_intrabar_paint_ts = 0.0
        if self._candles:
            n = len(self._candles)
            x_start = max(0, n - self._visible_bars)
            vis = self._candles[x_start:]
            c_low = min(c.low for c in vis)
            c_high = max(c.high for c in vis)
            x_rng, y_rng = self._plot.getViewBox().viewRange()
            out_of_y = y_rng[1] < c_low or y_rng[0] > c_high
            out_of_x = x_rng[1] < 0 or x_rng[0] > n
            if out_of_y or out_of_x:
                self.fit_to_candles()
        self._candles_item.update()
        self._position_legend()
        vp = self._plot.viewport()
        if vp is not None:
            vp.update()

    def reset_series_focus(self, *, clear_overlays: bool = False) -> None:
        """Fuerza re-enfoque automático y opcionalmente limpia overlays de estrategia."""
        self._last_series_key = None
        self._last_intrabar_paint_ts = 0.0
        if clear_overlays:
            self.clear_strategy_overlays()
        else:
            self._last_overlay_group = ""
            self._last_overlay_keys = frozenset()
            self._last_fib_zone = None
            self._last_hlevels = ()

    @staticmethod
    def _latest_value(vals: Sequence[float | None]) -> float | None:
        for v in reversed(vals):
            if v is not None:
                return float(v)
        return None

    def _style_for(self, key: str) -> IndicatorStyle:
        st = INDICATOR_STYLES.get(key)
        if st is not None:
            return st
        return IndicatorStyle(key, key.upper(), ACCENT_CYAN, 1.5, "solid")

    def _pen_for(self, key: str) -> QPen:
        pen = self._indicator_pens.get(key)
        if pen is not None:
            return pen
        st = self._style_for(key)
        pen = _build_pen(st.color, st.width, st.line_style)
        self._indicator_pens[key] = pen
        return pen

    def _refresh_legend(
        self,
        overlay_series: dict[str, Sequence[float | None]],
        *,
        fib_zone: tuple[float, float] | None,
        horizontal_levels: Sequence[tuple[str, str, float]],
    ) -> None:
        parts: list[str] = []
        seen: set[str] = set()
        for key, vals in overlay_series.items():
            st = INDICATOR_STYLES.get(key)
            if st is None or not st.show_in_legend or key in seen:
                continue
            seen.add(key)
            latest = self._latest_value(vals)
            val_txt = f": {format_price_label(latest)}" if latest is not None else ""
            parts.append(
                f"<span style='color:{st.color};'>{st.legend_symbol} {st.label}{val_txt}</span>"
            )

        if fib_zone is not None and fib_zone[1] > fib_zone[0]:
            st = INDICATOR_STYLES["fib_golden_zone"]
            parts.append(
                f"<span style='color:{st.color};'>{st.legend_symbol} {st.label}: "
                f"{format_price_label(fib_zone[0])}–{format_price_label(fib_zone[1])}</span>"
            )

        for key, _lbl, price in horizontal_levels:
            st = INDICATOR_STYLES.get(key)
            if st is None or not st.show_in_legend or key in seen:
                continue
            seen.add(key)
            parts.append(
                f"<span style='color:{st.color};'>{st.legend_symbol} {st.label}: "
                f"{format_price_label(price)}</span>"
            )

        self._lbl_legend.setText("&nbsp;&nbsp;&nbsp;".join(parts))
        self._position_legend()

    def update_dynamic_overlays(
        self,
        overlay_series: dict[str, Sequence[float | None]],
        *,
        fib_zone: tuple[float, float] | None = None,
        horizontal_levels: Sequence[tuple[str, str, float]] = (),
        group_id: str = "",
        generation: int | None = None,
    ) -> None:
        """Reconstruye o actualiza en su sitio los overlays del grupo activo con 0 duplicados/fugas."""
        if generation is not None and generation < self._context_generation:
            return

        has_fib = fib_zone is not None and fib_zone[1] > fib_zone[0]
        norm_levels = tuple(
            (k, lbl, float(val))
            for k, lbl, val in horizontal_levels
            if val is not None and math.isfinite(val) and val > 0.0
        )

        desired_keys: set[str] = {k for k, v in overlay_series.items() if v}
        has_bb_fill = "bb_upper" in desired_keys and "bb_lower" in desired_keys
        if has_bb_fill:
            desired_keys.add("bb_fill")
        if has_fib:
            desired_keys.add("fib_golden_zone")
        for k, _lbl, _val in norm_levels:
            desired_keys.add(f"level:{k}")

        existing_keys = set(self._strategy_overlay_items.keys())
        group_changed = bool(group_id) and bool(self._last_overlay_group) and (
            group_id != self._last_overlay_group
        )
        if group_changed or desired_keys != existing_keys:
            self.clear_strategy_overlays()

        # 1) Curvas de series temporales (clipToView=True, z=Z_INDICATORS, pens pre-cacheados)
        for key, vals in overlay_series.items():
            if not vals:
                continue
            xs = [i for i, v in enumerate(vals) if v is not None]
            ys = [float(v) for v in vals if v is not None]
            item = self._strategy_overlay_items.get(key)
            if isinstance(item, pg.PlotDataItem):
                item.setData(xs, ys)
            else:
                st = self._style_for(key)
                curve = pg.PlotDataItem(
                    xs,
                    ys,
                    pen=self._pen_for(key),
                    name=st.label,
                )
                curve.setZValue(Z_INDICATORS)
                self._plot.addItem(curve)
                curve.setClipToView(True)
                self._strategy_overlay_items[key] = curve

        # 2) Relleno sutil entre Bandas de Bollinger (z=Z_FILL detrás de velas)
        if has_bb_fill and "bb_fill" not in self._strategy_overlay_items:
            u_item = self._strategy_overlay_items.get("bb_upper")
            l_item = self._strategy_overlay_items.get("bb_lower")
            if isinstance(u_item, pg.PlotDataItem) and isinstance(l_item, pg.PlotDataItem):
                fill_brush = self._indicator_brushes.get("bb_upper") or _build_alpha_brush(
                    INDICATOR_STYLES["bb_upper"].color, 20
                )
                fill_item = pg.FillBetweenItem(u_item, l_item, brush=fill_brush)
                fill_item.setZValue(Z_FILL)
                self._plot.addItem(fill_item)
                self._strategy_overlay_items["bb_fill"] = fill_item

        # 3) Zona Dorada Fibonacci (0.50–0.618) con relleno dorado suave (z=Z_FILL)
        if has_fib:
            assert fib_zone is not None
            fz = self._strategy_overlay_items.get("fib_golden_zone")
            if isinstance(fz, pg.LinearRegionItem):
                fz.setRegion(fib_zone)
            else:
                fib_brush = self._indicator_brushes.get("fib_golden_zone") or _build_alpha_brush(
                    INDICATOR_STYLES["fib_golden_zone"].color, 24
                )
                fz_new = pg.LinearRegionItem(
                    values=fib_zone,
                    orientation="horizontal",
                    movable=False,
                    brush=fib_brush,
                    pen=self._pen_for("fib_golden_zone"),
                )
                fz_new.setZValue(Z_FILL)
                self._plot.addItem(fz_new)
                self._strategy_overlay_items["fib_golden_zone"] = fz_new

        # 4) Niveles horizontales (Fibonacci 0.382/0.50/0.618/0.786 y Pivotes) a z=Z_INDICATORS
        for k, lbl, price in norm_levels:
            reg_key = f"level:{k}"
            st = self._style_for(k)
            tag_text = f"{lbl or st.label} {format_price_label(price)}"
            existing = self._strategy_overlay_items.get(reg_key)
            if isinstance(existing, pg.InfiniteLine):
                existing.setValue(price)
                existing.label.setFormat(tag_text)
            else:
                hline = pg.InfiniteLine(
                    pos=price,
                    angle=0,
                    movable=False,
                    pen=self._pen_for(k),
                    label=tag_text,
                    labelOpts={
                        "position": 0.94,
                        "color": st.color,
                        "fill": CHART_LABEL_BG_RGBA,
                    },
                )
                hline.setZValue(Z_INDICATORS)
                self._plot.addItem(hline)
                self._strategy_overlay_items[reg_key] = hline

        self._last_overlay_group = group_id
        self._last_overlay_keys = frozenset(overlay_series.keys())
        self._last_fib_zone = fib_zone if has_fib else None
        self._last_hlevels = norm_levels
        self._refresh_legend(
            overlay_series,
            fib_zone=fib_zone if has_fib else None,
            horizontal_levels=norm_levels,
        )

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
        horizontal_levels: Sequence[tuple[str, str, float]] = (),
        group_id: str = "",
        generation: int | None = None,
    ) -> None:
        if generation is not None and generation < self._context_generation:
            return

        had_candles = bool(self._candles)
        new_candles = list(candles)
        series_key = (
            (new_candles[0].symbol.upper(), new_candles[0].timeframe)
            if new_candles
            else None
        )
        closed_count = sum(1 for c in new_candles if c.is_closed)
        eff_series = (
            overlay_series
            if overlay_series is not None
            else {"ema_20": ema_fast, "ema_50": ema_slow}
        )
        current_overlay_keys = frozenset(eff_series.keys())
        norm_levels = tuple(
            (k, lbl, float(val))
            for k, lbl, val in horizontal_levels
            if val is not None and math.isfinite(val) and val > 0.0
        )
        structure_changed = (
            force_focus
            or not had_candles
            or series_key != self._last_series_key
            or closed_count != self._last_closed_count
            or (group_id and group_id != self._last_overlay_group)
            or current_overlay_keys != self._last_overlay_keys
            or fib_zone != self._last_fib_zone
            or norm_levels != self._last_hlevels
        )

        # Throttling intravela: máx ~12 FPS cuando solo cambia el último precio
        now = time.monotonic()
        if not structure_changed and (now - self._last_intrabar_paint_ts) < self._min_intrabar_interval_s:
            return
        self._last_intrabar_paint_ts = now

        if series_key != self._last_series_key and self._last_series_key is not None:
            self.clear_strategy_overlays()

        self._candles = new_candles
        self._time_axis.set_timestamps([c.open_time_ms for c in self._candles])
        self._candles_item.set_candles(self._candles)

        # Overlays pesados solo se actualizan al cierre de vela o cambio de par/TF/grupo
        if structure_changed:
            self._last_closed_count = closed_count
            if self._candles:
                self.update_dynamic_overlays(
                    eff_series,
                    fib_zone=fib_zone,
                    horizontal_levels=norm_levels,
                    group_id=group_id,
                    generation=generation,
                )
            else:
                self.clear_strategy_overlays()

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
        if not self._levels_is_position and self._show_levels:
            self._apply_levels_visibility(last_price)

        self._apply_bounds(self._candles)
        if force_focus or not had_candles or series_key != self._last_series_key:
            self._last_series_key = series_key
            self.fit_to_candles()
