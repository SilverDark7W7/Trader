"""Pestaña Gimnasio: práctica interactiva vela por vela sobre velas cacheadas (origin='gym')."""

from __future__ import annotations

from collections.abc import Callable
import threading

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.feeds.resampling import (
    INTRADAY_TIMEFRAMES,
    TIMEFRAME_INTERVAL_MS,
    resample_candles,
    timeframe_display_label,
)
from trader.adapters.ui.chart_widget import LiveChartWidget, format_price_label
from trader.adapters.ui.icons import app_icon, app_pixmap
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BG_DARK,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from trader.adapters.ui.trade_levels_dialog import TradeLevelsDialog
from trader.adapters.ui.view_model import MarketViewModel
from trader.application.gym_service import GymService, GymStepResult
from trader.config import StrategiesCatalog, UiPreferences, load_strategies_catalog
from trader.domain.engine.indicators import (
    IncrementalBollinger,
    IncrementalEMA,
    IncrementalKeltner,
    IncrementalVWAP,
    RollingMean,
)
from trader.domain.journal.levels import compute_sl_from_atr, compute_tp_from_rr
from trader.domain.journal.risk_advisor import RiskContext
from trader.domain.models import Candle, MarketType, Side, SignalStage
from trader.domain.regime.classifier import MarketRegime
from trader.domain.strategies.protocol import ChartOverlay, OverlayKind
from trader.domain.strategies.recommender import (
    GroupMetadata,
    RecommendationStatus,
    StrategyRecommender,
)


class GymWidget(QWidget):
    """Simulador interactivo paso a paso (vela futura oculta, auto-cierre SL/TP, origin='gym')."""

    request_open_gym_journal = Signal()
    _candles_fetched = Signal(str, str, str, list, str)

    def __init__(
        self,
        gym_service: GymService,
        vm: MarketViewModel,
        *,
        catalog: StrategiesCatalog | None = None,
        prefs: UiPreferences | None = None,
        fetch_candles_cb: Callable[[str, str], list[Candle]] | None = None,
        cache_candles_cb: Callable[[list[Candle]], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._gym = gym_service
        self._vm = vm
        self._catalog = catalog or load_strategies_catalog()
        self._prefs = (prefs or UiPreferences()).normalized()
        self._fetch_candles_cb = fetch_candles_cb
        self._cache_candles_cb = cache_candles_cb
        self._fetching: bool = False
        self._planned_sl_tp: tuple[Side, float, float] | None = None
        self._playing = False
        self._last_combo_rec_key: tuple[str, str, str] | None = None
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
                for g in self._catalog.groups
            )
        )
        self._candles_fetched.connect(self._on_candles_fetched, Qt.ConnectionType.QueuedConnection)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(700)
        self._play_timer.timeout.connect(self._on_play_tick)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # Barra superior compacta en 2 filas (evita inflar minimumSizeHint en X11)
        bar = QFrame()
        bar.setObjectName("Panel")
        bar.setMinimumWidth(0)
        b_root = QVBoxLayout(bar)
        b_root.setContentsMargins(12, 8, 12, 8)
        b_root.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        ico = QLabel()
        ico.setPixmap(app_pixmap("gym", ACCENT_CYAN, 20))
        lbl_t = QLabel("Modo Gimnasio")
        lbl_t.setObjectName("Title")

        self._lbl_session_badge = QLabel(f"{self._vm.active_symbol} · Velas {self._vm.active_timeframe}")
        self._lbl_session_badge.setStyleSheet(
            f"color: {ACCENT_CYAN}; background-color: rgba(56, 189, 248, 0.14); "
            f"border: 1px solid {ACCENT_CYAN}; border-radius: 6px; padding: 3px 9px; font-weight: 800;"
        )

        self._cmb_tf = QComboBox()
        self._cmb_tf.setToolTip("Elige la temporalidad de velas con la que quieres entrenar en el Gimnasio.")
        for tf in INTRADAY_TIMEFRAMES:
            self._cmb_tf.addItem(timeframe_display_label(tf), tf)
        idx_tf = self._cmb_tf.findData(self._vm.active_timeframe)
        if idx_tf >= 0:
            self._cmb_tf.setCurrentIndex(idx_tf)
        self._cmb_tf.currentIndexChanged.connect(self._on_tf_selection_changed)

        self._cmb_group = QComboBox()
        self._cmb_group.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._cmb_group.setMinimumContentsLength(14)
        for g in self._catalog.groups:
            if g.tier == "core":
                self._cmb_group.addItem(g.name, g.id)
        self._cmb_group.currentIndexChanged.connect(self._on_group_selection_changed)

        self._btn_load = QPushButton(" Cargar sesión")
        self._btn_load.setIcon(app_icon("reset", ACCENT_CYAN))
        self._btn_load.setStyleSheet(
            f"background-color: rgba(56, 189, 248, 0.16); color: {ACCENT_CYAN}; "
            f"border: 1px solid {ACCENT_CYAN}; font-weight: 800;"
        )
        self._btn_load.clicked.connect(self.load_current_asset_session)

        self._btn_toggle_guide = QPushButton(" Ocultar guía")
        self._btn_toggle_guide.setCheckable(True)
        self._btn_toggle_guide.setChecked(True)
        self._btn_toggle_guide.setToolTip("Muestra u oculta la explicación rápida de cómo usar el Modo Gimnasio.")
        self._btn_toggle_guide.toggled.connect(self._on_toggle_guide)

        self._lbl_remaining = QLabel("Sin sesión")
        self._lbl_remaining.setObjectName("Muted")

        row1.addWidget(ico)
        row1.addWidget(lbl_t)
        row1.addWidget(self._lbl_session_badge)
        row1.addWidget(self._cmb_tf)
        row1.addWidget(self._cmb_group, 1)
        row1.addWidget(self._btn_load)
        row1.addWidget(self._btn_toggle_guide)
        row1.addWidget(self._lbl_remaining)
        b_root.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self._btn_step = QPushButton(" +1 Vela")
        self._btn_step.setToolTip("Revela exactamente 1 vela futura más para ver qué hizo el precio.")
        self._btn_step.clicked.connect(self.step_one)
        self._btn_play = QPushButton(" Reproducir")
        self._btn_play.setToolTip("Avanza velas automáticamente y se pausa solo al detectar una alerta o al cerrar tu trade.")
        self._btn_play.clicked.connect(self.toggle_play)
        self._cmb_speed = QComboBox()
        for label, ms in (("0.5×", 1200), ("1×", 700), ("2×", 350), ("4×", 160)):
            self._cmb_speed.addItem(label, ms)
        self._cmb_speed.setCurrentIndex(1)
        self._cmb_speed.currentIndexChanged.connect(self._on_speed_changed)

        self._btn_skip = QPushButton(" Saltar a próxima alerta")
        self._btn_skip.setIcon(app_icon("alerts", COLOR_AMBER))
        self._btn_skip.setToolTip(
            "Avanza rápido por las velas aburridas y se detiene automáticamente cuando la estrategia marca CASI LISTO o CONFIRMADA."
        )
        self._btn_skip.setStyleSheet(
            f"background-color: rgba(245, 158, 11, 0.16); color: {COLOR_AMBER}; "
            f"border: 1px solid {COLOR_AMBER}; font-weight: 800;"
        )
        self._btn_skip.clicked.connect(self.skip_to_signal)

        row2.addWidget(self._btn_step)
        row2.addWidget(self._btn_play)
        row2.addWidget(self._cmb_speed)
        row2.addWidget(self._btn_skip)
        row2.addStretch(1)
        b_root.addLayout(row2)
        root.addWidget(bar)

        # Tarjeta didáctica fácil de entender (con ancho mínimo 0 para no trabar ventana)
        self._guide_card = QFrame()
        self._guide_card.setObjectName("Card")
        self._guide_card.setMinimumWidth(0)
        self._guide_card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self._guide_card.setStyleSheet(
            f"QFrame#Card {{ background-color: rgba(56, 189, 248, 0.08); "
            f"border: 1px solid {ACCENT_CYAN}; border-radius: 8px; }}"
        )
        g_lay = QVBoxLayout(self._guide_card)
        g_lay.setContentsMargins(12, 8, 12, 8)
        g_lay.setSpacing(4)
        lbl_g_hdr = QLabel("¿Cómo funciona el Modo Gimnasio? (Entrena sin arriesgar dinero ni manchar tu Diario)")
        lbl_g_hdr.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 800; background: transparent;")
        lbl_g_steps = QLabel(
            "1. Pulsa 'Cargar sesión': toma velas pasadas del par actual y ESCONDE el futuro.\n"
            "2. Pulsa '+1 Vela', 'Reproducir' o 'Saltar a próxima alerta': el gráfico avanza y se frena cuando aparece una posible señal.\n"
            "3. Decide tú: pulsa 'Entrar Compra' / 'Entrar Venta' (puedes personalizar riesgo con 'Ajustar SL/TP') o 'Pasar' anotando por qué no entras.\n"
            "4. Avanza velas para ver el resultado: cuando el precio toque tu SL o TP se cierra solo y guarda tu práctica aparte (carril Gimnasio). "
            "Si quieres empezar desde cero, usa 'Resetear Modo Gimnasio' en Configuración."
        )
        lbl_g_steps.setWordWrap(True)
        lbl_g_steps.setMinimumWidth(0)
        lbl_g_steps.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lbl_g_steps.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
        g_lay.addWidget(lbl_g_hdr)
        g_lay.addWidget(lbl_g_steps)
        root.addWidget(self._guide_card)

        # Cuerpo: Gráfico Replay (izquierda) + Panel de Decisión scrollable (derecha)
        body = QHBoxLayout()
        body.setSpacing(10)

        chart_frame = QFrame()
        chart_frame.setObjectName("Panel")
        chart_frame.setMinimumWidth(0)
        cf_lay = QVBoxLayout(chart_frame)
        cf_lay.setContentsMargins(8, 8, 8, 8)
        self._chart = LiveChartWidget()
        cf_lay.addWidget(self._chart, 1)
        body.addWidget(chart_frame, 1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setFixedWidth(300)
        right_scroll.setStyleSheet(f"QScrollArea {{ background-color: {BG_DARK}; border: none; }}")

        right = QFrame()
        right.setObjectName("Panel")
        right.setMinimumWidth(0)
        r_lay = QVBoxLayout(right)
        r_lay.setContentsMargins(12, 10, 12, 12)
        r_lay.setSpacing(8)

        self._lbl_stage = QLabel("CARGA UNA SESIÓN")
        self._lbl_stage.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_stage.setStyleSheet(
            f"color: {ACCENT_CYAN}; background-color: #0f172a; border: 1px solid #263244; "
            "border-radius: 8px; padding: 10px; font-weight: 900; font-size: 16px;"
        )
        r_lay.addWidget(self._lbl_stage)

        self._lbl_mentor = QLabel(
            "Pulsa 'Cargar sesión' para practicar sobre las velas cacheadas del activo actual. "
            "Los trades se guardan aparte con origin='gym'."
        )
        self._lbl_mentor.setWordWrap(True)
        self._lbl_mentor.setStyleSheet(f"color: {TEXT_PRIMARY};")
        r_lay.addWidget(self._lbl_mentor)

        self._lbl_position = QLabel("Sin posición abierta en Gimnasio.")
        self._lbl_position.setWordWrap(True)
        self._lbl_position.setStyleSheet(
            f"color: {TEXT_MUTED}; background-color: #0f172a; border: 1px solid #263244; "
            "border-radius: 6px; padding: 8px;"
        )
        r_lay.addWidget(self._lbl_position)

        self._btn_levels = QPushButton(" Ajustar SL/TP (Modal)")
        self._btn_levels.setIcon(app_icon("shield", ACCENT_CYAN))
        self._btn_levels.clicked.connect(self._open_levels_modal)
        r_lay.addWidget(self._btn_levels)

        self._btn_buy = QPushButton(" Entrar Compra")
        self._btn_buy.setIcon(app_icon("buy", COLOR_GREEN))
        self._btn_buy.setStyleSheet(
            f"QPushButton {{ background-color: rgba(16, 185, 129, 0.22); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; font-weight: 800; padding: 8px; }} "
            "QPushButton:disabled { background-color: #111827; color: #475569; "
            "border: 1px solid #1e293b; }"
        )
        self._btn_buy.clicked.connect(lambda: self.enter_trade(Side.BUY))

        self._btn_sell = QPushButton(" Entrar Venta")
        self._btn_sell.setIcon(app_icon("sell", COLOR_RED))
        self._btn_sell.setStyleSheet(
            f"QPushButton {{ background-color: rgba(239, 68, 68, 0.22); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; font-weight: 800; padding: 8px; }} "
            "QPushButton:disabled { background-color: #111827; color: #475569; "
            "border: 1px solid #1e293b; }"
        )
        self._btn_sell.clicked.connect(lambda: self.enter_trade(Side.SELL))

        self._btn_close = QPushButton(" Cerrar posición actual")
        self._btn_close.setIcon(app_icon("close", COLOR_AMBER))
        self._btn_close.setStyleSheet(
            f"QPushButton {{ background-color: rgba(245, 158, 11, 0.20); color: {COLOR_AMBER}; "
            f"border: 1px solid {COLOR_AMBER}; font-weight: 800; padding: 8px; }} "
            "QPushButton:disabled { background-color: #111827; color: #475569; "
            "border: 1px solid #1e293b; }"
        )
        self._btn_close.clicked.connect(self.close_open_trade)
        self._btn_close.setEnabled(False)

        r_lay.addWidget(self._btn_buy)
        r_lay.addWidget(self._btn_sell)
        r_lay.addWidget(self._btn_close)

        # Pasar (anotar por qué)
        self._inp_pass = QLineEdit()
        self._inp_pass.setPlaceholderText("Motivo para pasar (ej. contra MTF, poco volumen)...")
        self._btn_pass = QPushButton(" Pasar (anotar motivo)")
        self._btn_pass.clicked.connect(self.pass_current)
        r_lay.addWidget(self._inp_pass)
        r_lay.addWidget(self._btn_pass)

        # Resumen de la sesión de práctica + acceso directo al Diario (Carril Gimnasio)
        self._lbl_summary = QLabel("Sesión: 0 trades · 0.00R · 0 pasadas")
        self._lbl_summary.setWordWrap(True)
        self._lbl_summary.setStyleSheet(
            f"color: {TEXT_MUTED}; background-color: #0f172a; border: 1px solid #263244; "
            "border-radius: 6px; padding: 8px; font-weight: 700;"
        )
        self._btn_open_gym_journal = QPushButton(" Ver prácticas en Diario")
        self._btn_open_gym_journal.setIcon(app_icon("journal", ACCENT_CYAN))
        self._btn_open_gym_journal.setToolTip(
            "Abre el Diario filtrado automáticamente en el carril 'Gimnasio (Replay)' para auditar tus prácticas."
        )
        self._btn_open_gym_journal.clicked.connect(self.request_open_gym_journal.emit)
        r_lay.addStretch(1)
        r_lay.addWidget(self._lbl_summary)
        r_lay.addWidget(self._btn_open_gym_journal)
        right_scroll.setWidget(right)
        body.addWidget(right_scroll, 0)
        root.addLayout(body, 1)

        self._set_controls_enabled(False)
        self._refresh_group_combo_recommendations()

    def _current_market(self) -> MarketType:
        cur = self._gym.current_candle()
        if cur is not None:
            return cur.market
        live = self._vm.active_candles()
        if live:
            return live[-1].market
        return MarketType.CRYPTO

    def _refresh_group_combo_recommendations(self) -> None:
        """Colorea cada estrategia en el select de Gimnasio (verde=recomendada, ámbar=cautela, rojo=no recomendada)."""
        market = self._current_market()
        tf = str(self._cmb_tf.currentData() or self._vm.active_timeframe)
        ctx = self._gym.last_context if self._gym.active else self._vm.strategy_context
        regime_str = ctx.regime.lower() if ctx is not None else MarketRegime.TRENDING.value
        rec_key = (market.value, tf, regime_str)
        if rec_key == self._last_combo_rec_key:
            return
        self._last_combo_rec_key = rec_key

        try:
            regime_enum = MarketRegime(regime_str)
        except ValueError:
            regime_enum = MarketRegime.TRENDING

        has_real_vol = market is MarketType.CRYPTO
        ranked = self._group_recommender.recommend_all(
            market=market,
            has_real_volume=has_real_vol,
            timeframe=tf,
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

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self._btn_step,
            self._btn_play,
            self._btn_skip,
            self._btn_levels,
            self._btn_buy,
            self._btn_sell,
            self._btn_pass,
        ):
            w.setEnabled(enabled)

    def pause_playback(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self._btn_play.setText(" Reproducir")

    def _on_toggle_guide(self, visible: bool) -> None:
        self._guide_card.setVisible(visible)
        self._btn_toggle_guide.setText(" Ocultar guía" if visible else " ¿Cómo funciona?")

    def reset_view(self) -> None:
        """Limpia por completo la vista y el gráfico tras resetear el Modo Gimnasio."""
        self.pause_playback()
        self._gym.reset_session()
        self._planned_sl_tp = None
        self._set_controls_enabled(False)
        self._btn_close.setEnabled(False)
        self._chart.bump_context_generation()
        self._chart.clear_strategy_overlays()
        self._chart.set_price_levels(None, None, None, is_position=False)
        self._chart.update_chart([], [], [], [], force_focus=True)
        self._lbl_remaining.setText("Sin sesión")
        self._lbl_stage.setText("CARGA UNA SESIÓN")
        self._lbl_stage.setStyleSheet(
            f"color: {ACCENT_CYAN}; background-color: #0f172a; border: 1px solid #263244; "
            "border-radius: 8px; padding: 10px; font-weight: 900; font-size: 16px;"
        )
        self._lbl_mentor.setText(
            "Modo Gimnasio reiniciado. Paso 1: pulsa 'Cargar sesión' arriba para empezar a practicar."
        )
        self._lbl_position.setStyleSheet(
            f"color: {TEXT_MUTED}; background-color: #0f172a; border: 1px solid #263244; "
            "border-radius: 6px; padding: 8px;"
        )
        self._lbl_position.setText("Sin posición abierta en Gimnasio.")
        self._btn_buy.setText(" Entrar Compra")
        self._btn_sell.setText(" Entrar Venta")
        self._lbl_summary.setText("Sesión: 0 trades · 0.00R · 0 pasadas")

    def _on_tf_selection_changed(self) -> None:
        tf = str(self._cmb_tf.currentData() or self._vm.active_timeframe)
        self._lbl_session_badge.setText(f"{self._vm.active_symbol} · Velas {tf}")
        self._refresh_group_combo_recommendations()

    def _on_group_selection_changed(self) -> None:
        gid = str(self._cmb_group.currentData() or "impulso_rapido")
        if not self._gym.active:
            return
        self._gym.set_active_group(gid)
        self._chart.bump_context_generation()
        self._chart.clear_strategy_overlays()
        self._refresh_view()

    def on_page_entered(self) -> None:
        """Sincroniza par/temporalidad desde En Vivo cuando no hay sesión y garantiza repintado limpio."""
        if not self._gym.active:
            self._cmb_tf.blockSignals(True)
            idx_tf = self._cmb_tf.findData(self._vm.active_timeframe)
            if idx_tf >= 0:
                self._cmb_tf.setCurrentIndex(idx_tf)
            self._cmb_tf.blockSignals(False)

            self._cmb_group.blockSignals(True)
            idx_g = self._cmb_group.findData(self._vm.active_group_id)
            if idx_g >= 0:
                self._cmb_group.setCurrentIndex(idx_g)
            self._cmb_group.blockSignals(False)

            self._lbl_session_badge.setText(
                f"{self._vm.active_symbol} · Velas {self._vm.active_timeframe}"
            )
        else:
            self._chart.ensure_visible_repaint()
        self._refresh_group_combo_recommendations()

    def _finish_start_session(self, sym: str, tf: str, rem: int) -> None:
        self._planned_sl_tp = None
        self._lbl_session_badge.setText(f"{sym} · Velas {tf}")
        self._chart.bump_context_generation()
        self._chart.reset_series_focus(clear_overlays=True)
        self._set_controls_enabled(True)
        self._lbl_remaining.setText(f"{rem} velas ocultas")
        self._refresh_view(force_focus=True)
        self._chart.ensure_visible_repaint()

    def _on_candles_fetched(
        self,
        sym: str,
        tf: str,
        gid: str,
        candles: list[Candle],
        error_msg: str,
    ) -> None:
        self._fetching = False
        self._btn_load.setEnabled(True)
        self._btn_load.setText(" Cargar sesión")
        if error_msg or len(candles) < 25:
            self._lbl_mentor.setText(
                error_msg
                or f"No se pudieron obtener suficientes velas cerradas para {sym} {tf} (recibidas: {len(candles)})."
            )
            return
        if self._cache_candles_cb is not None:
            self._cache_candles_cb(candles)
        try:
            rem = self._gym.start_session(symbol=sym, timeframe=tf, group_id=gid, candles=candles)
        except ValueError as exc:
            self._lbl_mentor.setText(str(exc))
            return
        self._finish_start_session(sym, tf, rem)

    def load_current_asset_session(self) -> None:
        if self._fetching:
            return
        self.pause_playback()
        gid = str(self._cmb_group.currentData() or self._vm.active_group_id)
        sym = self._vm.active_symbol
        tf = str(self._cmb_tf.currentData() or self._vm.active_timeframe)
        self._lbl_session_badge.setText(f"{sym} · Velas {tf}")

        # 1) Intentar desde caché SQLite para (sym, tf)
        try:
            rem = self._gym.start_session(symbol=sym, timeframe=tf, group_id=gid)
            self._finish_start_session(sym, tf, rem)
            return
        except ValueError:
            pass

        # 2) Fallback: velas ya cargadas en memoria en 'En Vivo' (misma TF o remuestreable hacia arriba)
        live_closed = [c for c in self._vm.active_candles() if c.is_closed]
        candidate_candles: list[Candle] = []
        if live_closed:
            if tf == self._vm.active_timeframe:
                candidate_candles = live_closed
            else:
                src_ms = TIMEFRAME_INTERVAL_MS.get(self._vm.active_timeframe, 0)
                dst_ms = TIMEFRAME_INTERVAL_MS.get(tf, 0)
                if src_ms > 0 and dst_ms > src_ms and dst_ms % src_ms == 0:
                    candidate_candles = [
                        c
                        for c in resample_candles(live_closed, tf, dst_ms)
                        if c.is_closed
                    ]

        # Si hay suficientes velas en memoria (>=120, o >=25 sin conexión), arrancar al instante.
        # Si son pocas por remuestreo y tenemos conexión, preferir descargar 500 velas reales.
        min_in_memory = 120 if (self._fetch_candles_cb is not None and tf != self._vm.active_timeframe) else 25
        if len(candidate_candles) >= min_in_memory:
            if self._cache_candles_cb is not None:
                self._cache_candles_cb(candidate_candles)
            rem = self._gym.start_session(
                symbol=sym,
                timeframe=tf,
                group_id=gid,
                candles=candidate_candles,
            )
            self._finish_start_session(sym, tf, rem)
            return

        # 3) Fallback automático: descargar velas históricas en hilo secundario sin bloquear Qt
        if self._fetch_candles_cb is not None:
            self._fetching = True
            self._btn_load.setEnabled(False)
            self._btn_load.setText(" Cargando...")
            self._lbl_mentor.setText(f"Descargando velas históricas de {sym} {tf} en segundo plano...")

            def _worker() -> None:
                try:
                    fetched = self._fetch_candles_cb(sym, tf)
                    closed = [c for c in fetched if c.is_closed]
                    if len(closed) < 25 and len(candidate_candles) >= 25:
                        closed = candidate_candles
                    self._candles_fetched.emit(sym, tf, gid, closed, "")
                except Exception as exc:
                    if len(candidate_candles) >= 25:
                        self._candles_fetched.emit(sym, tf, gid, candidate_candles, "")
                    else:
                        self._candles_fetched.emit(
                            sym,
                            tf,
                            gid,
                            [],
                            f"No se pudieron descargar velas de {sym} {tf}: {exc}",
                        )

            threading.Thread(target=_worker, name="trader-gym-fetch", daemon=True).start()
            return

        if len(candidate_candles) >= 25:
            if self._cache_candles_cb is not None:
                self._cache_candles_cb(candidate_candles)
            rem = self._gym.start_session(
                symbol=sym,
                timeframe=tf,
                group_id=gid,
                candles=candidate_candles,
            )
            self._finish_start_session(sym, tf, rem)
            return

        self._lbl_mentor.setText(
            f"No hay suficientes velas cerradas en caché para {sym} {tf}. "
            "Cambia la temporalidad arriba a la misma de 'En Vivo' o corre un backtest para cachearla."
        )

    def _on_speed_changed(self) -> None:
        ms = self._cmb_speed.currentData()
        if isinstance(ms, int):
            self._play_timer.setInterval(ms)

    def toggle_play(self) -> None:
        if not self._gym.active:
            return
        if self._playing:
            self.pause_playback()
        else:
            self._playing = True
            self._btn_play.setText(" Pausar")
            self._play_timer.start()

    def _on_play_tick(self) -> None:
        res = self.step_one()
        if res.finished or res.closed_trade is not None:
            self.pause_playback()
        elif res.signal is not None and res.signal.stage in (
            SignalStage.PREPARING,
            SignalStage.CONFIRMED,
        ):
            self.pause_playback()

    def step_one(self) -> GymStepResult:
        res = self._gym.step_one()
        self._refresh_view(step=res)
        return res

    def skip_to_signal(self) -> GymStepResult:
        self.pause_playback()
        res = self._gym.skip_to_next_signal()
        self._refresh_view(step=res)
        return res

    def _open_levels_modal(self) -> None:
        candle = self._gym.current_candle()
        if candle is None:
            return
        sig = self._gym.last_signal
        ctx = self._gym.last_context
        open_t = self._gym.open_trade
        atr = float(sig.indicators.get("atr", 0.0)) if sig is not None else 0.0

        if open_t is not None:
            side = open_t.side
            entry_p = open_t.entry_price
            sl = open_t.stop_loss
            tp = open_t.take_profit
            is_open = True
            orig_sl = float(open_t.indicators_snapshot.get("original_sl", open_t.stop_loss))
        else:
            side = sig.side if (sig is not None and sig.side is not None) else Side.BUY
            entry_p = candle.close
            if self._planned_sl_tp is not None and self._planned_sl_tp[0] is side:
                sl, tp = self._planned_sl_tp[1], self._planned_sl_tp[2]
            else:
                sl = compute_sl_from_atr(side, entry_p, atr, self._prefs.default_sl_atr_mult)
                tp = compute_tp_from_rr(
                    side, entry_p, sl, self._prefs.default_rr_risk, self._prefs.default_rr_reward
                )
            is_open = False
            orig_sl = sl

        dlg = TradeLevelsDialog(
            symbol=candle.symbol,
            side=side,
            entry_price=entry_p,
            stop_loss=sl,
            take_profit=tp,
            atr=atr,
            is_open_trade=is_open,
            current_price=candle.close,
            prefs=self._prefs,
            original_sl=orig_sl,
            risk_context=RiskContext(
                regime=ctx.regime if ctx is not None else "unknown",
                mtf_trend=ctx.mtf_direction if ctx is not None else "neutral",
                strategy_group_id=ctx.group_id if ctx is not None else "impulso_rapido",
                timeframe=candle.timeframe,
            ),
            parent=self,
        )
        try:
            if dlg.exec():
                new_sl, new_tp, *_ = dlg.result_levels()
                if is_open:
                    try:
                        self._gym.update_open_trade_levels(
                            stop_loss=new_sl,
                            take_profit=new_tp,
                            lock_sl_widening=dlg.lock_sl_widening_checked(),
                        )
                    except ValueError as exc:
                        self._lbl_position.setText(str(exc))
                else:
                    self._planned_sl_tp = (side, new_sl, new_tp)
                    self._lbl_position.setText(
                        f"Niveles listos ({side.value.upper()}): "
                        f"SL {format_price_label(new_sl)} · TP {format_price_label(new_tp)}"
                    )
                self._refresh_view()
        finally:
            dlg.deleteLater()

    def enter_trade(self, side: Side) -> None:
        if not self._gym.active:
            return
        self.pause_playback()
        sl = tp = None
        if self._planned_sl_tp is not None and self._planned_sl_tp[0] is side:
            sl, tp = self._planned_sl_tp[1], self._planned_sl_tp[2]
        try:
            self._gym.enter_trade(
                side,
                stop_loss=sl,
                take_profit=tp,
                rr_risk=self._prefs.default_rr_risk,
                rr_reward=self._prefs.default_rr_reward,
                sl_atr_mult=self._prefs.default_sl_atr_mult,
            )
            self._planned_sl_tp = None
        except RuntimeError as exc:
            self._lbl_position.setText(str(exc))
        self._refresh_view()

    def close_open_trade(self) -> None:
        closed = self._gym.close_open_trade()
        if closed is not None:
            self._lbl_position.setText(
                f"Cerrada manualmente: {closed.r_multiple or 0.0:+.2f}R "
                f"(MAE {closed.mae_r or 0.0:.2f}R · MFE {closed.mfe_r or 0.0:.2f}R)"
            )
        self._refresh_view()

    def pass_current(self) -> None:
        note = self._gym.pass_signal(self._inp_pass.text())
        self._inp_pass.clear()
        self._lbl_position.setText(f"Pasada anotada: '{note.reason}'. Avanzando +1 vela...")
        self.step_one()

    def _compute_overlay_series(
        self,
        candles: list,
        overlay_keys: set[str],
    ) -> dict[str, list[float | None]]:
        out: dict[str, list[float | None]] = {}
        if not candles or not overlay_keys:
            return out
        if "ema_20" in overlay_keys:
            ema_f = IncrementalEMA(20)
            out["ema_20"] = [ema_f.update(c.close) for c in candles]
        if "ema_50" in overlay_keys:
            ema_s = IncrementalEMA(50)
            out["ema_50"] = [ema_s.update(c.close) for c in candles]
        if "sma_50" in overlay_keys:
            s50 = RollingMean(50)
            out["sma_50"] = [s50.update(c.close) for c in candles]
        if "sma_200" in overlay_keys:
            s200 = RollingMean(200)
            out["sma_200"] = [s200.update(c.close) for c in candles]
        if overlay_keys & {"bb_upper", "bb_mid", "bb_lower", "bollinger"}:
            bb = IncrementalBollinger(20, 2.0)
            u_v: list[float | None] = []
            m_v: list[float | None] = []
            l_v: list[float | None] = []
            for c in candles:
                res = bb.update(c.close)
                if res is None:
                    m_v.append(None); u_v.append(None); l_v.append(None)
                else:
                    m_v.append(res[0]); u_v.append(res[1]); l_v.append(res[2])
            out["bb_upper"] = u_v
            out["bb_mid"] = m_v
            out["bb_lower"] = l_v
        if overlay_keys & {"kc_upper", "kc_lower", "keltner"}:
            kc = IncrementalKeltner(20, 14, 1.5)
            ku_v: list[float | None] = []
            kl_v: list[float | None] = []
            for c in candles:
                res = kc.update(c.high, c.low, c.close)
                if res is None:
                    ku_v.append(None); kl_v.append(None)
                else:
                    ku_v.append(res[1]); kl_v.append(res[2])
            out["kc_upper"] = ku_v
            out["kc_lower"] = kl_v
        if "vwap" in overlay_keys:
            vw = IncrementalVWAP()
            out["vwap"] = [vw.update(c.open_time_ms, c.high, c.low, c.close, c.volume) for c in candles]
        return out

    def _refresh_view(self, step: GymStepResult | None = None, *, force_focus: bool = False) -> None:
        visible = self._gym.visible_candles()
        cur_gid = str(self._cmb_group.currentData() or "impulso_rapido")
        cfg = self._catalog.get(cur_gid)
        overlay_keys: set[str] = set(cfg.overlays) if cfg is not None else {"ema_20", "ema_50"}
        fib_zone: tuple[float, float] | None = None
        horizontal_levels: list[tuple[str, str, float]] = []
        ctx = self._gym.last_context
        if ctx is not None and ctx.group_id == cur_gid:
            for ov in ctx.overlays:
                if isinstance(ov, ChartOverlay):
                    if ov.kind is OverlayKind.ZONE and ov.value_low is not None and ov.value_high is not None:
                        fib_zone = (ov.value_low, ov.value_high)
                    elif ov.kind is OverlayKind.LEVEL and ov.value_low is not None:
                        horizontal_levels.append((ov.key, ov.label, ov.value_low))
                    else:
                        overlay_keys.add(ov.key)
        overlay_series = self._compute_overlay_series(visible, overlay_keys)
        self._chart.update_chart(
            visible,
            overlay_series.get("ema_20", []),
            overlay_series.get("ema_50", []),
            [],
            force_focus=force_focus,
            overlay_series=overlay_series,
            fib_zone=fib_zone,
            horizontal_levels=horizontal_levels,
            group_id=cur_gid,
            generation=self._chart.context_generation,
        )

        open_t = self._gym.open_trade
        if open_t is not None:
            self._chart.set_price_levels(
                open_t.entry_price,
                open_t.stop_loss,
                open_t.take_profit,
                is_position=True,
            )
            side_txt = "COMPRA" if open_t.side is Side.BUY else "VENTA"
            cur = self._gym.current_candle()
            cur_p = cur.close if cur is not None else open_t.entry_price
            direction = 1.0 if open_t.side is Side.BUY else -1.0
            diff = (cur_p - open_t.entry_price) * direction
            risk = abs(open_t.entry_price - open_t.stop_loss)
            r_float = (diff / risk) if risk > 0 else 0.0
            pct_float = (diff / open_t.entry_price) * 100.0 if open_t.entry_price > 0 else 0.0
            pos_col = COLOR_GREEN if r_float >= 0.0 else COLOR_RED
            pos_bg = "rgba(16, 185, 129, 0.14)" if r_float >= 0.0 else "rgba(239, 68, 68, 0.14)"
            tag = "GANANDO" if r_float >= 0.0 else "PERDIENDO"
            self._lbl_position.setStyleSheet(
                f"color: {pos_col}; background-color: {pos_bg}; "
                f"border: 1px solid {pos_col}; border-radius: 6px; padding: 8px; font-weight: 800;"
            )
            self._lbl_position.setText(
                f"POSICIÓN ABIERTA: {side_txt} @ {format_price_label(open_t.entry_price)}\n"
                f"{tag} {r_float:+.2f}R ({pct_float:+.2f}%) · Actual: {format_price_label(cur_p)}\n"
                f"SL {format_price_label(open_t.stop_loss)} · TP {format_price_label(open_t.take_profit)}\n"
                "(Avanza velas o pulsa 'Cerrar posición actual' para abrir otra)"
            )
            self._btn_buy.setEnabled(False)
            self._btn_sell.setEnabled(False)
            self._btn_buy.setText(" Posición ya abierta")
            self._btn_sell.setText(" Posición ya abierta")
            self._btn_buy.setToolTip("Ya tienes una posición abierta en Gimnasio. Ciérrala o avanza velas hasta SL/TP.")
            self._btn_sell.setToolTip("Ya tienes una posición abierta en Gimnasio. Ciérrala o avanza velas hasta SL/TP.")
            self._btn_close.setEnabled(True)
        else:
            self._lbl_position.setStyleSheet(
                f"color: {TEXT_MUTED}; background-color: #0f172a; border: 1px solid #263244; "
                "border-radius: 6px; padding: 8px;"
            )
            cur = self._gym.current_candle()
            if self._planned_sl_tp is not None and cur is not None:
                _p_side, p_sl, p_tp = self._planned_sl_tp
                self._chart.set_price_levels(cur.close, p_sl, p_tp, is_position=False)
            else:
                self._chart.set_price_levels(None, None, None, is_position=False)
            self._btn_buy.setEnabled(self._gym.active)
            self._btn_sell.setEnabled(self._gym.active)
            self._btn_buy.setText(" Entrar Compra")
            self._btn_sell.setText(" Entrar Venta")
            self._btn_buy.setToolTip("Abre una operación de COMPRA de práctica (origin='gym').")
            self._btn_sell.setToolTip("Abre una operación de VENTA de práctica (origin='gym').")
            self._btn_close.setEnabled(False)
            if step is not None and step.closed_trade is not None:
                ct = step.closed_trade
                self._lbl_position.setText(
                    f"Auto-cerrada por {step.hit_level}: {ct.r_multiple or 0.0:+.2f}R "
                    f"(MAE {ct.mae_r or 0.0:.2f}R · MFE {ct.mfe_r or 0.0:.2f}R)"
                )

        sig = self._gym.last_signal
        ctx = self._gym.last_context
        if sig is not None and sig.stage is SignalStage.CONFIRMED:
            st = "COMPRAR AHORA" if sig.side is Side.BUY else "VENDER AHORA"
            col = COLOR_GREEN if sig.side is Side.BUY else COLOR_RED
            self._lbl_stage.setText(f"{st} ({sig.confluences}/{sig.max_confluences})")
            self._lbl_stage.setStyleSheet(
                f"color: {col}; border: 2px solid {col}; border-radius: 8px; padding: 10px; font-weight: 900;"
            )
        elif sig is not None and sig.stage is SignalStage.PREPARING:
            st = "CASI LISTO · COMPRA" if sig.side is Side.BUY else "CASI LISTO · VENTA"
            self._lbl_stage.setText(f"{st} ({sig.confluences}/{sig.max_confluences})")
            self._lbl_stage.setStyleSheet(
                f"color: {COLOR_AMBER}; border: 2px solid {COLOR_AMBER}; border-radius: 8px; padding: 10px; font-weight: 900;"
            )
        else:
            self._lbl_stage.setText("ESPERA (REPLAY)")
            self._lbl_stage.setStyleSheet(
                f"color: {TEXT_MUTED}; border: 1px solid #263244; border-radius: 8px; padding: 10px; font-weight: 800;"
            )

        if ctx is not None and ctx.mentor_message:
            self._lbl_mentor.setText(f"Régimen: {ctx.regime.upper()} · {ctx.mentor_message}")
        elif sig is not None:
            self._lbl_mentor.setText(sig.reason)

        self._lbl_remaining.setText(f"{self._gym.remaining_bars} velas restantes")
        self._refresh_group_combo_recommendations()
        s = self._gym.session_summary()
        self._lbl_summary.setText(
            f"Sesión Gimnasio (origin='gym'): {s.total_trades} trades ({s.wins}G / {s.losses}P) · "
            f"Neto {s.total_r:+.2f}R (prom {s.avg_r:+.2f}R) · Pasadas: {s.passes_count}\n"
            f"MAE prom: {s.avg_mae_r:.2f}R · MFE prom: {s.avg_mfe_r:.2f}R"
        )
