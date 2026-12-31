"""Pestaña Backtest con sub-vistas: Backtest | Auto-Estudio | Aprendizaje (Fase 4)."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.adapters.ui.icons import app_icon, app_pixmap
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BG_DARK,
    BORDER_SUBTLE,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from trader.adapters.ui.view_model import MarketViewModel
from trader.application.backtest_service import compare_groups
from trader.application.learning_service import LearningService, TrainerHandleProtocol
from trader.application.self_study_service import SelfStudyService, StudyHandleProtocol
from trader.domain.backtest.models import BacktestConfig, BacktestResult
from trader.domain.engine.rules import EngineParams
from trader.domain.learning.models import TrainingOutcome, TuningProposal
from trader.domain.strategies.playbooks import CORE_GROUP_IDS
from trader.domain.study.walk_forward import StudyVerdict, WalkForwardReport


class _BacktestBridge(QObject):
    finished = Signal(list, str)
    failed = Signal(str)


class BacktestWidget(QWidget):
    """Agrupa Backtest Comparativo, Auto-Estudio Walk-Forward y Aprendizaje (Fase 4)."""

    study_completed = Signal()
    learning_updated = Signal()
    proposal_approved = Signal(object)  # TuningProposal

    def __init__(
        self,
        vm: MarketViewModel,
        db_path: Path,
        engine_params: EngineParams,
        backtest_config: BacktestConfig,
        group_names: dict[str, str] | None = None,
        study_service: SelfStudyService | None = None,
        learning_service: LearningService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._vm = vm
        self._db_path = db_path
        self._params = engine_params
        self._bt_cfg = backtest_config
        self._group_names = group_names or {}
        self._study_service = study_service
        self._learning_service = learning_service
        self._study_handle: StudyHandleProtocol | None = None
        self._train_handle: TrainerHandleProtocol | None = None
        self._running = False

        self._bridge = _BacktestBridge()
        self._bridge.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        self._bridge.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)

        self._study_poll_timer = QTimer(self)
        self._study_poll_timer.setInterval(120)
        self._study_poll_timer.timeout.connect(self._poll_study_subprocess)

        self._train_poll_timer = QTimer(self)
        self._train_poll_timer.setInterval(120)
        self._train_poll_timer.timeout.connect(self._poll_train_subprocess)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(6)

        self._tabs = QTabWidget()
        self._tabs.setMinimumSize(0, 0)
        self._tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._tabs.addTab(self._build_backtest_tab(), "Backtest")
        self._tabs.addTab(self._build_study_tab(), "Auto-Estudio")
        self._tabs.addTab(self._build_learning_tab(), "Aprendizaje (Fase 4)")
        self._tabs.currentChanged.connect(self._on_tab_changed)
        root_lay.addWidget(self._tabs, 1)

        self.refresh_learning_panel()

    def _build_backtest_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 4)
        lay.setSpacing(10)

        hdr_card = QFrame()
        hdr_card.setObjectName("Panel")
        hdr_card.setMinimumWidth(0)
        h_root = QVBoxLayout(hdr_card)
        h_root.setContentsMargins(14, 10, 14, 10)
        h_root.setSpacing(8)

        h_top = QHBoxLayout()
        h_top.setSpacing(10)
        ico = QLabel()
        ico.setPixmap(app_pixmap("backtest", ACCENT_CYAN, 22))
        col = QVBoxLayout()
        lbl_t = QLabel("Backtest Comparativo de los 5 Playbooks")
        lbl_t.setObjectName("Title")
        lbl_t.setMinimumWidth(0)
        self._lbl_sub = QLabel(
            "Evalúa los 5 grupos sobre el histórico local con comisiones, spread y MAE/MFE (sin bloquear Qt)."
        )
        self._lbl_sub.setObjectName("Muted")
        self._lbl_sub.setWordWrap(True)
        self._lbl_sub.setMinimumWidth(0)
        self._lbl_sub.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        col.addWidget(lbl_t)
        col.addWidget(self._lbl_sub)
        h_top.addWidget(ico)
        h_top.addLayout(col, 1)
        h_root.addLayout(h_top)

        h_btns = QHBoxLayout()
        h_btns.setSpacing(8)
        self._btn_run = QPushButton(" Comparar los 5 grupos")
        self._btn_run.setIcon(app_icon("confirm", COLOR_GREEN))
        self._btn_run.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.20); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; font-weight: 800;"
        )
        self._btn_run.clicked.connect(self.run_comparison)
        h_btns.addWidget(self._btn_run)
        h_btns.addStretch(1)
        h_root.addLayout(h_btns)
        lay.addWidget(hdr_card)

        self._lbl_status = QLabel(
            "Listo. Pulsa 'Comparar los 5 grupos' para evaluar el activo y temporalidad actuales."
        )
        self._lbl_status.setObjectName("Muted")
        self._lbl_status.setMinimumWidth(0)
        self._lbl_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self._lbl_status)

        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels(
            ["Grupo", "Trades", "Win Rate", "Profit Factor", "E[R]", "Max DD %", "Retorno %"]
        )
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        lay.addWidget(self._table, 1)
        return page

    def _build_study_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 4)
        lay.setSpacing(10)

        hdr = QFrame()
        hdr.setObjectName("Panel")
        hdr.setMinimumWidth(0)
        h_lay = QVBoxLayout(hdr)
        h_lay.setContentsMargins(14, 10, 14, 10)
        h_lay.setSpacing(8)

        lbl_t = QLabel("Auto-Estudio Walk-Forward Offline (Subproceso Aislado)")
        lbl_t.setObjectName("Title")
        lbl_s = QLabel(
            "Estudia las velas históricas cacheadas (70% estudio + 30% examen a ciegas, 0 llamadas a red) "
            "para validar qué Playbook y qué SL/TP (MAE/MFE) funcionan realmente."
        )
        lbl_s.setObjectName("Muted")
        lbl_s.setWordWrap(True)
        lbl_s.setMinimumWidth(0)
        lbl_s.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        h_lay.addWidget(lbl_t)
        h_lay.addWidget(lbl_s)

        b_row = QHBoxLayout()
        b_row.setSpacing(8)
        self._btn_study = QPushButton(" Auto-estudiar (Offline)")
        self._btn_study.setIcon(app_icon("shield", ACCENT_CYAN))
        self._btn_study.setStyleSheet(
            f"background-color: rgba(56, 189, 248, 0.18); color: {ACCENT_CYAN}; "
            f"border: 1px solid {ACCENT_CYAN}; font-weight: 800;"
        )
        self._btn_study.clicked.connect(self.start_self_study)

        self._btn_cancel_study = QPushButton(" Cancelar")
        self._btn_cancel_study.setIcon(app_icon("close", COLOR_RED))
        self._btn_cancel_study.clicked.connect(self.cancel_self_study)
        self._btn_cancel_study.hide()

        b_row.addWidget(self._btn_study)
        b_row.addWidget(self._btn_cancel_study)
        b_row.addStretch(1)
        h_lay.addLayout(b_row)
        lay.addWidget(hdr)

        self._study_progress = QProgressBar()
        self._study_progress.setRange(0, 100)
        self._study_progress.setValue(0)
        self._study_progress.setFixedHeight(10)
        self._study_progress.setTextVisible(False)
        self._study_progress.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {ACCENT_CYAN}; border-radius: 4px; }}"
        )
        self._study_progress.hide()
        lay.addWidget(self._study_progress)

        self._lbl_study_status = QLabel("Listo para ejecutar Auto-Estudio offline.")
        self._lbl_study_status.setObjectName("Muted")
        self._lbl_study_status.setMinimumWidth(0)
        self._lbl_study_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self._lbl_study_status)

        self._study_card = QFrame()
        self._study_card.setObjectName("Card")
        self._study_card.setMinimumWidth(0)
        self._study_card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self._study_card.setStyleSheet(
            f"QFrame#Card {{ background-color: rgba(16, 185, 129, 0.08); "
            f"border: 1px solid {ACCENT_CYAN}; border-radius: 8px; }}"
        )
        sc_lay = QVBoxLayout(self._study_card)
        sc_lay.setContentsMargins(14, 10, 14, 10)
        sc_lay.setSpacing(6)
        self._lbl_study_title = QLabel("Ficha de Conocimiento Aprendido")
        self._lbl_study_title.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-weight: 800; background: transparent;"
        )
        self._lbl_study_body = QLabel("")
        self._lbl_study_body.setWordWrap(True)
        self._lbl_study_body.setMinimumWidth(0)
        self._lbl_study_body.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_study_body.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
        sc_lay.addWidget(self._lbl_study_title)
        sc_lay.addWidget(self._lbl_study_body)
        self._study_card.hide()
        lay.addWidget(self._study_card)

        self._study_table = QTableWidget(0, 7)
        self._study_table.setHorizontalHeaderLabels(
            ["Grupo", "Veredicto", "Estudio (E[R])", "OOS (E[R])", "Bayes R", "PF OOS", "MAE/MFE ATR"]
        )
        self._study_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._study_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        lay.addWidget(self._study_table, 1)
        return page

    def _build_learning_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background-color: {BG_DARK}; border: none; }}")

        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(4, 6, 8, 12)
        lay.setSpacing(10)

        # 1) Estado del Cerebro y Drift
        brain_card = QFrame()
        brain_card.setObjectName("Panel")
        brain_card.setMinimumWidth(0)
        b_lay = QVBoxLayout(brain_card)
        b_lay.setContentsMargins(14, 10, 14, 10)
        b_lay.setSpacing(8)

        top_row = QHBoxLayout()
        lbl_bt = QLabel("Estado de la Membrana Adaptativa y Drift")
        lbl_bt.setObjectName("Title")
        self._lbl_drift_badge = QLabel("WARMUP")
        self._lbl_drift_badge.setStyleSheet(
            f"color: {ACCENT_CYAN}; border: 1px solid {ACCENT_CYAN}; "
            "border-radius: 6px; padding: 3px 10px; font-weight: 800;"
        )
        top_row.addWidget(lbl_bt, 1)
        top_row.addWidget(self._lbl_drift_badge)
        b_lay.addLayout(top_row)

        self._lbl_brain_metrics = QLabel("Sin datos calibrados aún.")
        self._lbl_brain_metrics.setWordWrap(True)
        self._lbl_brain_metrics.setMinimumWidth(0)
        self._lbl_brain_metrics.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_brain_metrics.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 600;")
        b_lay.addWidget(self._lbl_brain_metrics)

        self._lbl_shadow_compare = QLabel("Adaptativo vs. Modo Sombra (Base): recopilando muestra...")
        self._lbl_shadow_compare.setObjectName("Muted")
        self._lbl_shadow_compare.setWordWrap(True)
        self._lbl_shadow_compare.setMinimumWidth(0)
        self._lbl_shadow_compare.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        b_lay.addWidget(self._lbl_shadow_compare)

        btn_row = QHBoxLayout()
        self._btn_recalibrate = QPushButton(" Recalibrar ahora (Offline)")
        self._btn_recalibrate.setIcon(app_icon("reset", ACCENT_CYAN))
        self._btn_recalibrate.setStyleSheet(
            f"background-color: rgba(56, 189, 248, 0.18); color: {ACCENT_CYAN}; "
            f"border: 1px solid {ACCENT_CYAN}; font-weight: 800;"
        )
        self._btn_recalibrate.setToolTip(
            "Entrena regresión logística L2 Walk-Forward (70/30 OOS) en subproceso spawn sin tocar red ni UI."
        )
        self._btn_recalibrate.clicked.connect(self.start_recalibration)

        self._btn_refresh_learning = QPushButton(" Actualizar panel")
        self._btn_refresh_learning.clicked.connect(self.refresh_learning_panel)
        btn_row.addWidget(self._btn_recalibrate)
        btn_row.addWidget(self._btn_refresh_learning)
        btn_row.addStretch(1)
        b_lay.addLayout(btn_row)

        self._train_progress = QProgressBar()
        self._train_progress.setRange(0, 100)
        self._train_progress.setValue(0)
        self._train_progress.setFixedHeight(8)
        self._train_progress.setTextVisible(False)
        self._train_progress.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {COLOR_GREEN}; border-radius: 4px; }}"
        )
        self._train_progress.hide()
        b_lay.addWidget(self._train_progress)

        self._lbl_train_status = QLabel("")
        self._lbl_train_status.setObjectName("Muted")
        self._lbl_train_status.setWordWrap(True)
        self._lbl_train_status.hide()
        b_lay.addWidget(self._lbl_train_status)
        lay.addWidget(brain_card)

        # 2) Autopsia de Fallos Recientes
        aut_card = QFrame()
        aut_card.setObjectName("Panel")
        aut_card.setMinimumWidth(0)
        a_lay = QVBoxLayout(aut_card)
        a_lay.setContentsMargins(14, 10, 14, 10)
        a_lay.setSpacing(6)
        lbl_at = QLabel("Autopsia de Operaciones Recientes (Causas Estructurales)")
        lbl_at.setObjectName("Title")
        a_lay.addWidget(lbl_at)

        self._lbl_autopsy_summary = QLabel("Sin autopsias registradas para este par.")
        self._lbl_autopsy_summary.setWordWrap(True)
        self._lbl_autopsy_summary.setMinimumWidth(0)
        self._lbl_autopsy_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_autopsy_summary.setStyleSheet(f"color: {TEXT_PRIMARY};")
        a_lay.addWidget(self._lbl_autopsy_summary)
        lay.addWidget(aut_card)

        # 3) Propuestas Supervisadas (Auto-Tuner sin mutar YAML)
        prop_card = QFrame()
        prop_card.setObjectName("Panel")
        prop_card.setMinimumWidth(0)
        p_lay = QVBoxLayout(prop_card)
        p_lay.setContentsMargins(14, 10, 14, 10)
        p_lay.setSpacing(8)
        lbl_pt = QLabel("Propuestas Supervisadas (Auto-Tuner — nunca modifica YAML)")
        lbl_pt.setObjectName("Title")
        lbl_ps = QLabel(
            "Cuando se repite un fallo con evidencia suficiente (>= 15 ops), el sistema propone un ajuste. "
            "Solo se aplica a tus preferencias si pulsas 'Aprobar'."
        )
        lbl_ps.setObjectName("Muted")
        lbl_ps.setWordWrap(True)
        p_lay.addWidget(lbl_pt)
        p_lay.addWidget(lbl_ps)

        self._proposals_container = QVBoxLayout()
        self._proposals_container.setSpacing(8)
        p_lay.addLayout(self._proposals_container)
        lay.addWidget(prop_card)
        lay.addStretch(1)

        scroll.setWidget(content)
        return scroll

    def _on_tab_changed(self, idx: int) -> None:
        if idx == 2:
            self.refresh_learning_panel()

    def run_startup_maintenance(self) -> None:
        """Lanza al abrir la app los 3 procesos en segundo plano sin congelar la UI:
        1) Comparar los 5 grupos (hilo daemon)
        2) Auto-Estudio Walk-Forward (subproceso spawn prioridad baja)
        3) Recalibración Walk-Forward de la Membrana (subproceso spawn prioridad baja)
        """
        if not self._running:
            self.run_comparison()
        QTimer.singleShot(1500, self._auto_start_self_study)
        QTimer.singleShot(3000, self._auto_start_recalibration)

    def _auto_start_self_study(self) -> None:
        if self._study_service is not None and (
            self._study_handle is None or not self._study_handle.is_running
        ):
            self.start_self_study()

    def _auto_start_recalibration(self) -> None:
        if self._learning_service is not None and (
            self._train_handle is None or not self._train_handle.is_running
        ):
            self.start_recalibration()

    def run_comparison(self) -> None:
        if self._running:
            return
        symbol = self._vm.active_symbol
        timeframe = self._vm.active_timeframe
        live_candles = list(self._vm.active_candles())
        self._running = True
        self._btn_run.setEnabled(False)
        self._lbl_status.setText(f"Ejecutando backtest comparativo para {symbol} {timeframe}...")

        def _worker() -> None:
            try:
                candles = []
                if self._db_path.exists():
                    with SqliteCandleCache(self._db_path) as cache:
                        candles = cache.load_candles(symbol, timeframe)
                if len(candles) <= 50 and live_candles:
                    candles = [c for c in live_candles if c.is_closed]
                if len(candles) < 60:
                    self._bridge.failed.emit(
                        f"Velas insuficientes ({len(candles)}) para {symbol} {timeframe}. "
                        f"Usa 'uv run trader backtest --symbol {symbol} --timeframe {timeframe} --days 90 --compare-groups' para descargar más histórico."
                    )
                    return

                warmup = min(self._bt_cfg.warmup_candles, max(40, len(candles) // 3))
                cfg = BacktestConfig(
                    initial_capital=self._bt_cfg.initial_capital,
                    risk_per_trade_pct=self._bt_cfg.risk_per_trade_pct,
                    commission_bps=self._bt_cfg.commission_bps,
                    spread_bps=self._bt_cfg.spread_bps,
                    max_hold_candles=self._bt_cfg.max_hold_candles,
                    close_on_opposite_signal=self._bt_cfg.close_on_opposite_signal,
                    warmup_candles=warmup,
                )
                results = compare_groups(candles, CORE_GROUP_IDS, self._params, cfg)
                self._bridge.finished.emit(
                    results,
                    f"Comparativa completada: {symbol} {timeframe} ({len(candles)} velas, warmup={warmup}).",
                )
            except Exception as exc:
                self._bridge.failed.emit(f"Error en backtest: {exc}")

        threading.Thread(target=_worker, name="trader-backtest-ui", daemon=True).start()

    def _on_finished(self, results: list[tuple[str, BacktestResult]], summary: str) -> None:
        self._running = False
        self._btn_run.setEnabled(True)
        self._lbl_status.setText(summary)
        self._table.setRowCount(len(results))
        for row_idx, (gid, res) in enumerate(results):
            m = res.metrics
            pf_txt = "INF" if m.profit_factor == float("inf") else f"{m.profit_factor:.2f}"
            values = [
                self._group_names.get(gid, gid),
                str(m.total_trades),
                f"{m.win_rate_pct:.1f}%",
                pf_txt,
                f"{m.expectancy_r:+.3f}R",
                f"{m.max_drawdown_pct:.2f}%",
                f"{m.net_return_pct:+.2f}%",
            ]
            for col_idx, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                    if col_idx == 0
                    else Qt.AlignmentFlag.AlignCenter
                )
                if col_idx == 6:
                    item.setForeground(
                        Qt.GlobalColor.green if m.net_return_pct >= 0 else Qt.GlobalColor.red
                    )
                self._table.setItem(row_idx, col_idx, item)

    def _on_failed(self, msg: str) -> None:
        self._running = False
        self._btn_run.setEnabled(True)
        self._lbl_status.setText(msg)
        self._lbl_status.setStyleSheet(f"color: {COLOR_RED}; font-weight: 700;")

    # --- Auto-Estudio Walk-Forward en subproceso spawn ---

    def start_self_study(self) -> None:
        if self._study_service is None:
            self._lbl_study_status.setText("SelfStudyService no conectado en esta vista.")
            return
        if self._study_handle is not None and self._study_handle.is_running:
            return
        sym = self._vm.active_symbol
        tf = self._vm.active_timeframe
        self._btn_study.setEnabled(False)
        self._btn_cancel_study.show()
        self._study_progress.setValue(0)
        self._study_progress.show()
        self._lbl_study_status.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 700;")
        self._lbl_study_status.setText(
            f"Lanzando Auto-Estudio Walk-Forward en subproceso spawn para {sym} {tf}..."
        )
        from trader.domain.study.walk_forward import ALL_STUDY_GROUP_IDS

        self._study_handle = self._study_service.start_background(
            symbol=sym,
            timeframe=tf,
            group_ids=ALL_STUDY_GROUP_IDS,
            engine_params=self._params,
            backtest_config=self._bt_cfg,
        )
        self._study_poll_timer.start()

    def cancel_self_study(self) -> None:
        self._study_poll_timer.stop()
        if self._study_handle is not None:
            self._study_handle.cancel()
            self._study_handle = None
        self._btn_study.setEnabled(True)
        self._btn_cancel_study.hide()
        self._study_progress.hide()
        self._lbl_study_status.setStyleSheet(f"color: {COLOR_AMBER}; font-weight: 700;")
        self._lbl_study_status.setText("Auto-Estudio cancelado limpiamente.")

    def _poll_study_subprocess(self) -> None:
        if self._study_handle is None:
            self._study_poll_timer.stop()
            return
        for msg in self._study_handle.poll():
            kind = msg[0]
            if kind == "progress":
                self._study_progress.setValue(int(msg[1]))
                self._lbl_study_status.setText(f"[{int(msg[1])}%] {msg[2]}")
            elif kind == "done":
                report: WalkForwardReport = msg[1]
                self._finish_study(report)
                return
            elif kind == "error":
                self._fail_study(str(msg[1]))
                return
        if not self._study_handle.is_running:
            self._study_poll_timer.stop()
            self._btn_study.setEnabled(True)
            self._btn_cancel_study.hide()

    def _finish_study(self, report: WalkForwardReport) -> None:
        self._study_poll_timer.stop()
        self._study_handle = None
        self._btn_study.setEnabled(True)
        self._btn_cancel_study.hide()
        self._study_progress.setValue(100)

        saved = self._study_service.persist_report(report) if self._study_service is not None else 0
        self._lbl_study_status.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700;")
        self._lbl_study_status.setText(
            f"✓ Auto-Estudio completado para {report.symbol} {report.timeframe} "
            f"({report.study_candles} estudio / {report.oos_candles} OOS · {saved} fichas guardadas)."
        )

        lines: list[str] = []
        if report.best_validated is not None:
            b = report.best_validated
            b_name = self._group_names.get(b.strategy_group_id, b.strategy_group_id)
            lines.append(f"★ Ganador VALIDADO en Examen a Ciegas: {b_name} — {b.summary}")
            lines.append(
                f"• MAE p75 ganadores: {b.mae_p75_atr:.2f}× ATR · MFE p65: {b.mfe_p65_atr:.2f}× ATR "
                f"→ SL sugerido {b.recommended_sl_atr:g}× ATR · R:R 1:{b.recommended_rr:g}"
            )
            if b.segments:
                top_seg = b.segments[0]
                lines.append(
                    f"• Mejor segmento: Sesión {top_seg.session} / Régimen {top_seg.regime.upper()} "
                    f"({top_seg.bayesian_r:+.2f}R Bayes, {top_seg.trades} trades)."
                )
        else:
            lines.append(
                "Ningún Playbook superó el Examen a Ciegas con muestra suficiente en esta ventana. "
                "Descarga más días (--sync) o prueba otra temporalidad."
            )
        overfit = [
            self._group_names.get(r.strategy_group_id, r.strategy_group_id)
            for r in report.results
            if r.verdict is StudyVerdict.SOBREAJUSTADO
        ]
        if overfit:
            lines.append(f"• Descartados por sobreajuste/expectativa negativa: {', '.join(overfit)}.")

        self._lbl_study_title.setText(
            f"Ficha de Conocimiento Aprendido — {report.symbol} {report.timeframe}"
        )
        self._lbl_study_body.setText("\n".join(lines))
        self._study_card.show()

        self._study_table.setRowCount(len(report.results))
        for row_idx, r in enumerate(report.results):
            vals = [
                self._group_names.get(r.strategy_group_id, r.strategy_group_id),
                r.verdict.value,
                f"{r.study_trades} ({r.study_expectancy_r:+.2f}R)",
                f"{r.oos_trades} ({r.oos_expectancy_r:+.2f}R)",
                f"{r.bayesian_r:+.2f}R",
                f"{r.oos_pf:.2f}",
                f"{r.mae_p75_atr:.2f} / {r.mfe_p65_atr:.2f}",
            ]
            for col_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                    if col_idx == 0
                    else Qt.AlignmentFlag.AlignCenter
                )
                if col_idx == 1:
                    if r.verdict is StudyVerdict.VALIDADO:
                        item.setForeground(Qt.GlobalColor.green)
                    elif r.verdict is StudyVerdict.SOBREAJUSTADO:
                        item.setForeground(Qt.GlobalColor.red)
                self._study_table.setItem(row_idx, col_idx, item)
        self.study_completed.emit()

    def _fail_study(self, error_msg: str) -> None:
        self._study_poll_timer.stop()
        self._study_handle = None
        self._btn_study.setEnabled(True)
        self._btn_cancel_study.hide()
        self._study_progress.hide()
        self._lbl_study_status.setStyleSheet(f"color: {COLOR_RED}; font-weight: 700;")
        self._lbl_study_status.setText(f"Auto-Estudio: {error_msg}")

    # --- Aprendizaje Fase 4: Drift, Recalibración Offline, Autopsia y Propuestas ---

    def refresh_learning_panel(self) -> None:
        if self._learning_service is None:
            self._lbl_brain_metrics.setText("LearningService no conectado en esta vista.")
            return
        sym = self._vm.active_symbol
        tf = self._vm.active_timeframe
        drift = self._learning_service.drift_status_for(sym, tf)
        weights = self._learning_service._repo.load_scorer_weights(sym, tf)

        badge_colors = {
            "HEALTHY": COLOR_GREEN,
            "WARMUP": ACCENT_CYAN,
            "WARNING": COLOR_AMBER,
            "DRIFT_DETECTED": COLOR_RED,
        }
        b_col = badge_colors.get(drift.state, ACCENT_CYAN)
        self._lbl_drift_badge.setText(drift.state)
        self._lbl_drift_badge.setStyleSheet(
            f"color: {b_col}; border: 1px solid {b_col}; "
            "border-radius: 6px; padding: 3px 10px; font-weight: 800;"
        )

        if weights is not None:
            self._lbl_brain_metrics.setText(
                f"Par activo: {sym} {tf} · Modelo calibrado v{weights.version} "
                f"(train={weights.train_samples}, OOS={weights.oos_samples}) · "
                f"Brier OOS: {weights.brier_oos:.4f} · Expectativa OOS: {weights.expectancy_r_oos:+.2f}R"
            )
        else:
            self._lbl_brain_metrics.setText(
                f"Par activo: {sym} {tf} · Sin pesos logísticos calibrados aún (usando capa Bayesiana / Warmup)."
            )

        self._lbl_shadow_compare.setText(
            f"Adaptativo: {drift.adaptive_expectancy_r:+.2f}R ({drift.adaptive_trades} ops)  vs.  "
            f"Base + Sombra: {drift.baseline_expectancy_r:+.2f}R ({drift.shadow_trades} filtradas en Sombra)\n"
            f"{drift.reason}"
        )

        # Autopsia agrupada
        breakdown = self._learning_service.autopsy_breakdown(sym, tf)
        if breakdown:
            aut_lines = [f"• {code}: {cnt} ops ({pct:.1f}%)" for code, cnt, pct in breakdown]
            self._lbl_autopsy_summary.setText("\n".join(aut_lines))
        else:
            self._lbl_autopsy_summary.setText(
                f"Sin autopsias registradas aún para {sym} {tf}. "
                "Al cerrarse operaciones (Paper o Manual), aquí verás la causa exacta."
            )

        # Propuestas supervisadas pendientes
        self._render_proposals(
            self._learning_service.list_proposals(symbol=sym, timeframe=tf, status="PENDING")
        )

    def _render_proposals(self, proposals: list[TuningProposal]) -> None:
        while self._proposals_container.count():
            item = self._proposals_container.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not proposals:
            lbl = QLabel(
                "Sin propuestas pendientes para este par (se generan automáticamente con >= 15 autopsias)."
            )
            lbl.setObjectName("Muted")
            lbl.setWordWrap(True)
            self._proposals_container.addWidget(lbl)
            return

        for prop in proposals:
            card = QFrame()
            card.setObjectName("Card")
            card.setStyleSheet(
                f"QFrame#Card {{ background-color: #0f172a; border: 1px solid {BORDER_SUBTLE}; border-radius: 8px; }}"
            )
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(10, 8, 10, 8)
            c_lay.setSpacing(6)

            lbl_t = QLabel(prop.title)
            lbl_t.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 800; background: transparent;")
            lbl_t.setWordWrap(True)
            lbl_r = QLabel(f"{prop.rationale}\nCambio sugerido: {prop.suggested_change}")
            lbl_r.setWordWrap(True)
            lbl_r.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")

            row = QHBoxLayout()
            btn_ok = QPushButton(" Aprobar")
            btn_ok.setIcon(app_icon("confirm", COLOR_GREEN))
            btn_ok.setStyleSheet(
                f"background-color: rgba(16, 185, 129, 0.20); color: {COLOR_GREEN}; "
                f"border: 1px solid {COLOR_GREEN}; font-weight: 800;"
            )
            btn_ok.clicked.connect(lambda _c, p=prop: self._on_approve_proposal(p))

            btn_no = QPushButton(" Descartar")
            btn_no.setIcon(app_icon("close", COLOR_RED))
            btn_no.clicked.connect(lambda _c, pid=prop.proposal_id: self._on_dismiss_proposal(pid))

            row.addWidget(btn_ok)
            row.addWidget(btn_no)
            row.addStretch(1)

            c_lay.addWidget(lbl_t)
            c_lay.addWidget(lbl_r)
            c_lay.addLayout(row)
            self._proposals_container.addWidget(card)

    def _on_approve_proposal(self, prop: TuningProposal) -> None:
        if self._learning_service is None:
            return
        approved = self._learning_service.approve_proposal(prop.proposal_id)
        if approved is not None:
            self.proposal_approved.emit(approved)
        self.refresh_learning_panel()

    def _on_dismiss_proposal(self, proposal_id: str) -> None:
        if self._learning_service is None:
            return
        self._learning_service.dismiss_proposal(proposal_id)
        self.refresh_learning_panel()

    def start_recalibration(self) -> None:
        if self._learning_service is None:
            return
        if self._train_handle is not None and self._train_handle.is_running:
            return
        sym = self._vm.active_symbol
        tf = self._vm.active_timeframe
        handle = self._learning_service.start_recalibration_background(sym, tf)
        if handle is None:
            self._lbl_train_status.setText("Recalibrador spawn no disponible.")
            self._lbl_train_status.show()
            return
        self._train_handle = handle
        self._btn_recalibrate.setEnabled(False)
        self._train_progress.setValue(5)
        self._train_progress.show()
        self._lbl_train_status.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 700;")
        self._lbl_train_status.setText(f"Recalibrando {sym} {tf} en subproceso aislado...")
        self._lbl_train_status.show()
        self._train_poll_timer.start()

    def _poll_train_subprocess(self) -> None:
        if self._train_handle is None:
            self._train_poll_timer.stop()
            return
        for msg in self._train_handle.poll():
            kind = msg[0]
            if kind == "progress":
                self._train_progress.setValue(int(msg[1]))
                self._lbl_train_status.setText(f"[{int(msg[1])}%] {msg[2]}")
            elif kind == "done":
                outcome: TrainingOutcome = msg[1]
                self._train_poll_timer.stop()
                self._train_handle = None
                self._btn_recalibrate.setEnabled(True)
                self._train_progress.setValue(100)
                if self._learning_service is not None:
                    self._learning_service.apply_training_outcome(outcome)
                col = COLOR_GREEN if outcome.accepted else COLOR_AMBER
                self._lbl_train_status.setStyleSheet(f"color: {col}; font-weight: 700;")
                self._lbl_train_status.setText(outcome.reason)
                self.refresh_learning_panel()
                self.learning_updated.emit()
                return
            elif kind == "error":
                self._train_poll_timer.stop()
                self._train_handle = None
                self._btn_recalibrate.setEnabled(True)
                self._train_progress.hide()
                self._lbl_train_status.setStyleSheet(f"color: {COLOR_RED}; font-weight: 700;")
                self._lbl_train_status.setText(f"Error en recalibración: {msg[1]}")
                return
        if not self._train_handle.is_running:
            self._train_poll_timer.stop()
            self._btn_recalibrate.setEnabled(True)

    def closeEvent(self, event: object) -> None:
        self.cancel_self_study()
        self._train_poll_timer.stop()
        if self._train_handle is not None:
            self._train_handle.cancel()
            self._train_handle = None
        super().closeEvent(event)  # type: ignore[arg-type]
