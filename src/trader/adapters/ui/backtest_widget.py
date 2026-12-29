"""Pestaña Backtest interactiva en segundo plano (compara los 5 grupos sin bloquear Qt)."""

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
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.adapters.ui.icons import app_icon, app_pixmap
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from trader.adapters.ui.view_model import MarketViewModel
from trader.application.backtest_service import compare_groups
from trader.application.self_study_service import SelfStudyService, StudyHandleProtocol
from trader.domain.backtest.models import BacktestConfig, BacktestResult
from trader.domain.engine.rules import EngineParams
from trader.domain.strategies.playbooks import CORE_GROUP_IDS
from trader.domain.study.walk_forward import StudyVerdict, WalkForwardReport


class _BacktestBridge(QObject):
    finished = Signal(list, str)
    failed = Signal(str)


class BacktestWidget(QWidget):
    """Ejecuta comparativa de grupos y Auto-Estudio Walk-Forward en subproceso spawn aislado."""

    study_completed = Signal()

    def __init__(
        self,
        vm: MarketViewModel,
        db_path: Path,
        engine_params: EngineParams,
        backtest_config: BacktestConfig,
        group_names: dict[str, str] | None = None,
        study_service: SelfStudyService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._vm = vm
        self._db_path = db_path
        self._params = engine_params
        self._bt_cfg = backtest_config
        self._group_names = group_names or {}
        self._study_service = study_service
        self._study_handle: StudyHandleProtocol | None = None
        self._running = False

        self._bridge = _BacktestBridge()
        self._bridge.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        self._bridge.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)

        self._study_poll_timer = QTimer(self)
        self._study_poll_timer.setInterval(120)
        self._study_poll_timer.timeout.connect(self._poll_study_subprocess)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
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
        lbl_t = QLabel("Backtest Comparativo y Auto-Estudio Walk-Forward")
        lbl_t.setObjectName("Title")
        lbl_t.setMinimumWidth(0)
        self._lbl_sub = QLabel(
            "Compara los 5 grupos o lanza Auto-Estudio en subproceso aislado (Estudio 70% + "
            "Examen a Ciegas 30% sobre caché local, 0% congelamiento y 0 llamadas de red)."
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

        self._btn_study = QPushButton(" Auto-estudiar (Offline)")
        self._btn_study.setIcon(app_icon("shield", ACCENT_CYAN))
        self._btn_study.setStyleSheet(
            f"background-color: rgba(56, 189, 248, 0.18); color: {ACCENT_CYAN}; "
            f"border: 1px solid {ACCENT_CYAN}; font-weight: 800;"
        )
        self._btn_study.setToolTip(
            "Ejecuta Walk-Forward en subproceso spawn leyendo solo la caché SQLite local."
        )
        self._btn_study.clicked.connect(self.start_self_study)

        self._btn_cancel_study = QPushButton(" Cancelar")
        self._btn_cancel_study.setIcon(app_icon("close", COLOR_RED))
        self._btn_cancel_study.clicked.connect(self.cancel_self_study)
        self._btn_cancel_study.hide()

        h_btns.addWidget(self._btn_run)
        h_btns.addWidget(self._btn_study)
        h_btns.addWidget(self._btn_cancel_study)
        h_btns.addStretch(1)
        h_root.addLayout(h_btns)
        lay.addWidget(hdr_card)

        # Barra de progreso de Auto-Estudio (oculta cuando está inactiva)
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

        self._lbl_status = QLabel(
            "Listo. Pulsa 'Comparar los 5 grupos' o 'Auto-estudiar (Offline)' para evaluar el activo actual."
        )
        self._lbl_status.setObjectName("Muted")
        self._lbl_status.setMinimumWidth(0)
        self._lbl_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self._lbl_status)

        # Ficha de Conocimiento Aprendido (visible tras Auto-Estudio)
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

        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels(
            ["Grupo", "Trades", "Win Rate", "Profit Factor", "E[R]", "Max DD %", "Retorno %"]
        )
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        lay.addWidget(self._table, 1)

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
            self._lbl_status.setText("SelfStudyService no conectado en esta vista.")
            return
        if self._study_handle is not None and self._study_handle.is_running:
            return
        sym = self._vm.active_symbol
        tf = self._vm.active_timeframe
        self._btn_study.setEnabled(False)
        self._btn_cancel_study.show()
        self._study_progress.setValue(0)
        self._study_progress.show()
        self._lbl_status.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 700;")
        self._lbl_status.setText(
            f"Lanzando Auto-Estudio Walk-Forward en subproceso spawn para {sym} {tf}..."
        )
        self._study_handle = self._study_service.start_background(
            symbol=sym,
            timeframe=tf,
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
        self._lbl_status.setStyleSheet(f"color: {COLOR_AMBER}; font-weight: 700;")
        self._lbl_status.setText("Auto-Estudio cancelado limpiamente.")

    def _poll_study_subprocess(self) -> None:
        if self._study_handle is None:
            self._study_poll_timer.stop()
            return
        for msg in self._study_handle.poll():
            kind = msg[0]
            if kind == "progress":
                self._study_progress.setValue(int(msg[1]))
                self._lbl_status.setText(f"[{int(msg[1])}%] {msg[2]}")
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
        self._lbl_status.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700;")
        self._lbl_status.setText(
            f"✓ Auto-Estudio completado para {report.symbol} {report.timeframe} "
            f"({report.study_candles} estudio / {report.oos_candles} OOS · {saved} fichas guardadas)."
        )

        # Renderizar Ficha de Conocimiento Aprendido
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

        # Tabla detallada Walk-Forward
        self._table.setColumnCount(7)
        self._table.setHorizontalHeaderLabels(
            ["Grupo", "Veredicto", "Estudio (E[R])", "OOS (E[R])", "Bayes R", "PF OOS", "MAE/MFE ATR"]
        )
        self._table.setRowCount(len(report.results))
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
                self._table.setItem(row_idx, col_idx, item)
        self.study_completed.emit()

    def _fail_study(self, error_msg: str) -> None:
        self._study_poll_timer.stop()
        self._study_handle = None
        self._btn_study.setEnabled(True)
        self._btn_cancel_study.hide()
        self._study_progress.hide()
        self._lbl_status.setStyleSheet(f"color: {COLOR_RED}; font-weight: 700;")
        self._lbl_status.setText(f"Auto-Estudio: {error_msg}")

    def closeEvent(self, event: object) -> None:
        self.cancel_self_study()
        super().closeEvent(event)  # type: ignore[arg-type]
