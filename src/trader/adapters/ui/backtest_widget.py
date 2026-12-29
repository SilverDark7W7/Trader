"""Pestaña Backtest interactiva en segundo plano (compara los 5 grupos sin bloquear Qt)."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.adapters.ui.icons import app_icon, app_pixmap
from trader.adapters.ui.theme import ACCENT_CYAN, COLOR_GREEN, COLOR_RED, TEXT_MUTED
from trader.adapters.ui.view_model import MarketViewModel
from trader.application.backtest_service import compare_groups
from trader.domain.backtest.models import BacktestConfig, BacktestResult
from trader.domain.engine.rules import EngineParams
from trader.domain.strategies.playbooks import CORE_GROUP_IDS


class _BacktestBridge(QObject):
    finished = Signal(list, str)
    failed = Signal(str)


class BacktestWidget(QWidget):
    """Ejecuta comparativa de grupos sobre la caché local en un hilo trabajador."""

    def __init__(
        self,
        vm: MarketViewModel,
        db_path: Path,
        engine_params: EngineParams,
        backtest_config: BacktestConfig,
        group_names: dict[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._vm = vm
        self._db_path = db_path
        self._params = engine_params
        self._bt_cfg = backtest_config
        self._group_names = group_names or {}
        self._running = False

        self._bridge = _BacktestBridge()
        self._bridge.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        self._bridge.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        hdr_card = QFrame()
        hdr_card.setObjectName("Panel")
        h_lay = QHBoxLayout(hdr_card)
        h_lay.setContentsMargins(16, 12, 16, 12)
        h_lay.setSpacing(10)

        ico = QLabel()
        ico.setPixmap(app_pixmap("backtest", ACCENT_CYAN, 22))
        col = QVBoxLayout()
        lbl_t = QLabel("Comparativa de Grupos (Backtest Sin Look-Ahead)")
        lbl_t.setObjectName("Title")
        self._lbl_sub = QLabel(
            "Compara los 5 grupos núcleo usando IndicatorHub + StrategyComposer en segundo plano "
            "(sobre caché SQLite local o velas cargadas en vivo, sin congelar la interfaz)."
        )
        self._lbl_sub.setObjectName("Muted")
        self._lbl_sub.setWordWrap(True)
        col.addWidget(lbl_t)
        col.addWidget(self._lbl_sub)

        self._btn_run = QPushButton(" Comparar los 5 grupos")
        self._btn_run.setIcon(app_icon("confirm", COLOR_GREEN))
        self._btn_run.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.20); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; font-weight: 800;"
        )
        self._btn_run.clicked.connect(self.run_comparison)

        h_lay.addWidget(ico)
        h_lay.addLayout(col, 1)
        h_lay.addWidget(self._btn_run)
        lay.addWidget(hdr_card)

        self._lbl_status = QLabel("Listo. Pulsa 'Comparar los 5 grupos' para evaluar el activo actual.")
        self._lbl_status.setObjectName("Muted")
        lay.addWidget(self._lbl_status)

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
