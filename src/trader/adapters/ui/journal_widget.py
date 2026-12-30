"""Vista del Diario de Trading y Evaluación Diaria (Boceto 3)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.ui.icons import app_icon
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BG_DARK,
    BORDER_SUBTLE,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_NEUTRAL,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from trader.adapters.ui.view_model import MarketViewModel
from trader.application.journal_service import JournalService
from trader.domain.journal.duel import compute_human_vs_system_duel, detect_behavioral_biases
from trader.domain.journal.levels import (
    compute_sl_from_atr,
    compute_tp_from_rr,
    validate_sl_tp,
)
from trader.domain.models import DayVerdict, MarketType, Side, TradeRecord

_VERDICT_META: dict[DayVerdict, tuple[str, str]] = {
    DayVerdict.EXCELLENT: ("EXCELENTE DÍA", COLOR_GREEN),
    DayVerdict.GOOD: ("BUEN DÍA", COLOR_GREEN),
    DayVerdict.FAIR: ("DÍA REGULAR", COLOR_AMBER),
    DayVerdict.BAD: ("MAL DÍA", COLOR_RED),
}


class JournalWidget(QWidget):
    """Panel interactivo de registro, cierre, auditoría, errores semanales y Anti-Tilt."""

    def __init__(
        self,
        service: JournalService,
        vm: MarketViewModel,
        capture_cb: Callable[[str], Path | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._vm = vm
        self._capture_cb = capture_cb
        self._active_day: date = datetime.now(tz=UTC).date()
        self._origin_filter: str = "manual"
        self._duel_days: int = 30
        self._trades: list[TradeRecord] = []
        self._selected_trade_id: str | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background-color: {BG_DARK}; border: none; }}")

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(2, 2, 6, 10)
        root.setSpacing(10)

        # Banner superior: ¿Hoy fue un buen día?
        self._verdict_banner = QFrame()
        self._verdict_banner.setObjectName("Panel")
        vb_lay = QHBoxLayout(self._verdict_banner)
        vb_lay.setContentsMargins(14, 10, 14, 10)
        left_vb = QVBoxLayout()
        lbl_q = QLabel("¿Hoy fue un buen día?")
        lbl_q.setObjectName("Title")
        self._lbl_verdict_sub = QLabel("Registra y audita tus operaciones para evaluar tu disciplina.")
        self._lbl_verdict_sub.setObjectName("Muted")
        left_vb.addWidget(lbl_q)
        left_vb.addWidget(self._lbl_verdict_sub)
        vb_lay.addLayout(left_vb, 1)

        # Filtro estricto por carril/origen para no mezclar Manual, Paper y Gimnasio
        lbl_orig = QLabel("Carril:")
        lbl_orig.setObjectName("Muted")
        self._cmb_origin_filter = QComboBox()
        self._cmb_origin_filter.addItem("Manual (En Vivo)", "manual")
        self._cmb_origin_filter.addItem("Paper Trading", "paper")
        self._cmb_origin_filter.addItem("Gimnasio (Replay)", "gym")
        self._cmb_origin_filter.addItem("Todos", "all")
        self._cmb_origin_filter.setToolTip(
            "Separa estadísticas por origen para que Gimnasio o Paper no contaminen tu Diario manual."
        )
        self._cmb_origin_filter.currentIndexChanged.connect(self._on_origin_filter_changed)
        vb_lay.addWidget(lbl_orig)
        vb_lay.addWidget(self._cmb_origin_filter)

        self._lbl_verdict_pill = QLabel("DÍA REGULAR • Disciplina 100%")
        self._lbl_verdict_pill.setStyleSheet(
            f"padding: 6px 12px; border-radius: 8px; font-weight: 800; color: {COLOR_AMBER}; "
            f"border: 1px solid {COLOR_AMBER};"
        )
        vb_lay.addWidget(self._lbl_verdict_pill)
        root.addWidget(self._verdict_banner)

        # Banner Alerta Anti-Tilt (oculto si todo está bien)
        self._tilt_banner = QLabel("")
        self._tilt_banner.setWordWrap(True)
        self._tilt_banner.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.22); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; border-radius: 8px; padding: 8px 12px; font-weight: 700;"
        )
        self._tilt_banner.hide()
        root.addWidget(self._tilt_banner)

        # 4 tarjetas KPI con tooltips educativos
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self._kpi_wr = self._make_kpi_card(
            "Win Rate",
            "0.0%",
            "Porcentaje de operaciones cerradas en ganancia hoy.",
        )
        self._kpi_pnl = self._make_kpi_card(
            "PnL Diario",
            "$0.00 (0.00R)",
            "Resultado neto en dinero y en múltiplos de riesgo (R = lo que arriesgaste en tu Stop Loss).",
        )
        self._kpi_ops = self._make_kpi_card(
            "Operaciones",
            "0",
            "Total de operaciones registradas en la sesión de hoy.",
        )
        self._kpi_plan = self._make_kpi_card(
            "Plan Respetado",
            "100%",
            "Porcentaje de operaciones sin errores de disciplina y con nota >= 4 estrellas.",
        )
        for card, _ in (self._kpi_wr, self._kpi_pnl, self._kpi_ops, self._kpi_plan):
            kpi_row.addWidget(card, 1)
        root.addLayout(kpi_row)

        # Barra rápida de registro / cierre
        root.addWidget(self._build_quick_trade_bar())

        # Duelo Humano vs. Sistema + Detector Proactivo de Sesgos
        self._duel_card = QFrame()
        self._duel_card.setObjectName("Panel")
        duel_lay = QVBoxLayout(self._duel_card)
        duel_lay.setContentsMargins(12, 8, 12, 8)
        duel_lay.setSpacing(6)

        d_hdr = QHBoxLayout()
        lbl_duel_t = QLabel("Duelo: Tú vs. Sistema + Sesgos y MAE/MFE")
        lbl_duel_t.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 800;")
        self._cmb_duel_window = QComboBox()
        self._cmb_duel_window.addItem("Últimos 7 días", 7)
        self._cmb_duel_window.addItem("Últimos 30 días", 30)
        self._cmb_duel_window.setCurrentIndex(1)
        self._cmb_duel_window.currentIndexChanged.connect(self._on_duel_window_changed)
        d_hdr.addWidget(lbl_duel_t)
        d_hdr.addStretch(1)
        d_hdr.addWidget(self._cmb_duel_window)
        duel_lay.addLayout(d_hdr)

        self._lbl_duel_summary = QLabel("")
        self._lbl_duel_summary.setWordWrap(True)
        self._lbl_duel_summary.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 600;")
        duel_lay.addWidget(self._lbl_duel_summary)

        self._lbl_bias_alerts = QLabel("")
        self._lbl_bias_alerts.setWordWrap(True)
        self._lbl_bias_alerts.setStyleSheet(
            f"background-color: rgba(245, 158, 11, 0.14); color: {COLOR_AMBER}; "
            f"border: 1px solid {COLOR_AMBER}; border-radius: 6px; padding: 6px 8px; font-weight: 700;"
        )
        self._lbl_bias_alerts.hide()
        duel_lay.addWidget(self._lbl_bias_alerts)
        root.addWidget(self._duel_card)

        # Cuerpo dividido: Operaciones + Antes/Después (izquierda) | Auditoría + Errores (derecha)
        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._build_trades_panel(), 1)
        body.addWidget(self._build_audit_panel(), 1)
        root.addLayout(body, 1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

        self.refresh()

    @staticmethod
    def _make_kpi_card(title: str, value: str, tooltip: str = "") -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        if tooltip:
            card.setToolTip(tooltip)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 8, 10, 8)
        t = QLabel(title)
        t.setObjectName("Muted")
        v = QLabel(value)
        v.setStyleSheet("font-size: 16px; font-weight: 800;")
        lay.addWidget(t)
        lay.addWidget(v)
        return card, v

    def _build_quick_trade_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("Panel")
        bar.setMinimumWidth(0)
        v_lay = QVBoxLayout(bar)
        v_lay.setContentsMargins(10, 8, 10, 8)
        v_lay.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self._cmb_side = QComboBox()
        self._cmb_side.addItems(["COMPRA", "VENTA"])
        row1.addWidget(self._cmb_side)

        self._spin_entry = self._price_spin("Entrada: ")
        self._spin_sl = self._price_spin("SL: ")
        self._spin_tp = self._price_spin("TP: ")
        self._spin_exit = self._price_spin("Salida: ")
        for sp in (self._spin_entry, self._spin_sl, self._spin_tp):
            row1.addWidget(sp)

        btn_prefill = QPushButton("Usar precio actual")
        btn_prefill.setIcon(app_icon("center", ACCENT_CYAN))
        btn_prefill.clicked.connect(self._prefill_from_market)
        row1.addWidget(btn_prefill)
        row1.addStretch(1)
        v_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        btn_open = QPushButton("1. Registrar (Antes)")
        btn_open.setIcon(app_icon("capture", COLOR_GREEN))
        btn_open.clicked.connect(self._on_open_trade)
        row2.addWidget(btn_open)

        row2.addWidget(self._spin_exit)
        btn_close = QPushButton("2. Cerrar (Después)")
        btn_close.setIcon(app_icon("confirm", COLOR_AMBER))
        btn_close.clicked.connect(self._on_close_selected_trade)
        row2.addWidget(btn_close)
        row2.addStretch(1)
        v_lay.addLayout(row2)

        return bar

    @staticmethod
    def _price_spin(prefix: str) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setPrefix(prefix)
        sp.setDecimals(4)
        sp.setRange(0.0, 10_000_000.0)
        sp.setSingleStep(10.0)
        sp.setFixedWidth(138)
        return sp

    def _build_trades_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self._lbl_trades_hdr = QLabel("Operaciones del día")
        self._lbl_trades_hdr.setObjectName("Title")
        lay.addWidget(self._lbl_trades_hdr)

        self._trades_list = QListWidget()
        self._trades_list.currentRowChanged.connect(self._on_trade_selected)
        lay.addWidget(self._trades_list, 1)

        # Miniaturas Antes / Después
        thumbs = QHBoxLayout()
        thumbs.setSpacing(8)
        self._lbl_before_img = self._make_thumb("Antes (sin captura)")
        self._lbl_after_img = self._make_thumb("Después (sin captura)")
        thumbs.addWidget(self._lbl_before_img, 1)
        thumbs.addWidget(self._lbl_after_img, 1)
        lay.addLayout(thumbs)
        return panel

    @staticmethod
    def _make_thumb(placeholder: str) -> QLabel:
        lbl = QLabel(placeholder)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setFixedHeight(110)
        lbl.setStyleSheet(
            f"background-color: #0f172a; border: 1px dashed {BORDER_SUBTLE}; "
            f"border-radius: 6px; color: {TEXT_MUTED}; font-size: 11px;"
        )
        return lbl

    def _build_audit_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self._lbl_audit_hdr = QLabel("3. Calificar y aprender (selecciona una operación)")
        self._lbl_audit_hdr.setObjectName("Title")
        lay.addWidget(self._lbl_audit_hdr)

        score_row = QHBoxLayout()
        score_row.addWidget(QLabel("Ejecución:"))
        self._selected_score: int = 4
        self._star_buttons: list[QPushButton] = []
        for star_val in range(1, 6):
            sbtn = QPushButton("★")
            sbtn.setFixedWidth(34)
            sbtn.setToolTip(f"Calificar ejecución con {star_val} de 5 estrellas (independiente de si ganó o perdió)")
            sbtn.clicked.connect(lambda _c, v=star_val: self._set_star_score(v))
            score_row.addWidget(sbtn)
            self._star_buttons.append(sbtn)
        self._set_star_score(4)
        score_row.addStretch(1)
        btn_save_audit = QPushButton("Guardar auditoría")
        btn_save_audit.setIcon(app_icon("save", ACCENT_CYAN))
        btn_save_audit.clicked.connect(self._on_save_audit)
        score_row.addWidget(btn_save_audit)
        lay.addLayout(score_row)

        lbl_tags = QLabel("Etiquetas de error en la operación:")
        lbl_tags.setObjectName("Muted")
        lay.addWidget(lbl_tags)

        grid = QGridLayout()
        grid.setSpacing(6)
        self._tag_buttons: dict[str, QPushButton] = {}
        for idx, tag in enumerate(self._service.list_error_tags()):
            btn = QPushButton(tag)
            btn.setCheckable(True)
            grid.addWidget(btn, idx // 3, idx % 3)
            self._tag_buttons[tag] = btn
        lay.addLayout(grid)

        self._txt_trade_notes = QTextEdit()
        self._txt_trade_notes.setPlaceholderText("Observaciones de la operación seleccionada...")
        self._txt_trade_notes.setFixedHeight(62)
        lay.addWidget(self._txt_trade_notes)

        # Errores frecuentes de la semana
        lbl_week = QLabel("Errores frecuentes de la semana (últimos 7 días)")
        lbl_week.setObjectName("Muted")
        lay.addWidget(lbl_week)

        self._weekly_errors_box = QVBoxLayout()
        self._weekly_errors_box.setSpacing(4)
        lay.addLayout(self._weekly_errors_box)

        # Reflexión y acción de mejora diaria
        lbl_ref = QLabel("Evaluación y acción de mejora del día")
        lbl_ref.setObjectName("Muted")
        lay.addWidget(lbl_ref)

        self._txt_reflection = QTextEdit()
        self._txt_reflection.setPlaceholderText(
            "¿Qué hice bien hoy y qué acción concreta mejoraré en la próxima sesión?"
        )
        self._txt_reflection.setFixedHeight(58)
        lay.addWidget(self._txt_reflection)

        btn_save_day = QPushButton("Guardar evaluación del día")
        btn_save_day.setIcon(app_icon("save", COLOR_GREEN))
        btn_save_day.clicked.connect(self._on_save_daily_review)
        lay.addWidget(btn_save_day)
        return panel

    def _prefill_from_market(self) -> None:
        price = self._vm.watchlist_prices.get(self._vm.active_symbol, 0.0)
        sig = self._vm.signal
        if sig is not None and sig.price > 0:
            price = sig.price
            if sig.side is Side.BUY:
                self._cmb_side.setCurrentText("COMPRA")
            elif sig.side is Side.SELL:
                self._cmb_side.setCurrentText("VENTA")
            sl = sig.indicators.get("stop_suggest", price * 0.995)
            tp = sig.indicators.get("target_suggest", price * 1.01)
        else:
            is_buy = self._cmb_side.currentText() == "COMPRA"
            sl = price * (0.995 if is_buy else 1.005)
            tp = price * (1.01 if is_buy else 0.99)
        self._spin_entry.setValue(price)
        self._spin_sl.setValue(sl)
        self._spin_tp.setValue(tp)
        self._spin_exit.setValue(price)

    def quick_register_from_hotkey(
        self,
        side: Side,
        before_path: Path | None,
        *,
        custom_sl: float | None = None,
        custom_tp: float | None = None,
        market: MarketType = MarketType.CRYPTO,
        rr_risk: float = 1.0,
        rr_reward: float = 2.0,
        sl_atr_mult: float = 1.5,
    ) -> TradeRecord:
        """Registra una operación rápida respetando niveles personalizados (SL/TP y R:R)."""
        price = self._vm.watchlist_prices.get(self._vm.active_symbol, 0.0)
        sig = self._vm.signal
        if price <= 0.0 and sig is not None and sig.price > 0:
            price = sig.price
        indicators = dict(sig.indicators) if sig is not None else {}
        atr = float(indicators.get("atr", 0.0))

        # Prioridad 1: custom_sl/tp explícitos o niveles planeados en ViewModel para este lado
        planned = self._vm.planned_levels_for(self._vm.active_symbol, side)
        cand_sl = custom_sl if custom_sl is not None else (planned[0] if planned is not None else None)
        cand_tp = custom_tp if custom_tp is not None else (planned[1] if planned is not None else None)

        if (
            cand_sl is not None
            and cand_tp is not None
            and validate_sl_tp(side, price, cand_sl, cand_tp).valid
        ):
            sl, tp = cand_sl, cand_tp
        elif (
            sig is not None
            and sig.side is side
            and "stop_suggest" in sig.indicators
            and "target_suggest" in sig.indicators
        ):
            sl = sig.indicators["stop_suggest"]
            tp = compute_tp_from_rr(side, price, sl, rr_risk, rr_reward)
        elif atr > 0.0 and price > 0.0:
            sl = compute_sl_from_atr(side, price, atr, sl_atr_mult)
            tp = compute_tp_from_rr(side, price, sl, rr_risk, rr_reward)
        else:
            sl = price * (0.995 if side is Side.BUY else 1.005)
            tp = compute_tp_from_rr(side, price, sl, rr_risk, rr_reward)

        indicators.setdefault("original_sl", sl)
        ctx = self._vm.strategy_context
        trade = self._service.open_trade(
            market=market,
            symbol=self._vm.active_symbol,
            timeframe=self._vm.active_timeframe,
            side=side,
            entry_price=price,
            stop_loss=sl,
            take_profit=tp,
            origin="signal" if sig is not None else "hotkey",
            before_screenshot=before_path,
            indicators_snapshot=indicators,
            strategy_group_id=self._vm.active_group_id,
            regime=ctx.regime if ctx is not None else "",
            mtf_trend=ctx.mtf_direction if ctx is not None else "",
            mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
        )
        self._selected_trade_id = trade.trade_id
        self.refresh()
        return trade

    def _on_open_trade(self) -> None:
        entry = self._spin_entry.value()
        sl = self._spin_sl.value()
        tp = self._spin_tp.value()
        if entry <= 0.0:
            self._prefill_from_market()
            entry = self._spin_entry.value()
            sl = self._spin_sl.value()
            tp = self._spin_tp.value()
        side = Side.BUY if self._cmb_side.currentText() == "COMPRA" else Side.SELL
        before_path = self._capture_cb("antes") if self._capture_cb is not None else None
        sig = self._vm.signal
        ctx = self._vm.strategy_context
        trade = self._service.open_trade(
            market=MarketType.CRYPTO,
            symbol=self._vm.active_symbol,
            timeframe=self._vm.active_timeframe,
            side=side,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            origin="manual",
            before_screenshot=before_path,
            indicators_snapshot=dict(sig.indicators) if sig is not None else {},
            strategy_group_id=self._vm.active_group_id,
            regime=ctx.regime if ctx is not None else "",
            mtf_trend=ctx.mtf_direction if ctx is not None else "",
            mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
        )
        self._selected_trade_id = trade.trade_id
        self.refresh()

    def close_trade_with_confirmation(
        self,
        trade_id: str,
        *,
        exit_price: float | None = None,
        confirm: bool = True,
        worst_price: float | None = None,
        best_price: float | None = None,
    ) -> TradeRecord | None:
        """Cierra una operación mostrando un modal claro de confirmación y consecuencias."""
        trade = next((t for t in self._trades if t.trade_id == trade_id), None)
        if trade is None:
            self.refresh()
            trade = next((t for t in self._trades if t.trade_id == trade_id), None)
        if trade is None:
            return None

        resolved_exit = (
            exit_price
            if exit_price is not None and exit_price > 0.0
            else self._vm.watchlist_prices.get(trade.symbol, trade.entry_price)
        )
        if resolved_exit <= 0.0:
            resolved_exit = trade.entry_price

        if confirm:
            from trader.domain.journal.metrics import calculate_trade_outcome

            est_pnl, est_r = calculate_trade_outcome(
                side=trade.side,
                entry_price=trade.entry_price,
                stop_loss=trade.stop_loss,
                exit_price=resolved_exit,
                risk_amount=100.0,
            )
            side_txt = "COMPRA" if trade.side is Side.BUY else "VENTA"
            verdict_txt = "GANANCIA" if est_pnl >= 0 else "PÉRDIDA"
            msg = QMessageBox(self)
            msg.setWindowTitle("Confirmar cierre de operación")
            msg.setIcon(QMessageBox.Icon.Question)
            msg.setText(f"¿Deseas cerrar tu operación de {side_txt} en {trade.symbol}?")
            msg.setInformativeText(
                f"Entrada: {trade.entry_price:,.5f}  →  Cierre: {resolved_exit:,.5f}\n"
                f"Resultado estimado ({verdict_txt}): {est_pnl:+.2f} ({est_r:+.2f}R)\n\n"
                "Qué pasará al confirmar:\n"
                "• Se guardará el resultado definitivo en tu Diario.\n"
                "• Se tomará la captura 'Después' (si tienes región configurada).\n"
                "• Se quitarán tus líneas de posición abierta (MI ENTRADA / MI SL / MI TP) del gráfico.\n"
                "  (Nota: si el motor tiene una señal en vivo activa, seguirás viendo las líneas punteadas de sugerencia)."
            )
            btn_yes = msg.addButton("Sí, cerrar operación", QMessageBox.ButtonRole.AcceptRole)
            msg.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole)
            msg.exec()
            if msg.clickedButton() is not btn_yes:
                return None

        after_path = self._capture_cb("despues") if self._capture_cb is not None else None
        closed = self._service.close_trade(
            trade_id,
            exit_price=resolved_exit,
            after_screenshot=after_path,
            worst_price=worst_price,
            best_price=best_price,
        )
        self.refresh()
        return closed

    def _on_close_selected_trade(self) -> None:
        if self._selected_trade_id is None:
            return
        exit_p = self._spin_exit.value()
        self.close_trade_with_confirmation(
            self._selected_trade_id,
            exit_price=exit_p if exit_p > 0.0 else None,
            confirm=True,
        )

    def _set_star_score(self, score: int) -> None:
        self._selected_score = max(1, min(5, score))
        for idx, btn in enumerate(self._star_buttons, start=1):
            active = idx <= self._selected_score
            btn.setText("★" if active else "☆")
            color = COLOR_AMBER if active else TEXT_MUTED
            btn.setStyleSheet(f"color: {color}; font-size: 16px; padding: 2px;")

    def _on_trade_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._trades):
            self._selected_trade_id = None
            return
        trade = self._trades[row]
        self._selected_trade_id = trade.trade_id
        side_txt = "COMPRA" if trade.side is Side.BUY else "VENTA"
        r_txt = f"{trade.r_multiple:+.2f}R" if trade.r_multiple is not None else "ABIERTA"
        self._lbl_audit_hdr.setText(f"3. Auditoría · {trade.symbol} {side_txt} ({r_txt})")
        self._set_star_score(trade.execution_score or 4)
        self._txt_trade_notes.setPlainText(trade.notes)
        for tag, btn in self._tag_buttons.items():
            btn.setChecked(tag in trade.error_tags)
        self._set_thumb(self._lbl_before_img, trade.before_screenshot, "Antes (sin captura)")
        self._set_thumb(self._lbl_after_img, trade.after_screenshot, "Después (sin captura)")

    @staticmethod
    def _set_thumb(label: QLabel, path: Path | None, empty_text: str) -> None:
        if path is not None and path.exists():
            pix = QPixmap(str(path))
            if not pix.isNull():
                label.setPixmap(
                    pix.scaled(
                        220,
                        105,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                return
        label.setPixmap(QPixmap())
        label.setText(empty_text)

    def _on_save_audit(self) -> None:
        if self._selected_trade_id is None:
            return
        chosen = [tag for tag, btn in self._tag_buttons.items() if btn.isChecked()]
        self._service.audit_trade(
            self._selected_trade_id,
            execution_score=self._selected_score,
            error_tags=chosen,
            notes=self._txt_trade_notes.toPlainText(),
        )
        self.refresh()

    def _on_save_daily_review(self) -> None:
        text = self._txt_reflection.toPlainText().strip()
        self._service.evaluate_day(self._active_day, reflection=text, improvement_action=text)
        self.refresh()

    def _render_weekly_errors(self, ranking: tuple[tuple[str, int], ...]) -> None:
        while self._weekly_errors_box.count():
            item = self._weekly_errors_box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if not ranking:
            empty = QLabel("Sin errores registrados esta semana.")
            empty.setObjectName("Muted")
            self._weekly_errors_box.addWidget(empty)
            return
        max_cnt = max(cnt for _, cnt in ranking)
        for tag, cnt in ranking[:5]:
            row_w = QWidget()
            r_lay = QHBoxLayout(row_w)
            r_lay.setContentsMargins(0, 0, 0, 0)
            lbl = QLabel(f"{tag} ({cnt})")
            lbl.setFixedWidth(145)
            bar = QProgressBar()
            bar.setRange(0, max_cnt)
            bar.setValue(cnt)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            bar.setStyleSheet(
                f"QProgressBar::chunk {{ background-color: {ACCENT_CYAN}; border-radius: 4px; }}"
            )
            r_lay.addWidget(lbl)
            r_lay.addWidget(bar, 1)
            self._weekly_errors_box.addWidget(row_w)

    def set_origin_filter(self, origin: str) -> None:
        """Cambia el carril visible ('manual', 'paper', 'gym', 'all') y recarga el Diario."""
        idx = self._cmb_origin_filter.findData(origin)
        if idx >= 0:
            self._cmb_origin_filter.blockSignals(True)
            self._cmb_origin_filter.setCurrentIndex(idx)
            self._cmb_origin_filter.blockSignals(False)
            self._origin_filter = origin
        self.refresh()

    def _on_origin_filter_changed(self, _index: int) -> None:
        val = self._cmb_origin_filter.currentData()
        self._origin_filter = str(val) if isinstance(val, str) else "manual"
        self.refresh()

    def _on_duel_window_changed(self, _index: int) -> None:
        val = self._cmb_duel_window.currentData()
        self._duel_days = int(val) if isinstance(val, int) else 30
        self.refresh()

    def latest_bias_notice(self) -> str:
        """Devuelve el aviso de sesgo más prioritario para mostrar en el panel En Vivo."""
        start_day = self._active_day - timedelta(days=self._duel_days - 1)
        window_trades = self._service.list_trades_range(start_day, self._active_day)
        biases = detect_behavioral_biases(
            window_trades,
            current_hour_utc=datetime.now(tz=UTC).hour,
        )
        return biases[0].message if biases else ""

    def refresh(self) -> None:
        review = self._service.evaluate_day(
            self._active_day,
            origin_filter=self._origin_filter,
        )
        self._trades = self._service.list_day_trades(
            self._active_day,
            origin_filter=self._origin_filter,
        )
        if self._origin_filter == "gym":
            self._lbl_trades_hdr.setText("Prácticas del Gimnasio (todas las sesiones)")
            self._lbl_verdict_sub.setText(
                "Mostrando tu historial completo de prácticas en Modo Gimnasio (aislado del Diario manual)."
            )
        else:
            self._lbl_trades_hdr.setText("Operaciones del día")
            self._lbl_verdict_sub.setText(
                "Registra y audita tus operaciones para evaluar tu disciplina."
            )

        # Actualizar Duelo Humano vs. Sistema + Detector de Sesgos
        start_day = self._active_day - timedelta(days=self._duel_days - 1)
        window_trades = self._service.list_trades_range(start_day, self._active_day)
        duel = compute_human_vs_system_duel(window_trades)
        m, s = duel.manual, duel.system
        diag_txt = " ".join(duel.diagnostics[:2])
        self._lbl_duel_summary.setText(
            f"Tú (Manual): {m.closed_trades} cerradas · WR {m.win_rate_pct:.0f}% · "
            f"{m.avg_r:+.2f}R · Plan {m.plan_adherence_pct:.0f}% · MAE/MFE {m.avg_mae_r:.2f}/{m.avg_mfe_r:.2f}R   |   "
            f"Sistema (Paper): {s.closed_trades} cerradas · WR {s.win_rate_pct:.0f}% · "
            f"{s.avg_r:+.2f}R · MAE/MFE {s.avg_mae_r:.2f}/{s.avg_mfe_r:.2f}R\n"
            f"Diagnóstico: {diag_txt}"
        )
        biases = detect_behavioral_biases(
            window_trades,
            current_hour_utc=datetime.now(tz=UTC).hour,
        )
        if biases:
            self._lbl_bias_alerts.setText("\n".join(f"⚠ {b.message}" for b in biases[:2]))
            self._lbl_bias_alerts.show()
        else:
            self._lbl_bias_alerts.hide()

        label_txt, color = _VERDICT_META.get(review.verdict, ("DÍA REGULAR", COLOR_NEUTRAL))
        self._lbl_verdict_pill.setText(
            f"{label_txt} • Disciplina {review.plan_adherence_pct:.0f}% • {review.avg_r:+.2f}R"
        )
        self._lbl_verdict_pill.setStyleSheet(
            f"padding: 6px 12px; border-radius: 8px; font-weight: 800; color: {color}; "
            f"border: 1px solid {color}; background-color: rgba(15, 23, 42, 220);"
        )

        self._kpi_wr[1].setText(f"{review.win_rate:.1f}%")
        self._kpi_pnl[1].setText(f"${review.net_pnl:+,.2f} ({review.avg_r:+.2f}R)")
        self._kpi_ops[1].setText(str(review.total_trades))
        self._kpi_plan[1].setText(f"{review.plan_adherence_pct:.0f}%")

        tilt = self._service.check_anti_tilt(self._active_day)
        if tilt is not None:
            self._tilt_banner.setText(f"⚠ ALERTA ANTI-TILT — {tilt.reason}")
            self._tilt_banner.show()
        else:
            self._tilt_banner.hide()

        self._trades_list.blockSignals(True)
        self._trades_list.clear()
        selected_row = -1
        for idx, t in enumerate(self._trades):
            side_txt = "COMPRA" if t.side is Side.BUY else "VENTA"
            status = f"{t.r_multiple:+.2f}R (${t.pnl:+,.2f})" if t.r_multiple is not None and t.pnl is not None else "ABIERTA"
            mae_mfe = (
                f" · MAE/MFE {t.mae_r:.1f}/{t.mfe_r:.1f}R"
                if (t.mae_r is not None and t.mfe_r is not None)
                else ""
            )
            tags_txt = f" · [{', '.join(t.error_tags)}]" if t.error_tags else ""
            when_txt = t.opened_at.strftime("%d/%m %H:%M")
            self._trades_list.addItem(
                QListWidgetItem(
                    f"[{t.origin}] {when_txt} · {t.symbol} {t.timeframe} · {side_txt} · {status}{mae_mfe}{tags_txt}"
                )
            )
            if t.trade_id == self._selected_trade_id:
                selected_row = idx
        self._trades_list.blockSignals(False)

        if selected_row >= 0:
            self._trades_list.setCurrentRow(selected_row)
            self._on_trade_selected(selected_row)
        elif self._trades:
            self._trades_list.setCurrentRow(len(self._trades) - 1)
            self._on_trade_selected(len(self._trades) - 1)

        if review.reflection and not self._txt_reflection.toPlainText().strip():
            self._txt_reflection.setPlainText(review.reflection)

        self._render_weekly_errors(
            self._service.weekly_error_ranking(self._active_day, origin_filter=self._origin_filter)
        )
