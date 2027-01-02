"""Vista del Diario de Trading y Evaluación Diaria — Diseño cognitivo ordenado con feedback inmediato."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPixmap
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
    QTabWidget,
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
from trader.domain.analysis.chartist import CHARTIST_PATTERN_NAMES, is_chartist_pattern
from trader.domain.journal.context import normalize_origin
from trader.domain.journal.duel import compute_human_vs_system_duel, detect_behavioral_biases
from trader.domain.journal.metrics import compute_daily_review
from trader.domain.journal.levels import (
    compute_sl_from_atr,
    compute_tp_from_rr,
    validate_sl_tp,
)
from trader.domain.models import DayVerdict, MarketType, Side, TradeRecord


def _is_imported_trade(trade: TradeRecord) -> bool:
    return "[Importado" in (trade.notes or "")


def _format_local_dt(dt: datetime) -> str:
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return aware.astimezone().strftime("%d/%m %H:%M")

_VERDICT_META: dict[DayVerdict, tuple[str, str]] = {
    DayVerdict.EXCELLENT: ("EXCELENTE DÍA", COLOR_GREEN),
    DayVerdict.GOOD: ("BUEN DÍA", COLOR_GREEN),
    DayVerdict.FAIR: ("DÍA REGULAR", COLOR_AMBER),
    DayVerdict.BAD: ("MAL DÍA", COLOR_RED),
}


class JournalWidget(QWidget):
    """Panel cognitivo del Diario: Operaciones/Auditoría, Evaluación del Día y Duelo Humano vs. Sistema."""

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
        self._period_filter: str = "24h"
        self._duel_days: int = 30
        self._trades: list[TradeRecord] = []
        self._selected_trade_id: str | None = None
        self._last_saved_reflection: str = ""
        self._loading_trade_ui: bool = False
        self._user_wants_thumbs: bool = False

        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.timeout.connect(self._hide_feedback)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background-color: {BG_DARK}; border: none; }}")

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(4, 4, 8, 10)
        root.setSpacing(10)

        # 1) Encabezado superior: ¿Hoy fue un buen día? + Carril + Veredicto
        self._verdict_banner = QFrame()
        self._verdict_banner.setObjectName("Panel")
        vb_lay = QHBoxLayout(self._verdict_banner)
        vb_lay.setContentsMargins(14, 10, 14, 10)
        vb_lay.setSpacing(10)

        left_vb = QVBoxLayout()
        left_vb.setSpacing(2)
        lbl_q = QLabel("¿Hoy fue un buen día?")
        lbl_q.setObjectName("Title")
        self._lbl_verdict_sub = QLabel("Revisa tus operaciones, audita tu disciplina y guarda tu conclusión diaria.")
        self._lbl_verdict_sub.setObjectName("Muted")
        left_vb.addWidget(lbl_q)
        left_vb.addWidget(self._lbl_verdict_sub)
        vb_lay.addLayout(left_vb, 1)

        lbl_orig = QLabel("Carril:")
        lbl_orig.setObjectName("Muted")
        self._cmb_origin_filter = QComboBox()
        self._cmb_origin_filter.addItem("Auto / Paper (Este PC)", "paper")
        self._cmb_origin_filter.addItem("Manual (En Vivo)", "manual")
        self._cmb_origin_filter.addItem("Importadas (Móvil / Otros)", "imported")
        self._cmb_origin_filter.addItem("Gimnasio (Replay)", "gym")
        self._cmb_origin_filter.addItem("Todos (PC + Importadas)", "all")
        self._cmb_origin_filter.setCurrentIndex(1)  # mantiene default 'manual' hasta que Paper esté activo
        self._cmb_origin_filter.setToolTip(
            "Separa operaciones ejecutadas en este PC de las importadas de otro dispositivo, Manual y Gimnasio."
        )
        self._cmb_origin_filter.currentIndexChanged.connect(self._on_origin_filter_changed)
        vb_lay.addWidget(lbl_orig)
        vb_lay.addWidget(self._cmb_origin_filter)

        lbl_per = QLabel("Periodo:")
        lbl_per.setObjectName("Muted")
        self._cmb_period_filter = QComboBox()
        self._cmb_period_filter.addItem("Últimas 24h", "24h")
        self._cmb_period_filter.addItem("Hoy (local)", "today")
        self._cmb_period_filter.addItem("Últimos 7 días", "7d")
        self._cmb_period_filter.setToolTip(
            "Ventana temporal en tu hora local para ver fácilmente qué ocurrió hoy sin perder operaciones tras medianoche."
        )
        self._cmb_period_filter.currentIndexChanged.connect(self._on_period_filter_changed)
        vb_lay.addWidget(lbl_per)
        vb_lay.addWidget(self._cmb_period_filter)

        self._lbl_verdict_pill = QLabel("DÍA REGULAR • Disciplina 100%")
        self._lbl_verdict_pill.setStyleSheet(
            f"padding: 6px 12px; border-radius: 8px; font-weight: 800; color: {COLOR_AMBER}; "
            f"border: 1px solid {COLOR_AMBER};"
        )
        vb_lay.addWidget(self._lbl_verdict_pill)
        root.addWidget(self._verdict_banner)

        # 2) Banner Alerta Anti-Tilt (solo visible cuando se dispara)
        self._tilt_banner = QLabel("")
        self._tilt_banner.setWordWrap(True)
        self._tilt_banner.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.22); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; border-radius: 8px; padding: 8px 12px; font-weight: 700;"
        )
        self._tilt_banner.hide()
        root.addWidget(self._tilt_banner)

        # 3) Banner de confirmación visual inmediata (toast de feedback de botones)
        self._feedback_banner = QLabel("")
        self._feedback_banner.setWordWrap(True)
        self._feedback_banner.hide()
        root.addWidget(self._feedback_banner)

        # 4) 4 tarjetas KPI compactas (resumen siempre visible)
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

        # 5) Cuerpo organizado en 3 pestañas limpias (sin saturar la pantalla)
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._tabs.addTab(self._build_operations_tab(), "1 · Operaciones y Auditoría")
        self._tabs.addTab(self._build_daily_review_tab(), "2 · Evaluación del Día")
        self._tabs.addTab(self._build_duel_tab(), "3 · Duelo: Tú vs. Sistema")
        root.addWidget(self._tabs, 1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

        self.refresh()

    # ------------------------------------------------------------------
    # Feedback visual inmediato para todas las acciones del usuario
    # ------------------------------------------------------------------

    def _show_feedback(self, message: str, *, kind: str = "ok", duration_ms: int = 5500) -> None:
        """Muestra confirmación clara arriba del Diario y la refleja en la barra inferior."""
        if kind == "ok":
            bg = "rgba(16, 185, 129, 0.18)"
            fg = COLOR_GREEN
            prefix = "✓ "
        elif kind == "warn":
            bg = "rgba(245, 158, 11, 0.18)"
            fg = COLOR_AMBER
            prefix = "⚠ "
        elif kind == "error":
            bg = "rgba(239, 68, 68, 0.20)"
            fg = COLOR_RED
            prefix = "✕ "
        else:
            bg = "rgba(56, 189, 248, 0.16)"
            fg = ACCENT_CYAN
            prefix = "ℹ "

        full = message if message.startswith(("✓", "⚠", "✕", "ℹ")) else f"{prefix}{message}"
        self._feedback_banner.setText(full)
        self._feedback_banner.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; "
            f"border-radius: 8px; padding: 8px 12px; font-weight: 700;"
        )
        self._feedback_banner.show()
        self._feedback_timer.start(duration_ms)
        self._vm.status_message.emit(full)

    def _hide_feedback(self) -> None:
        self._feedback_banner.hide()

    def _flash_button(self, btn: QPushButton, temp_text: str, restore_text: str, ms: int = 2200) -> None:
        """Cambia brevemente el texto del botón pulsado para dar confirmación táctil inmediata."""
        btn.setText(temp_text)
        QTimer.singleShot(ms, lambda b=btn, t=restore_text: b.setText(t))

    # ------------------------------------------------------------------
    # Construcción de tarjetas y pestañas limpias
    # ------------------------------------------------------------------

    @staticmethod
    def _make_kpi_card(title: str, value: str, tooltip: str = "") -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        if tooltip:
            card.setToolTip(tooltip)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(2)
        t = QLabel(title)
        t.setObjectName("Muted")
        v = QLabel(value)
        v.setStyleSheet("font-size: 16px; font-weight: 800;")
        lay.addWidget(t)
        lay.addWidget(v)
        return card, v

    def _build_operations_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(8)

        # Barra superior discreta para desplegar el formulario manual solo cuando se necesite
        tools_row = QHBoxLayout()
        tools_row.setSpacing(8)
        self._btn_toggle_quick_trade = QPushButton("＋ Registrar / Cerrar operación manual")
        self._btn_toggle_quick_trade.setCheckable(True)
        self._btn_toggle_quick_trade.setChecked(False)
        self._btn_toggle_quick_trade.setToolTip(
            "Despliega los campos para anotar o cerrar una operación manual directamente desde el Diario."
        )
        self._btn_toggle_quick_trade.toggled.connect(self._on_toggle_quick_trade)
        tools_row.addWidget(self._btn_toggle_quick_trade)

        self._btn_toggle_thumbs = QPushButton("Mostrar capturas Antes/Después")
        self._btn_toggle_thumbs.setCheckable(True)
        self._btn_toggle_thumbs.setChecked(False)
        self._btn_toggle_thumbs.setToolTip("Muestra u oculta las capturas de pantalla de la operación seleccionada.")
        self._btn_toggle_thumbs.toggled.connect(self._on_toggle_thumbs)
        tools_row.addWidget(self._btn_toggle_thumbs)

        tools_row.addStretch(1)
        self._lbl_ops_hint = QLabel("Selecciona una operación de la lista para auditarla a la derecha.")
        self._lbl_ops_hint.setObjectName("Muted")
        tools_row.addWidget(self._lbl_ops_hint)
        lay.addLayout(tools_row)

        # Formulario manual colapsable (oculto por defecto para no saturar)
        self._quick_trade_bar = self._build_quick_trade_bar()
        self._quick_trade_bar.hide()
        lay.addWidget(self._quick_trade_bar)

        # Sección separada: operaciones ABIERTAS ahora mismo en Auto / Paper (Este PC)
        self._open_auto_panel = QFrame()
        self._open_auto_panel.setObjectName("Panel")
        self._open_auto_panel.setStyleSheet(
            f"QFrame#Panel {{ border: 1px solid {ACCENT_CYAN}; background-color: rgba(56, 189, 248, 0.08); border-radius: 8px; }}"
        )
        oa_lay = QVBoxLayout(self._open_auto_panel)
        oa_lay.setContentsMargins(12, 8, 12, 8)
        oa_lay.setSpacing(4)
        self._lbl_open_auto_hdr = QLabel("● En curso ahora mismo · Auto / Paper (Este PC)")
        self._lbl_open_auto_hdr.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 800;")
        self._lbl_open_auto_body = QLabel("")
        self._lbl_open_auto_body.setWordWrap(True)
        self._lbl_open_auto_body.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 600;")
        oa_lay.addWidget(self._lbl_open_auto_hdr)
        oa_lay.addWidget(self._lbl_open_auto_body)
        self._open_auto_panel.hide()
        lay.addWidget(self._open_auto_panel)

        # Cuerpo principal: 2 columnas respirables (Lista 55% | Auditoría 45%)
        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._build_trades_panel(), 11)
        body.addWidget(self._build_audit_panel(), 9)
        lay.addLayout(body, 1)
        return page

    def _build_quick_trade_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("Panel")
        bar.setMinimumWidth(0)
        v_lay = QVBoxLayout(bar)
        v_lay.setContentsMargins(12, 10, 12, 10)
        v_lay.setSpacing(8)

        lbl_info = QLabel("Registro manual rápido (usa 'Usar precio actual' para rellenar desde el gráfico activo)")
        lbl_info.setObjectName("Muted")
        v_lay.addWidget(lbl_info)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self._cmb_side = QComboBox()
        self._cmb_side.addItems(["COMPRA", "VENTA"])
        self._cmb_side.setMinimumWidth(96)
        row1.addWidget(self._cmb_side)

        self._spin_entry = self._price_spin("Entrada: ")
        self._spin_sl = self._price_spin("SL: ")
        self._spin_tp = self._price_spin("TP: ")
        self._spin_exit = self._price_spin("Salida: ")
        for sp in (self._spin_entry, self._spin_sl, self._spin_tp):
            row1.addWidget(sp)

        self._btn_prefill = QPushButton("Usar precio actual")
        self._btn_prefill.setIcon(app_icon("center", ACCENT_CYAN))
        self._btn_prefill.clicked.connect(self._prefill_from_market)
        row1.addWidget(self._btn_prefill)
        row1.addStretch(1)
        v_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self._btn_open_trade = QPushButton("1. Registrar (Antes)")
        self._btn_open_trade.setIcon(app_icon("capture", COLOR_GREEN))
        self._btn_open_trade.clicked.connect(self._on_open_trade)
        row2.addWidget(self._btn_open_trade)

        row2.addWidget(self._spin_exit)
        self._btn_close_trade = QPushButton("2. Cerrar seleccionada (Después)")
        self._btn_close_trade.setIcon(app_icon("confirm", COLOR_AMBER))
        self._btn_close_trade.clicked.connect(self._on_close_selected_trade)
        row2.addWidget(self._btn_close_trade)
        row2.addStretch(1)
        v_lay.addLayout(row2)

        return bar

    @staticmethod
    def _price_spin(prefix: str) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setPrefix(prefix)
        sp.setDecimals(5)
        sp.setRange(0.0, 10_000_000.0)
        sp.setSingleStep(10.0)
        sp.setMinimumWidth(156)
        return sp

    def _build_trades_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        hdr_row = QHBoxLayout()
        self._lbl_trades_hdr = QLabel("Operaciones del día")
        self._lbl_trades_hdr.setObjectName("Title")
        self._lbl_trades_count = QLabel("0 registros")
        self._lbl_trades_count.setObjectName("Muted")
        hdr_row.addWidget(self._lbl_trades_hdr)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self._lbl_trades_count)
        lay.addLayout(hdr_row)

        self._trades_list = QListWidget()
        self._trades_list.setMinimumHeight(230)
        self._trades_list.currentRowChanged.connect(self._on_trade_selected)
        lay.addWidget(self._trades_list, 1)

        # Miniaturas Antes / Después (ocultas si no hay capturas y el usuario no pidió verlas)
        self._thumbs_container = QWidget()
        thumbs = QHBoxLayout(self._thumbs_container)
        thumbs.setContentsMargins(0, 4, 0, 0)
        thumbs.setSpacing(8)
        self._lbl_before_img = self._make_thumb("Antes (sin captura)")
        self._lbl_after_img = self._make_thumb("Después (sin captura)")
        thumbs.addWidget(self._lbl_before_img, 1)
        thumbs.addWidget(self._lbl_after_img, 1)
        self._thumbs_container.hide()
        lay.addWidget(self._thumbs_container)
        return panel

    @staticmethod
    def _make_thumb(placeholder: str) -> QLabel:
        lbl = QLabel(placeholder)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setFixedHeight(104)
        lbl.setStyleSheet(
            f"background-color: #0f172a; border: 1px dashed {BORDER_SUBTLE}; "
            f"border-radius: 6px; color: {TEXT_MUTED}; font-size: 11px;"
        )
        return lbl

    def _build_audit_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        self._lbl_audit_hdr = QLabel("Auditoría · selecciona una operación")
        self._lbl_audit_hdr.setObjectName("Title")
        hdr.addWidget(self._lbl_audit_hdr, 1)
        lay.addLayout(hdr)

        self._lbl_audit_meta = QLabel("Haz clic en cualquier operación de la izquierda para calificar tu ejecución.")
        self._lbl_audit_meta.setObjectName("Muted")
        self._lbl_audit_meta.setWordWrap(True)
        lay.addWidget(self._lbl_audit_meta)

        score_row = QHBoxLayout()
        score_row.setSpacing(4)
        score_row.addWidget(QLabel("Ejecución:"))
        self._selected_score: int = 4
        self._star_buttons: list[QPushButton] = []
        for star_val in range(1, 6):
            sbtn = QPushButton("★")
            sbtn.setFixedWidth(34)
            sbtn.setToolTip(f"Calificar ejecución con {star_val} de 5 estrellas (independiente de si ganó o perdió)")
            sbtn.clicked.connect(lambda _c, v=star_val: self._on_star_clicked(v))
            score_row.addWidget(sbtn)
            self._star_buttons.append(sbtn)
        self._set_star_score(4)
        score_row.addStretch(1)
        lay.addLayout(score_row)

        lbl_tags = QLabel("Etiquetas de error (marca solo si rompiste tu plan):")
        lbl_tags.setObjectName("Muted")
        lay.addWidget(lbl_tags)

        grid = QGridLayout()
        grid.setSpacing(6)
        self._tag_buttons: dict[str, QPushButton] = {}
        for idx, tag in enumerate(self._service.list_error_tags()):
            btn = QPushButton(tag)
            btn.setCheckable(True)
            btn.toggled.connect(self._mark_audit_dirty)
            grid.addWidget(btn, idx // 3, idx % 3)
            self._tag_buttons[tag] = btn
        lay.addLayout(grid)

        self._txt_trade_notes = QTextEdit()
        self._txt_trade_notes.setPlaceholderText("Observaciones de esta operación (qué salió bien o qué ajustarías)...")
        self._txt_trade_notes.setMinimumHeight(76)
        self._txt_trade_notes.textChanged.connect(self._mark_audit_dirty)
        lay.addWidget(self._txt_trade_notes, 1)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self._lbl_audit_status = QLabel("Sin operación seleccionada")
        self._lbl_audit_status.setObjectName("Muted")
        footer.addWidget(self._lbl_audit_status, 1)

        self._btn_save_audit = QPushButton("Guardar auditoría")
        self._btn_save_audit.setIcon(app_icon("save", ACCENT_CYAN))
        self._btn_save_audit.clicked.connect(self._on_save_audit)
        footer.addWidget(self._btn_save_audit)
        lay.addLayout(footer)
        return panel

    def _build_daily_review_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(10)

        # Tarjeta 1: Evaluación y acción de mejora del día
        rev_card = QFrame()
        rev_card.setObjectName("Panel")
        r_lay = QVBoxLayout(rev_card)
        r_lay.setContentsMargins(14, 12, 14, 12)
        r_lay.setSpacing(8)

        r_hdr = QHBoxLayout()
        lbl_ref = QLabel("Evaluación y acción de mejora del día")
        lbl_ref.setObjectName("Title")
        self._lbl_review_status = QLabel("Sin guardar hoy")
        self._lbl_review_status.setObjectName("Muted")
        r_hdr.addWidget(lbl_ref)
        r_hdr.addStretch(1)
        r_hdr.addWidget(self._lbl_review_status)
        r_lay.addLayout(r_hdr)

        lbl_ref_help = QLabel(
            "Resume en 1–3 líneas qué funcionó hoy y qué ajuste concreto aplicarás en la próxima sesión."
        )
        lbl_ref_help.setObjectName("Muted")
        lbl_ref_help.setWordWrap(True)
        r_lay.addWidget(lbl_ref_help)

        self._txt_reflection = QTextEdit()
        self._txt_reflection.setPlaceholderText(
            "Ej.: Probando modo Auto en 5m/15m; las operaciones con MTF a favor fueron más limpias..."
        )
        self._txt_reflection.setMinimumHeight(115)
        self._txt_reflection.textChanged.connect(self._on_reflection_changed)
        r_lay.addWidget(self._txt_reflection)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._btn_save_day = QPushButton("Guardar evaluación del día")
        self._btn_save_day.setIcon(app_icon("save", COLOR_GREEN))
        self._btn_save_day.setMinimumHeight(34)
        self._btn_save_day.clicked.connect(self._on_save_daily_review)
        btn_row.addWidget(self._btn_save_day)
        r_lay.addLayout(btn_row)
        lay.addWidget(rev_card)

        # Tarjeta 2: Errores frecuentes de la semana (últimos 7 días)
        err_card = QFrame()
        err_card.setObjectName("Panel")
        e_lay = QVBoxLayout(err_card)
        e_lay.setContentsMargins(14, 12, 14, 12)
        e_lay.setSpacing(8)

        lbl_week = QLabel("Errores frecuentes de la semana (últimos 7 días)")
        lbl_week.setObjectName("Title")
        e_lay.addWidget(lbl_week)

        self._weekly_errors_box = QVBoxLayout()
        self._weekly_errors_box.setSpacing(6)
        e_lay.addLayout(self._weekly_errors_box)
        lay.addWidget(err_card)

        lay.addStretch(1)
        return page

    def _build_duel_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(10)

        self._duel_card = QFrame()
        self._duel_card.setObjectName("Panel")
        duel_lay = QVBoxLayout(self._duel_card)
        duel_lay.setContentsMargins(14, 12, 14, 12)
        duel_lay.setSpacing(10)

        d_hdr = QHBoxLayout()
        lbl_duel_t = QLabel("Duelo: Tú (Manual) vs. Sistema (Paper) + MAE/MFE")
        lbl_duel_t.setObjectName("Title")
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

        # Dos tarjetas comparativas claras lado a lado
        cards_row = QHBoxLayout()
        cards_row.setSpacing(10)
        self._duel_manual_card, self._lbl_duel_manual = self._make_duel_side_card("Tú (Manual)", ACCENT_CYAN)
        self._duel_system_card, self._lbl_duel_system = self._make_duel_side_card("Sistema (Paper / Auto)", COLOR_GREEN)
        cards_row.addWidget(self._duel_manual_card, 1)
        cards_row.addWidget(self._duel_system_card, 1)
        duel_lay.addLayout(cards_row)

        # Resumen/diagnóstico textual unificado (mantiene compatibilidad y síntesis clara)
        self._lbl_duel_summary = QLabel("")
        self._lbl_duel_summary.setWordWrap(True)
        self._lbl_duel_summary.setStyleSheet(
            f"background-color: rgba(15, 23, 42, 160); color: {TEXT_PRIMARY}; "
            f"border: 1px solid {BORDER_SUBTLE}; border-radius: 8px; padding: 10px 12px; font-weight: 600;"
        )
        duel_lay.addWidget(self._lbl_duel_summary)

        self._lbl_bias_alerts = QLabel("")
        self._lbl_bias_alerts.setWordWrap(True)
        self._lbl_bias_alerts.setStyleSheet(
            f"background-color: rgba(245, 158, 11, 0.14); color: {COLOR_AMBER}; "
            f"border: 1px solid {COLOR_AMBER}; border-radius: 8px; padding: 8px 10px; font-weight: 700;"
        )
        self._lbl_bias_alerts.hide()
        duel_lay.addWidget(self._lbl_bias_alerts)

        lay.addWidget(self._duel_card)
        lay.addStretch(1)
        return page

    @staticmethod
    def _make_duel_side_card(title: str, accent: str) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(6)
        hdr = QLabel(title)
        hdr.setStyleSheet(f"color: {accent}; font-weight: 800;")
        body = QLabel("Sin operaciones cerradas en este periodo.")
        body.setWordWrap(True)
        body.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 600;")
        c_lay.addWidget(hdr)
        c_lay.addWidget(body)
        return card, body

    # ------------------------------------------------------------------
    # Interacciones y acciones con feedback claro
    # ------------------------------------------------------------------

    def _on_toggle_quick_trade(self, checked: bool) -> None:
        self._quick_trade_bar.setVisible(checked)
        self._btn_toggle_quick_trade.setText(
            "− Ocultar registro manual" if checked else "＋ Registrar / Cerrar operación manual"
        )

    def _on_toggle_thumbs(self, checked: bool) -> None:
        self._user_wants_thumbs = checked
        self._btn_toggle_thumbs.setText(
            "Ocultar capturas Antes/Después" if checked else "Mostrar capturas Antes/Después"
        )
        self._sync_thumbs_visibility()

    def _sync_thumbs_visibility(self) -> None:
        trade = next((t for t in self._trades if t.trade_id == self._selected_trade_id), None)
        has_img = bool(
            trade is not None
            and (
                (trade.before_screenshot is not None and trade.before_screenshot.exists())
                or (trade.after_screenshot is not None and trade.after_screenshot.exists())
            )
        )
        self._thumbs_container.setVisible(self._user_wants_thumbs or has_img)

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
        if price <= 0.0:
            self._show_feedback(
                f"Aún no hay precio en vivo para {self._vm.active_symbol}; escribe los valores manualmente.",
                kind="warn",
            )
            return
        self._spin_entry.setValue(price)
        self._spin_sl.setValue(sl)
        self._spin_tp.setValue(tp)
        self._spin_exit.setValue(price)
        self._show_feedback(
            f"Precios cargados desde {self._vm.active_symbol} ({price:,.5f}).",
            kind="info",
            duration_ms=3500,
        )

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
        if entry <= 0.0:
            self._show_feedback("Ingresa un precio de entrada válido mayor a 0 antes de registrar.", kind="warn")
            return
        side = Side.BUY if self._cmb_side.currentText() == "COMPRA" else Side.SELL
        val = validate_sl_tp(side, entry, sl, tp)
        if not val.valid:
            self._show_feedback(f"Niveles inválidos: {val.reason}", kind="warn")
            return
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
        side_txt = "COMPRA" if side is Side.BUY else "VENTA"
        self._flash_button(self._btn_open_trade, "✓ Registrada", "1. Registrar (Antes)")
        self._show_feedback(
            f"Operación manual registrada: {side_txt} {trade.symbol} @ {entry:,.5f} (SL {sl:,.5f} / TP {tp:,.5f}).",
            kind="ok",
        )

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
            self._show_feedback("No se encontró la operación seleccionada para cerrar.", kind="warn")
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
                "• Se quitarán tus líneas de posición abierta (MI ENTRADA / MI SL / MI TP) del gráfico."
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
        r_str = f"{closed.r_multiple:+.2f}R" if closed.r_multiple is not None else ""
        pnl_str = f" (${closed.pnl:+,.2f})" if closed.pnl is not None else ""
        self._show_feedback(
            f"Operación cerrada en {closed.symbol} @ {resolved_exit:,.5f} · {r_str}{pnl_str}.",
            kind="ok",
        )
        return closed

    def _on_close_selected_trade(self) -> None:
        if self._selected_trade_id is None:
            self._show_feedback("Primero selecciona una operación abierta en la lista de la izquierda.", kind="warn")
            return
        trade = next((t for t in self._trades if t.trade_id == self._selected_trade_id), None)
        if trade is not None and trade.closed_at is not None:
            self._show_feedback(
                f"La operación en {trade.symbol} ya está cerrada. Selecciona una marcada como ABIERTA.",
                kind="warn",
            )
            return
        exit_p = self._spin_exit.value()
        closed = self.close_trade_with_confirmation(
            self._selected_trade_id,
            exit_price=exit_p if exit_p > 0.0 else None,
            confirm=True,
        )
        if closed is not None:
            self._flash_button(self._btn_close_trade, "✓ Cerrada", "2. Cerrar seleccionada (Después)")

    def _on_star_clicked(self, score: int) -> None:
        self._set_star_score(score)
        self._mark_audit_dirty()

    def _set_star_score(self, score: int) -> None:
        self._selected_score = max(1, min(5, score))
        for idx, btn in enumerate(self._star_buttons, start=1):
            active = idx <= self._selected_score
            btn.setText("★" if active else "☆")
            color = COLOR_AMBER if active else TEXT_MUTED
            btn.setStyleSheet(f"color: {color}; font-size: 16px; padding: 2px;")

    def _mark_audit_dirty(self) -> None:
        if self._loading_trade_ui or self._selected_trade_id is None:
            return
        self._lbl_audit_status.setText("Cambios sin guardar")
        self._lbl_audit_status.setStyleSheet(f"color: {COLOR_AMBER}; font-weight: 700;")

    def _on_reflection_changed(self) -> None:
        cur = self._txt_reflection.toPlainText().strip()
        if cur != self._last_saved_reflection:
            self._lbl_review_status.setText("Cambios sin guardar")
            self._lbl_review_status.setStyleSheet(f"color: {COLOR_AMBER}; font-weight: 700;")
        elif cur:
            self._lbl_review_status.setText("✓ Evaluación guardada")
            self._lbl_review_status.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700;")

    def _on_trade_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._trades):
            self._selected_trade_id = None
            self._lbl_audit_hdr.setText("Auditoría · selecciona una operación")
            self._lbl_audit_meta.setText("No hay operación seleccionada en este carril.")
            self._lbl_audit_status.setText("Sin operación seleccionada")
            self._lbl_audit_status.setStyleSheet(f"color: {TEXT_MUTED};")
            self._btn_save_audit.setEnabled(False)
            self._loading_trade_ui = True
            self._txt_trade_notes.clear()
            for btn in self._tag_buttons.values():
                btn.setChecked(False)
            self._loading_trade_ui = False
            self._set_thumb(self._lbl_before_img, None, "Antes (sin captura)")
            self._set_thumb(self._lbl_after_img, None, "Después (sin captura)")
            self._sync_thumbs_visibility()
            return

        trade = self._trades[row]
        self._selected_trade_id = trade.trade_id
        self._btn_save_audit.setEnabled(True)
        side_txt = "COMPRA" if trade.side is Side.BUY else "VENTA"
        r_txt = f"{trade.r_multiple:+.2f}R" if trade.r_multiple is not None else "ABIERTA"
        self._lbl_audit_hdr.setText(f"{trade.symbol} · {side_txt} ({r_txt})")
        exit_txt = f" → Salida {trade.exit_price:,.5f}" if trade.exit_price is not None else " · ABIERTA"
        mae_txt = (
            f" · MAE/MFE {trade.mae_r:.2f}/{trade.mfe_r:.2f}R"
            if (trade.mae_r is not None and trade.mfe_r is not None)
            else ""
        )
        chartist_meta = (
            f" · Auxiliar Chartista: {CHARTIST_PATTERN_NAMES.get(trade.strategy_group_id, trade.strategy_group_id)}"
            if is_chartist_pattern(trade.strategy_group_id)
            else ""
        )
        self._lbl_audit_meta.setText(
            f"{'Importada (otro dispositivo)' if _is_imported_trade(trade) else 'Este PC'} · "
            f"Hora local: {_format_local_dt(trade.opened_at)} · "
            f"Origen: {trade.origin} ({trade.timeframe}){chartist_meta} · Entrada {trade.entry_price:,.5f}{exit_txt}{mae_txt}"
        )

        self._loading_trade_ui = True
        self._set_star_score(trade.execution_score or 4)
        self._txt_trade_notes.setPlainText(trade.notes)
        for tag, btn in self._tag_buttons.items():
            btn.setChecked(tag in trade.error_tags)
        self._loading_trade_ui = False

        if trade.execution_score is not None:
            self._lbl_audit_status.setText(f"✓ Auditada ({trade.execution_score}★)")
            self._lbl_audit_status.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700;")
        else:
            self._lbl_audit_status.setText("Pendiente de calificar")
            self._lbl_audit_status.setStyleSheet(f"color: {TEXT_MUTED};")

        self._set_thumb(self._lbl_before_img, trade.before_screenshot, "Antes (sin captura)")
        self._set_thumb(self._lbl_after_img, trade.after_screenshot, "Después (sin captura)")
        self._sync_thumbs_visibility()

    @staticmethod
    def _set_thumb(label: QLabel, path: Path | None, empty_text: str) -> None:
        if path is not None and path.exists():
            pix = QPixmap(str(path))
            if not pix.isNull():
                label.setPixmap(
                    pix.scaled(
                        220,
                        98,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                return
        label.setPixmap(QPixmap())
        label.setText(empty_text)

    def _on_save_audit(self) -> None:
        if self._selected_trade_id is None:
            self._show_feedback("Selecciona primero una operación de la lista para guardar su auditoría.", kind="warn")
            return
        chosen = [tag for tag, btn in self._tag_buttons.items() if btn.isChecked()]
        updated = self._service.audit_trade(
            self._selected_trade_id,
            execution_score=self._selected_score,
            error_tags=chosen,
            notes=self._txt_trade_notes.toPlainText(),
        )
        self.refresh()
        now_hhmm = datetime.now().strftime("%H:%M")
        self._lbl_audit_status.setText(f"✓ Guardada ({self._selected_score}★ · {now_hhmm})")
        self._lbl_audit_status.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700;")
        self._flash_button(self._btn_save_audit, "✓ Guardada", "Guardar auditoría")
        tags_summary = f" · Errores: {', '.join(chosen)}" if chosen else " · Sin errores"
        self._show_feedback(
            f"Auditoría guardada en {updated.symbol} ({self._selected_score}★{tags_summary}).",
            kind="ok",
        )

    def _on_save_daily_review(self) -> None:
        text = self._txt_reflection.toPlainText().strip()
        if not text:
            self._show_feedback(
                "Escribe una breve reflexión o acción de mejora antes de guardar la evaluación del día.",
                kind="warn",
            )
            return
        self._service.evaluate_day(
            self._active_day,
            reflection=text,
            improvement_action=text,
            origin_filter=self._origin_filter,
        )
        self._last_saved_reflection = text
        now_hhmm = datetime.now().strftime("%H:%M")
        self.refresh()
        self._lbl_review_status.setText(f"✓ Guardada hoy a las {now_hhmm}")
        self._lbl_review_status.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700;")
        self._flash_button(self._btn_save_day, "✓ Evaluación guardada", "Guardar evaluación del día")
        self._show_feedback(
            f"Evaluación del día guardada correctamente ({now_hhmm}).",
            kind="ok",
        )

    def _render_weekly_errors(self, ranking: tuple[tuple[str, int], ...]) -> None:
        while self._weekly_errors_box.count():
            item = self._weekly_errors_box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if not ranking:
            empty = QLabel("Sin errores registrados esta semana. ¡Buena disciplina!")
            empty.setObjectName("Muted")
            self._weekly_errors_box.addWidget(empty)
            return
        max_cnt = max(cnt for _, cnt in ranking)
        for tag, cnt in ranking[:5]:
            row_w = QWidget()
            r_lay = QHBoxLayout(row_w)
            r_lay.setContentsMargins(0, 0, 0, 0)
            lbl = QLabel(f"{tag} ({cnt})")
            lbl.setFixedWidth(155)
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
        label = self._cmb_origin_filter.currentText()
        self._show_feedback(
            f"Mostrando carril '{label}' ({len(self._trades)} operaciones).",
            kind="info",
            duration_ms=2800,
        )

    def _on_period_filter_changed(self, _index: int) -> None:
        val = self._cmb_period_filter.currentData()
        self._period_filter = str(val) if isinstance(val, str) else "24h"
        self.refresh()

    def _load_filtered_trades(self) -> list[TradeRecord]:
        now_utc = datetime.now(tz=UTC)
        today_utc = now_utc.date()
        if self._origin_filter == "gym":
            return sorted(
                self._service.list_trades_by_origin("gym"),
                key=lambda t: t.opened_at,
                reverse=True,
            )

        if self._period_filter == "7d":
            raw = self._service.list_trades_range(today_utc - timedelta(days=7), today_utc + timedelta(days=1))
        elif self._period_filter == "today":
            local_today = datetime.now().astimezone().date()
            raw = self._service.list_trades_range(today_utc - timedelta(days=1), today_utc + timedelta(days=1))
            raw = [
                t
                for t in raw
                if (t.opened_at if t.opened_at.tzinfo else t.opened_at.replace(tzinfo=UTC))
                .astimezone()
                .date()
                == local_today
                or t.closed_at is None
            ]
        else:  # "24h"
            cutoff = now_utc - timedelta(hours=24)
            raw = self._service.list_trades_range(today_utc - timedelta(days=2), today_utc + timedelta(days=1))
            raw = [
                t
                for t in raw
                if (t.opened_at if t.opened_at.tzinfo else t.opened_at.replace(tzinfo=UTC)) >= cutoff
                or t.closed_at is None
            ]

        if self._origin_filter == "paper":
            filtered = [
                t for t in raw if normalize_origin(t.origin) == "paper" and not _is_imported_trade(t)
            ]
        elif self._origin_filter == "manual":
            filtered = [
                t for t in raw if normalize_origin(t.origin) == "manual" and not _is_imported_trade(t)
            ]
        elif self._origin_filter == "imported":
            filtered = [t for t in raw if _is_imported_trade(t)]
        else:  # "all"
            filtered = [t for t in raw if normalize_origin(t.origin) != "gym"]

        return sorted(filtered, key=lambda t: (t.closed_at is not None, -t.opened_at.timestamp()))

    def _refresh_open_auto_panel(self) -> None:
        today_utc = datetime.now(tz=UTC).date()
        recent = self._service.list_trades_range(today_utc - timedelta(days=7), today_utc + timedelta(days=1))
        open_auto = [
            t
            for t in recent
            if t.closed_at is None
            and normalize_origin(t.origin) == "paper"
            and not _is_imported_trade(t)
        ]
        if not open_auto:
            self._open_auto_panel.hide()
            return
        lines: list[str] = []
        for t in sorted(open_auto, key=lambda x: x.opened_at, reverse=True):
            side_txt = "COMPRA" if t.side is Side.BUY else "VENTA"
            src_txt = (
                f"Auxiliar: {CHARTIST_PATTERN_NAMES.get(t.strategy_group_id, t.strategy_group_id)}"
                if is_chartist_pattern(t.strategy_group_id)
                else (t.strategy_group_id or "Auto")
            )
            lines.append(
                f"• {_format_local_dt(t.opened_at)} · {t.symbol} {t.timeframe} · {side_txt} · "
                f"Entrada {t.entry_price:,.5f} · SL {t.stop_loss:,.5f} · TP {t.take_profit:,.5f} · [{src_txt}]"
            )
        self._lbl_open_auto_hdr.setText(
            f"● En curso ahora mismo · Auto / Paper en este PC ({len(open_auto)} abierta{'s' if len(open_auto) != 1 else ''})"
        )
        self._lbl_open_auto_body.setText("\n".join(lines))
        self._open_auto_panel.show()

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
        self._active_day = datetime.now(tz=UTC).date()
        self._refresh_open_auto_panel()
        self._trades = self._load_filtered_trades()
        saved_review = self._service.evaluate_day(
            self._active_day,
            origin_filter="all" if self._origin_filter == "imported" else self._origin_filter,
        )
        review = compute_daily_review(
            self._active_day,
            self._trades,
            reflection=saved_review.reflection,
            improvement_action=saved_review.improvement_action,
        )
        per_lbl = self._cmb_period_filter.currentText()
        if self._origin_filter == "gym":
            self._lbl_trades_hdr.setText("Prácticas del Gimnasio (todas las sesiones)")
            self._lbl_verdict_sub.setText(
                "Historial completo de prácticas en Modo Gimnasio (aislado del Diario manual)."
            )
        elif self._origin_filter == "paper":
            self._lbl_trades_hdr.setText(f"Auto / Paper en este PC ({per_lbl} · hora local)")
            self._lbl_verdict_sub.setText(
                "Solo operaciones ejecutadas por este PC (sin mezclar importadas del teléfono)."
            )
        elif self._origin_filter == "imported":
            self._lbl_trades_hdr.setText(f"Operaciones importadas de otros dispositivos ({per_lbl})")
            self._lbl_verdict_sub.setText(
                "Historial traído desde tu teléfono u otra PC (no afecta el saldo Paper de este PC)."
            )
        else:
            self._lbl_trades_hdr.setText(f"Operaciones ({per_lbl} · hora local)")
            self._lbl_verdict_sub.setText(
                "Revisa tus operaciones, audita tu disciplina y guarda tu conclusión diaria."
            )
        self._lbl_trades_count.setText(f"{len(self._trades)} registro(s)")

        # Actualizar Duelo Humano vs. Sistema + Detector de Sesgos
        start_day = self._active_day - timedelta(days=self._duel_days - 1)
        window_trades = self._service.list_trades_range(start_day, self._active_day)
        duel = compute_human_vs_system_duel(window_trades)
        m, s = duel.manual, duel.system
        self._lbl_duel_manual.setText(
            f"Cerradas: {m.closed_trades}  ·  Win Rate: {m.win_rate_pct:.0f}%\n"
            f"Promedio: {m.avg_r:+.2f}R  ·  Plan respetado: {m.plan_adherence_pct:.0f}%\n"
            f"MAE / MFE medio: {m.avg_mae_r:.2f}R / {m.avg_mfe_r:.2f}R"
        )
        self._lbl_duel_system.setText(
            f"Cerradas: {s.closed_trades}  ·  Win Rate: {s.win_rate_pct:.0f}%\n"
            f"Promedio: {s.avg_r:+.2f}R\n"
            f"MAE / MFE medio: {s.avg_mae_r:.2f}R / {s.avg_mfe_r:.2f}R"
        )
        diag_txt = " ".join(duel.diagnostics[:2])
        self._lbl_duel_summary.setText(
            f"Tú (Manual): {m.closed_trades} cerradas · WR {m.win_rate_pct:.0f}% · "
            f"{m.avg_r:+.2f}R · Plan {m.plan_adherence_pct:.0f}%   |   "
            f"Sistema (Paper): {s.closed_trades} cerradas · WR {s.win_rate_pct:.0f}% · {s.avg_r:+.2f}R\n"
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
            if t.r_multiple is not None and t.pnl is not None:
                status = f"{t.r_multiple:+.2f}R (${t.pnl:+,.2f})"
                item_color = COLOR_GREEN if t.r_multiple > 0 else (COLOR_RED if t.r_multiple < 0 else TEXT_PRIMARY)
            else:
                status = "● ABIERTA AHORA"
                item_color = ACCENT_CYAN
            dev_badge = "[Importado]" if _is_imported_trade(t) else "[PC]"
            mae_mfe = (
                f" · MAE/MFE {t.mae_r:.1f}/{t.mfe_r:.1f}R"
                if (t.mae_r is not None and t.mfe_r is not None)
                else ""
            )
            chartist_badge = (
                f" · [Auxiliar Chartista: {CHARTIST_PATTERN_NAMES.get(t.strategy_group_id, t.strategy_group_id)}]"
                if is_chartist_pattern(t.strategy_group_id)
                else ""
            )
            stars_txt = f" · {t.execution_score}★" if t.execution_score is not None else ""
            tags_txt = f" · [{', '.join(t.error_tags)}]" if t.error_tags else ""
            when_txt = _format_local_dt(t.opened_at)
            row_item = QListWidgetItem(
                f"{dev_badge} {when_txt} · {t.symbol} {t.timeframe} · {side_txt} · {status}{chartist_badge}{mae_mfe}{stars_txt}{tags_txt}"
            )
            row_item.setForeground(QColor(item_color))
            self._trades_list.addItem(row_item)
            if t.trade_id == self._selected_trade_id:
                selected_row = idx
        self._trades_list.blockSignals(False)

        if selected_row >= 0:
            self._trades_list.setCurrentRow(selected_row)
            self._on_trade_selected(selected_row)
        elif self._trades:
            self._trades_list.setCurrentRow(0)
            self._on_trade_selected(0)
        else:
            self._on_trade_selected(-1)

        saved_ref = (review.reflection or "").strip()
        self._last_saved_reflection = saved_ref
        if saved_ref and not self._txt_reflection.toPlainText().strip():
            self._txt_reflection.blockSignals(True)
            self._txt_reflection.setPlainText(saved_ref)
            self._txt_reflection.blockSignals(False)
        if saved_ref and self._txt_reflection.toPlainText().strip() == saved_ref:
            if not self._lbl_review_status.text().startswith("✓"):
                self._lbl_review_status.setText("✓ Evaluación guardada hoy")
                self._lbl_review_status.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 700;")
        elif not saved_ref and not self._txt_reflection.toPlainText().strip():
            self._lbl_review_status.setText("Sin evaluación guardada hoy")
            self._lbl_review_status.setStyleSheet(f"color: {TEXT_MUTED};")

        self._render_weekly_errors(
            self._service.weekly_error_ranking(
                self._active_day,
                origin_filter="all" if self._origin_filter == "imported" else self._origin_filter,
            )
        )
