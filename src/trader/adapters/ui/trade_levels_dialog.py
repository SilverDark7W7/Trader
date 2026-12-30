"""Ventana emergente para configurar o editar SL, TP y relación Riesgo:Beneficio (R:R)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from trader.adapters.ui.chart_widget import format_price_label
from trader.adapters.ui.icons import app_icon
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    build_app_qss,
)
from trader.config import UiPreferences
from trader.domain.journal.levels import (
    SlAdjustmentKind,
    audit_sl_adjustment,
    compute_sl_from_atr,
    compute_sl_from_pct,
    compute_tp_from_pct,
    compute_tp_from_rr,
    summarize_levels,
    validate_sl_lock,
)
from trader.domain.journal.risk_advisor import (
    RiskContext,
    RiskRecommendation,
    evaluate_trade_levels_warnings,
    recommend_trade_levels,
)
from trader.domain.models import Side

_RR_PRESETS: tuple[tuple[str, float, float], ...] = (
    ("0.5:1", 0.5, 1.0),
    ("1:1", 1.0, 1.0),
    ("1:1.5", 1.0, 1.5),
    ("1:2", 1.0, 2.0),
    ("1:3", 1.0, 3.0),
)
_ATR_PRESETS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)


class TradeLevelsDialog(QDialog):
    """Modal interactivo para personalizar SL, TP y R:R antes o durante una operación."""

    def __init__(
        self,
        *,
        symbol: str,
        side: Side,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        atr: float,
        is_open_trade: bool,
        current_price: float,
        prefs: UiPreferences,
        suggested_sl: float | None = None,
        suggested_tp: float | None = None,
        original_sl: float | None = None,
        risk_context: RiskContext | None = None,
        parent: object | None = None,
    ) -> None:
        super().__init__(parent)  # type: ignore[arg-type]
        self._symbol = symbol.upper()
        self._side = side
        self._entry = max(1e-9, float(entry_price))
        self._atr = max(0.0, float(atr))
        self._is_open = is_open_trade
        self._current_price = float(current_price) if current_price > 0 else self._entry
        self._prefs = prefs.normalized()
        self._risk_context: RiskContext = risk_context or RiskContext()
        self._lock_sl_widening: bool = self._prefs.lock_sl_widening
        self._sl_atr_mult: float = self._prefs.default_sl_atr_mult
        self._current_sl: float = float(stop_loss)
        self._original_sl = float(original_sl) if original_sl and original_sl > 0 else float(stop_loss)
        self._recommendation: RiskRecommendation = recommend_trade_levels(
            side=self._side,
            entry_price=self._entry,
            atr=self._atr,
            atr_pct=self._risk_context.atr_pct,
            regime=self._risk_context.regime,
            mtf_trend=self._risk_context.mtf_trend,
            relative_volume=self._risk_context.relative_volume,
            has_real_volume=self._risk_context.has_real_volume,
            strategy_group_id=self._risk_context.strategy_group_id,
            timeframe=self._risk_context.timeframe,
            historical_hint=self._risk_context.historical_hint,
        )
        self._suggested_sl = (
            float(suggested_sl)
            if suggested_sl is not None and suggested_sl > 0
            else compute_sl_from_atr(self._side, self._entry, self._atr, self._prefs.default_sl_atr_mult)
        )
        self._suggested_tp = (
            float(suggested_tp)
            if suggested_tp is not None and suggested_tp > 0
            else compute_tp_from_rr(
                self._side,
                self._entry,
                self._suggested_sl,
                self._prefs.default_rr_risk,
                self._prefs.default_rr_reward,
            )
        )
        self._decimals = 5 if self._entry < 10.0 else 2
        self._price_step = 0.00010 if self._entry < 10.0 else max(0.5, round(self._entry * 0.0005, 2))
        self._syncing = False

        mode_title = "Editar SL / TP en Vivo" if is_open_trade else "Ajustar SL / TP y R:R"
        self.setWindowTitle(f"Trader — {mode_title} ({self._symbol})")
        self.setWindowIcon(app_icon("shield", ACCENT_CYAN))
        self.setMinimumWidth(580)
        self.setStyleSheet(build_app_qss(self._prefs.font_size))
        spin_min_h = max(32, self._prefs.font_size + 18)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        root.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

        # Cabecera: Activo, Dirección y Entrada
        hdr = QFrame()
        hdr.setObjectName("Panel")
        h_lay = QHBoxLayout(hdr)
        h_lay.setContentsMargins(12, 10, 12, 10)
        side_txt = "COMPRA" if self._side is Side.BUY else "VENTA"
        side_col = COLOR_GREEN if self._side is Side.BUY else COLOR_RED

        lbl_sym = QLabel(self._symbol)
        lbl_sym.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: {self._prefs.font_size + 4}px; font-weight: 800;")
        lbl_side = QLabel(side_txt)
        lbl_side.setStyleSheet(
            f"color: {side_col}; border: 1px solid {side_col}; border-radius: 6px; "
            "padding: 3px 9px; font-weight: 800;"
        )
        extra_live = (
            f"  ·  Actual: {format_price_label(self._current_price)}" if self._is_open else ""
        )
        lbl_entry = QLabel(f"Entrada: {format_price_label(self._entry)}{extra_live}")
        lbl_entry.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 700;")

        h_lay.addWidget(lbl_sym)
        h_lay.addWidget(lbl_side)
        h_lay.addStretch(1)
        h_lay.addWidget(lbl_entry)
        root.addWidget(hdr)

        # Tarjeta compacta de recomendación contextual (bajo demanda, 0 costo en hot path)
        self._rec_card = QFrame()
        self._rec_card.setObjectName("Card")
        self._rec_card.setStyleSheet(
            f"QFrame#Card {{ background-color: rgba(56, 189, 248, 0.08); "
            f"border: 1px solid {ACCENT_CYAN}; border-radius: 8px; }}"
        )
        rec_lay = QVBoxLayout(self._rec_card)
        rec_lay.setContentsMargins(12, 8, 12, 8)
        rec_lay.setSpacing(4)

        rec_top = QHBoxLayout()
        rec_top.setSpacing(8)
        self._lbl_rec_title = QLabel(self._recommendation.badge)
        self._lbl_rec_title.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-weight: 800; background: transparent;"
        )
        self._btn_apply_rec = QPushButton("Aplicar")
        self._btn_apply_rec.setToolTip(
            "Rellena SL, TP y R:R con la sugerencia actual (puedes seguir editándolos después)."
        )
        self._btn_apply_rec.setStyleSheet(
            f"background-color: rgba(56, 189, 248, 0.18); color: {ACCENT_CYAN}; "
            f"border: 1px solid {ACCENT_CYAN}; padding: 3px 12px; font-weight: 800;"
        )
        self._btn_apply_rec.clicked.connect(self._apply_recommendation)
        rec_top.addWidget(self._lbl_rec_title, 1)
        rec_top.addWidget(self._btn_apply_rec)

        self._lbl_rec_reason = QLabel(self._recommendation.reason)
        self._lbl_rec_reason.setWordWrap(True)
        self._lbl_rec_reason.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent;")
        rec_lay.addLayout(rec_top)
        rec_lay.addWidget(self._lbl_rec_reason)
        root.addWidget(self._rec_card)

        # Sección 1: Relación Riesgo : Beneficio (R:R)
        rr_card = QFrame()
        rr_card.setObjectName("Panel")
        rr_lay = QVBoxLayout(rr_card)
        rr_lay.setContentsMargins(12, 10, 12, 10)
        rr_lay.setSpacing(8)

        lbl_rr = QLabel("1 · Relación Riesgo : Beneficio (R:R)")
        lbl_rr.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 800;")
        rr_lay.addWidget(lbl_rr)

        presets_row = QHBoxLayout()
        presets_row.setSpacing(6)
        self._rr_preset_buttons: dict[str, QPushButton] = {}
        for label, r_in, r_out in _RR_PRESETS:
            btn = QPushButton(label)
            btn.setToolTip(f"Configura riesgo {r_in:g} para buscar beneficio {r_out:g} (TP = {r_out / r_in:g}× distancia SL).")
            btn.clicked.connect(lambda _c, a=r_in, b=r_out: self._apply_rr_preset(a, b))
            presets_row.addWidget(btn)
            self._rr_preset_buttons[label] = btn
        rr_lay.addLayout(presets_row)

        custom_rr = QHBoxLayout()
        custom_rr.setSpacing(8)
        custom_rr.addWidget(QLabel("Personalizado — Riesgo:"))
        self._spin_rr_risk = QDoubleSpinBox()
        self._spin_rr_risk.setRange(0.1, 10.0)
        self._spin_rr_risk.setDecimals(2)
        self._spin_rr_risk.setSingleStep(0.25)
        self._spin_rr_risk.setMinimumHeight(spin_min_h)
        self._spin_rr_risk.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._spin_rr_risk.setValue(self._prefs.default_rr_risk)
        self._spin_rr_risk.valueChanged.connect(self._on_rr_changed)
        custom_rr.addWidget(self._spin_rr_risk)

        custom_rr.addWidget(QLabel(":  Beneficio:"))
        self._spin_rr_reward = QDoubleSpinBox()
        self._spin_rr_reward.setRange(0.1, 20.0)
        self._spin_rr_reward.setDecimals(2)
        self._spin_rr_reward.setSingleStep(0.25)
        self._spin_rr_reward.setMinimumHeight(spin_min_h)
        self._spin_rr_reward.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._spin_rr_reward.setValue(self._prefs.default_rr_reward)
        self._spin_rr_reward.valueChanged.connect(self._on_rr_changed)
        custom_rr.addWidget(self._spin_rr_reward)
        custom_rr.addStretch(1)
        rr_lay.addLayout(custom_rr)
        root.addWidget(rr_card)

        # Sección 2: Stop Loss y Take Profit (editable por precio, % o ATR)
        levels_card = QFrame()
        levels_card.setObjectName("Panel")
        lv_lay = QVBoxLayout(levels_card)
        lv_lay.setContentsMargins(12, 10, 12, 10)
        lv_lay.setSpacing(8)

        lbl_lv = QLabel("2 · Niveles de Stop Loss (SL) y Take Profit (TP)")
        lbl_lv.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 800;")
        lv_lay.addWidget(lbl_lv)

        grid = QGridLayout()
        grid.setSpacing(8)

        # Stop Loss
        lbl_sl = QLabel("Stop Loss (SL)")
        lbl_sl.setStyleSheet(f"color: {COLOR_RED}; font-weight: 800;")
        self._spin_sl_price = QDoubleSpinBox()
        self._spin_sl_price.setRange(0.00001, 10_000_000.0)
        self._spin_sl_price.setDecimals(self._decimals)
        self._spin_sl_price.setSingleStep(self._price_step)
        self._spin_sl_price.setMinimumHeight(spin_min_h)
        self._spin_sl_price.setMinimumWidth(132)
        self._spin_sl_price.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._spin_sl_price.valueChanged.connect(self._on_sl_price_changed)

        self._spin_sl_pct = QDoubleSpinBox()
        self._spin_sl_pct.setRange(0.0, 50.0)
        self._spin_sl_pct.setDecimals(3)
        self._spin_sl_pct.setSingleStep(0.10)
        self._spin_sl_pct.setSuffix(" %")
        self._spin_sl_pct.setMinimumHeight(spin_min_h)
        self._spin_sl_pct.setMinimumWidth(108)
        self._spin_sl_pct.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._spin_sl_pct.valueChanged.connect(self._on_sl_pct_changed)

        grid.addWidget(lbl_sl, 0, 0)
        grid.addWidget(QLabel("Precio:"), 0, 1)
        grid.addWidget(self._spin_sl_price, 0, 2)
        grid.addWidget(QLabel("Distancia:"), 0, 3)
        grid.addWidget(self._spin_sl_pct, 0, 4)

        # Take Profit
        lbl_tp = QLabel("Take Profit (TP)")
        lbl_tp.setStyleSheet(f"color: {COLOR_GREEN}; font-weight: 800;")
        self._spin_tp_price = QDoubleSpinBox()
        self._spin_tp_price.setRange(0.00001, 10_000_000.0)
        self._spin_tp_price.setDecimals(self._decimals)
        self._spin_tp_price.setSingleStep(self._price_step)
        self._spin_tp_price.setMinimumHeight(spin_min_h)
        self._spin_tp_price.setMinimumWidth(132)
        self._spin_tp_price.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._spin_tp_price.valueChanged.connect(self._on_tp_price_changed)

        self._spin_tp_pct = QDoubleSpinBox()
        self._spin_tp_pct.setRange(0.0, 200.0)
        self._spin_tp_pct.setDecimals(3)
        self._spin_tp_pct.setSingleStep(0.10)
        self._spin_tp_pct.setSuffix(" %")
        self._spin_tp_pct.setMinimumHeight(spin_min_h)
        self._spin_tp_pct.setMinimumWidth(108)
        self._spin_tp_pct.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._spin_tp_pct.valueChanged.connect(self._on_tp_pct_changed)

        grid.addWidget(lbl_tp, 1, 0)
        grid.addWidget(QLabel("Precio:"), 1, 1)
        grid.addWidget(self._spin_tp_price, 1, 2)
        grid.addWidget(QLabel("Distancia:"), 1, 3)
        grid.addWidget(self._spin_tp_pct, 1, 4)
        lv_lay.addLayout(grid)

        # Atajos rápidos de SL por ATR + Breakeven
        atr_row = QHBoxLayout()
        atr_row.setSpacing(6)
        atr_txt = f"SL por ATR ({format_price_label(self._atr)}):" if self._atr > 0 else "SL rápido:"
        lbl_atr = QLabel(atr_txt)
        lbl_atr.setObjectName("Muted")
        atr_row.addWidget(lbl_atr)

        self._atr_buttons: dict[float, QPushButton] = {}
        for mult in _ATR_PRESETS:
            abtn = QPushButton(f"{mult:g}× ATR")
            abtn.clicked.connect(lambda _c, m=mult: self._apply_sl_atr(m))
            atr_row.addWidget(abtn)
            self._atr_buttons[mult] = abtn

        atr_row.addStretch(1)
        self._btn_breakeven = QPushButton("Mover SL a Breakeven")
        self._btn_breakeven.setIcon(app_icon("shield", COLOR_GREEN))
        self._btn_breakeven.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.16); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; font-weight: 800;"
        )
        self._btn_breakeven.clicked.connect(self._apply_breakeven)
        in_profit = (
            (self._current_price > self._entry)
            if self._side is Side.BUY
            else (self._current_price < self._entry)
        )
        if self._is_open:
            self._btn_breakeven.setEnabled(in_profit)
            self._btn_breakeven.setToolTip(
                "Coloca tu Stop Loss en el precio de entrada (riesgo 0)."
                if in_profit
                else "Disponible cuando la operación esté en ganancia por encima/debajo de la entrada."
            )
            atr_row.addWidget(self._btn_breakeven)
        else:
            self._btn_breakeven.hide()
        lv_lay.addLayout(atr_row)
        root.addWidget(levels_card)

        # Sección 3: Resumen visual en vivo + Validación + Disciplina
        summary_card = QFrame()
        summary_card.setObjectName("Card")
        s_lay = QVBoxLayout(summary_card)
        s_lay.setContentsMargins(12, 10, 12, 10)
        s_lay.setSpacing(6)

        self._lbl_summary = QLabel("")
        self._lbl_summary.setWordWrap(True)
        self._lbl_summary.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700; background: transparent;")
        s_lay.addWidget(self._lbl_summary)

        self._lbl_warnings = QLabel("")
        self._lbl_warnings.setWordWrap(True)
        self._lbl_warnings.hide()
        s_lay.addWidget(self._lbl_warnings)

        self._lbl_audit_hint = QLabel("")
        self._lbl_audit_hint.setWordWrap(True)
        self._lbl_audit_hint.hide()
        s_lay.addWidget(self._lbl_audit_hint)

        self._lbl_error = QLabel("")
        self._lbl_error.setWordWrap(True)
        self._lbl_error.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.18); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; border-radius: 6px; padding: 6px 8px; font-weight: 700;"
        )
        self._lbl_error.hide()
        s_lay.addWidget(self._lbl_error)
        root.addWidget(summary_card)

        # Opciones de cierre automático y candado disciplinario (sincronizadas con Configuración)
        self._chk_auto_close = QCheckBox("Auto-cerrar al tocar SL o TP en tiempo real (modo práctica en vivo)")
        self._chk_auto_close.setChecked(self._prefs.auto_close_manual_sl_tp)
        self._chk_auto_close.setToolTip(
            "Activado: cierra la operación automáticamente al precio exacto de SL o TP.\n"
            "Desactivado (modo broker real): emite una sola alerta visual y sonora para que confirmes el cierre."
        )
        root.addWidget(self._chk_auto_close)

        self._chk_lock_sl = QCheckBox("Bloquear ampliación de SL en operaciones abiertas (Candado disciplinario)")
        self._chk_lock_sl.setChecked(self._lock_sl_widening)
        self._chk_lock_sl.setToolTip(
            "Impide alejar tu Stop Loss en contra del plan; solo permite protegerlo o moverlo a Breakeven."
        )
        self._chk_lock_sl.toggled.connect(self._on_lock_sl_toggled)
        root.addWidget(self._chk_lock_sl)

        # Botonera inferior
        btns = QHBoxLayout()
        self._btn_reset = QPushButton(" Restablecer sugeridos (ATR)")
        self._btn_reset.setIcon(app_icon("reset", COLOR_AMBER))
        self._btn_reset.clicked.connect(self._reset_suggested)
        btns.addWidget(self._btn_reset)
        btns.addStretch(1)

        btn_cancel = QPushButton("Cancelar")
        btn_cancel.clicked.connect(self.reject)
        self._btn_save = QPushButton(" Guardar niveles")
        self._btn_save.setIcon(app_icon("save", COLOR_GREEN))
        self._btn_save.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.22); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; font-weight: 800;"
        )
        self._btn_save.clicked.connect(self.accept)
        btns.addWidget(btn_cancel)
        btns.addWidget(self._btn_save)
        root.addLayout(btns)

        # Inicializar con los niveles recibidos
        self._set_prices_and_sync(stop_loss, take_profit, sync_rr_from_prices=True)

    # --- Sincronización bidireccional ---

    def _set_prices_and_sync(
        self,
        sl: float,
        tp: float,
        *,
        sync_rr_from_prices: bool = False,
    ) -> None:
        self._syncing = True
        try:
            self._spin_sl_price.setValue(sl)
            self._spin_tp_price.setValue(tp)
            sl_pct = (abs(self._entry - sl) / self._entry) * 100.0
            tp_pct = (abs(tp - self._entry) / self._entry) * 100.0
            self._spin_sl_pct.setValue(sl_pct)
            self._spin_tp_pct.setValue(tp_pct)
            if sync_rr_from_prices and abs(self._entry - sl) > 1e-12:
                rr = abs(tp - self._entry) / abs(self._entry - sl)
                self._spin_rr_risk.setValue(1.0)
                self._spin_rr_reward.setValue(max(0.1, min(20.0, rr)))
        finally:
            self._syncing = False
        self._refresh_summary()

    def _apply_rr_preset(self, risk_r: float, reward_r: float) -> None:
        self._syncing = True
        try:
            self._spin_rr_risk.setValue(risk_r)
            self._spin_rr_reward.setValue(reward_r)
        finally:
            self._syncing = False
        self._on_rr_changed()

    def _on_rr_changed(self) -> None:
        if self._syncing:
            return
        sl = self._spin_sl_price.value()
        tp = compute_tp_from_rr(
            self._side,
            self._entry,
            sl,
            self._spin_rr_risk.value(),
            self._spin_rr_reward.value(),
        )
        self._set_prices_and_sync(sl, tp, sync_rr_from_prices=False)

    def _on_sl_price_changed(self) -> None:
        if self._syncing:
            return
        sl = self._spin_sl_price.value()
        if self._is_open:
            # En operación abierta mantener TP actual y recalcular R:R mostrado
            tp = self._spin_tp_price.value()
            self._set_prices_and_sync(sl, tp, sync_rr_from_prices=True)
        else:
            tp = compute_tp_from_rr(
                self._side,
                self._entry,
                sl,
                self._spin_rr_risk.value(),
                self._spin_rr_reward.value(),
            )
            self._set_prices_and_sync(sl, tp, sync_rr_from_prices=False)

    def _on_sl_pct_changed(self) -> None:
        if self._syncing:
            return
        sl = compute_sl_from_pct(self._side, self._entry, self._spin_sl_pct.value())
        tp = compute_tp_from_rr(
            self._side,
            self._entry,
            sl,
            self._spin_rr_risk.value(),
            self._spin_rr_reward.value(),
        )
        self._set_prices_and_sync(sl, tp, sync_rr_from_prices=False)

    def _on_tp_price_changed(self) -> None:
        if self._syncing:
            return
        sl = self._spin_sl_price.value()
        tp = self._spin_tp_price.value()
        self._set_prices_and_sync(sl, tp, sync_rr_from_prices=True)

    def _on_tp_pct_changed(self) -> None:
        if self._syncing:
            return
        sl = self._spin_sl_price.value()
        tp = compute_tp_from_pct(self._side, self._entry, self._spin_tp_pct.value())
        self._set_prices_and_sync(sl, tp, sync_rr_from_prices=True)

    def _apply_sl_atr(self, mult: float) -> None:
        self._sl_atr_mult = mult
        sl = compute_sl_from_atr(self._side, self._entry, self._atr, mult)
        tp = compute_tp_from_rr(
            self._side,
            self._entry,
            sl,
            self._spin_rr_risk.value(),
            self._spin_rr_reward.value(),
        )
        self._set_prices_and_sync(sl, tp, sync_rr_from_prices=False)

    def _on_lock_sl_toggled(self, checked: bool) -> None:
        self._lock_sl_widening = bool(checked)
        self._refresh_summary()

    def _apply_breakeven(self) -> None:
        tp = self._spin_tp_price.value()
        self._set_prices_and_sync(self._entry, tp, sync_rr_from_prices=False)

    def _apply_recommendation(self) -> None:
        rec = self._recommendation
        self._sl_atr_mult = rec.sl_atr_mult
        self._syncing = True
        try:
            self._spin_rr_risk.setValue(rec.rr_risk)
            self._spin_rr_reward.setValue(rec.rr_reward)
        finally:
            self._syncing = False
        self._set_prices_and_sync(rec.sl_price, rec.tp_price, sync_rr_from_prices=False)

    def _reset_suggested(self) -> None:
        self._sl_atr_mult = self._prefs.default_sl_atr_mult
        self._syncing = True
        try:
            self._spin_rr_risk.setValue(self._prefs.default_rr_risk)
            self._spin_rr_reward.setValue(self._prefs.default_rr_reward)
        finally:
            self._syncing = False
        self._set_prices_and_sync(self._suggested_sl, self._suggested_tp, sync_rr_from_prices=False)

    def _refresh_summary(self) -> None:
        sl = self._spin_sl_price.value()
        tp = self._spin_tp_price.value()
        summary = summarize_levels(
            self._side,
            self._entry,
            sl,
            tp,
            allow_breakeven_or_profit_sl=self._is_open,
        )
        rr_txt = f"1:{summary.rr_ratio:.2f}" if summary.rr_ratio > 0 else "Breakeven (riesgo 0)"
        atr_part = (
            f" · {summary.sl_distance / self._atr:.2f}× ATR"
            if self._atr > 0.0
            else ""
        )
        self._lbl_summary.setText(
            f"Riesgo SL: -{format_price_label(summary.sl_distance)} ({summary.sl_pct:.2f}%{atr_part})   ·   "
            f"Objetivo TP: +{format_price_label(summary.tp_distance)} ({summary.tp_pct:.2f}%)   ·   "
            f"Relación final: {rr_txt}"
        )

        # Avisos suaves de cautela (nunca bloquean Guardar; se ocultan cuando no hay avisos)
        if summary.valid:
            warnings = evaluate_trade_levels_warnings(
                side=self._side,
                entry_price=self._entry,
                stop_loss=sl,
                take_profit=tp,
                atr=self._atr,
                regime=self._risk_context.regime,
                mtf_trend=self._risk_context.mtf_trend,
                strategy_group_id=self._risk_context.strategy_group_id,
                timeframe=self._risk_context.timeframe,
                is_open_trade=self._is_open,
            )
            if warnings:
                has_caution = any(w.severity == "caution" for w in warnings)
                w_col = COLOR_AMBER if has_caution else ACCENT_CYAN
                w_bg = (
                    "rgba(245, 158, 11, 0.12)"
                    if has_caution
                    else "rgba(56, 189, 248, 0.10)"
                )
                lines = [
                    f"{'⚠' if w.severity == 'caution' else 'ℹ'} {w.message}"
                    for w in warnings
                ]
                self._lbl_warnings.setText("\n".join(lines))
                self._lbl_warnings.setStyleSheet(
                    f"color: {w_col}; background-color: {w_bg}; border: 1px solid {w_col}; "
                    "border-radius: 6px; padding: 6px 8px; font-weight: 600;"
                )
                self._lbl_warnings.show()
            else:
                self._lbl_warnings.hide()
        else:
            self._lbl_warnings.hide()

        lock_error = ""
        if self._is_open and summary.valid:
            lock_check = validate_sl_lock(
                self._side,
                self._entry,
                self._original_sl,
                sl,
                current_sl=self._current_sl,
                lock_sl_widening=self._lock_sl_widening,
            )
            if not lock_check.valid:
                lock_error = lock_check.reason
                self._lbl_audit_hint.hide()
            else:
                audit = audit_sl_adjustment(
                    self._side,
                    self._entry,
                    self._original_sl,
                    sl,
                    current_sl=self._current_sl,
                )
                if audit.kind is SlAdjustmentKind.WIDENED:
                    self._lbl_audit_hint.setText(
                        "⚠ Estás ampliando tu Stop Loss en contra del plan original. "
                        "Se añadirá automáticamente la etiqueta 'Moví el SL' en tu Diario."
                    )
                    self._lbl_audit_hint.setStyleSheet(
                        f"color: {COLOR_AMBER}; background: rgba(245, 158, 11, 0.14); "
                        f"border: 1px solid {COLOR_AMBER}; border-radius: 6px; padding: 6px 8px; font-weight: 700;"
                    )
                    self._lbl_audit_hint.show()
                elif audit.kind in (SlAdjustmentKind.BREAKEVEN, SlAdjustmentKind.PROTECTED):
                    self._lbl_audit_hint.setText(f"✓ {audit.note} (sin penalización de disciplina).")
                    self._lbl_audit_hint.setStyleSheet(
                        f"color: {COLOR_GREEN}; background: rgba(16, 185, 129, 0.14); "
                        f"border: 1px solid {COLOR_GREEN}; border-radius: 6px; padding: 6px 8px; font-weight: 700;"
                    )
                    self._lbl_audit_hint.show()
                else:
                    self._lbl_audit_hint.hide()
        else:
            self._lbl_audit_hint.hide()

        if not summary.valid:
            self._lbl_error.setText(f"✕ {summary.error}")
            self._lbl_error.show()
            self._btn_save.setEnabled(False)
        elif lock_error:
            self._lbl_error.setText(f"✕ {lock_error}")
            self._lbl_error.show()
            self._btn_save.setEnabled(False)
        else:
            self._lbl_error.hide()
            self._btn_save.setEnabled(True)

    def lock_sl_widening_checked(self) -> bool:
        return bool(self._chk_lock_sl.isChecked())

    def result_levels(self) -> tuple[float, float, float, float, float, bool]:
        """Devuelve (stop_loss, take_profit, rr_risk, rr_reward, sl_atr_mult, auto_close)."""
        return (
            float(self._spin_sl_price.value()),
            float(self._spin_tp_price.value()),
            float(self._spin_rr_risk.value()),
            float(self._spin_rr_reward.value()),
            float(self._sl_atr_mult),
            bool(self._chk_auto_close.isChecked()),
        )
