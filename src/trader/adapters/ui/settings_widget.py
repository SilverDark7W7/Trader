"""Apartado de Configuración: tamaño de fuentes, gráfico, overlay, sonido y diagnóstico."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.feeds.resampling import INTRADAY_TIMEFRAMES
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
from trader.config import Settings, UiPreferences, mask_secret


class SettingsWidget(QWidget):
    """Panel de configuración en vivo (persiste en ui_preferences.json sin tocar settings.yaml)."""

    preferences_changed = Signal(object)
    save_requested = Signal(object)
    test_sound_requested = Signal()
    reset_gym_requested = Signal()
    reset_learning_requested = Signal()
    apply_paper_balance_requested = Signal(float, float)
    export_brain_requested = Signal()
    import_brain_requested = Signal()
    refresh_asset_pools_requested = Signal()

    def __init__(
        self,
        initial_prefs: UiPreferences,
        *,
        settings: Settings | None = None,
        timeframes: Sequence[str] = INTRADAY_TIMEFRAMES,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._timeframes = list(timeframes) or list(INTRADAY_TIMEFRAMES)
        self._base_prefs = initial_prefs.normalized()
        self._building = True

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background-color: {BG_DARK}; border: none; }}")

        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(6, 4, 6, 16)
        lay.setSpacing(12)

        # Cabecera principal
        hdr_card = QFrame()
        hdr_card.setObjectName("Panel")
        hdr_lay = QHBoxLayout(hdr_card)
        hdr_lay.setContentsMargins(16, 12, 16, 12)
        hdr_lay.setSpacing(10)

        ico = QLabel()
        ico.setPixmap(app_pixmap("settings", ACCENT_CYAN, 22))
        hdr_text_col = QVBoxLayout()
        lbl_title = QLabel("Configuración de Interfaz y Estudio")
        lbl_title.setObjectName("Title")
        lbl_sub = QLabel(
            "Los cambios de fuente, gráfico y overlay se ven al instante. "
            "Tus preferencias se guardan en data/ui_preferences.json sin alterar config/settings.yaml."
        )
        lbl_sub.setObjectName("Muted")
        lbl_sub.setWordWrap(True)
        hdr_text_col.addWidget(lbl_title)
        hdr_text_col.addWidget(lbl_sub)

        hdr_lay.addWidget(ico)
        hdr_lay.addLayout(hdr_text_col, 1)

        self._btn_reset = QPushButton(" Restablecer")
        self._btn_reset.setIcon(app_icon("reset", COLOR_AMBER))
        self._btn_reset.clicked.connect(self._on_reset)
        self._btn_save = QPushButton(" Guardar")
        self._btn_save.setIcon(app_icon("save", COLOR_GREEN))
        self._btn_save.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.20); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; font-weight: 800;"
        )
        self._btn_save.clicked.connect(self._on_save_clicked)
        hdr_lay.addWidget(self._btn_reset)
        hdr_lay.addWidget(self._btn_save)
        lay.addWidget(hdr_card)

        # Banner visible arriba para confirmar al instante cada acción de Guardar/Restablecer
        self._lbl_feedback = QLabel("")
        self._lbl_feedback.setWordWrap(True)
        self._lbl_feedback.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.16); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; border-radius: 8px; padding: 8px 12px; font-weight: 700;"
        )
        self._lbl_feedback.hide()
        lay.addWidget(self._lbl_feedback)

        # Sección 1: Apariencia y Legibilidad
        sec_ui, sec_ui_lay = self._make_section("Apariencia y Tamaño de Fuente", "font", ACCENT_CYAN)

        font_row = QHBoxLayout()
        font_row.setSpacing(10)
        font_row.addWidget(QLabel("Tamaño de fuente global:"))
        self._slider_font = QSlider(Qt.Orientation.Horizontal)
        self._slider_font.setRange(11, 22)
        self._spin_font = QSpinBox()
        self._spin_font.setRange(11, 22)
        self._spin_font.setSuffix(" px")
        self._slider_font.valueChanged.connect(self._spin_font.setValue)
        self._spin_font.valueChanged.connect(self._slider_font.setValue)
        self._spin_font.valueChanged.connect(self._emit_live)
        font_row.addWidget(self._slider_font, 1)
        font_row.addWidget(self._spin_font)
        sec_ui_lay.addLayout(font_row)

        presets_row = QHBoxLayout()
        presets_row.setSpacing(8)
        presets_row.addWidget(QLabel("Presets rápidos:"))
        self._font_preset_buttons: dict[int, QPushButton] = {}
        for label, px in (("Pequeño (12px)", 12), ("Normal (14px)", 14), ("Grande (16px)", 16), ("Extra (18px)", 18)):
            pbtn = QPushButton(label)
            pbtn.setCheckable(True)
            pbtn.clicked.connect(lambda _c, v=px: self._spin_font.setValue(v))
            presets_row.addWidget(pbtn)
            self._font_preset_buttons[px] = pbtn
        presets_row.addStretch(1)
        sec_ui_lay.addLayout(presets_row)

        self._lbl_font_preview = QLabel(
            "Vista previa: BTCUSDT 95,120.50 · COMPRAR AHORA · Tendencia, Fuerza, Precio, Volumen"
        )
        self._lbl_font_preview.setWordWrap(True)
        self._lbl_font_preview.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #263244; border-radius: 6px; padding: 8px 10px;"
        )
        sec_ui_lay.addWidget(self._lbl_font_preview)

        icon_row = QHBoxLayout()
        icon_row.setSpacing(10)
        icon_row.addWidget(QLabel("Tamaño de iconos:"))
        self._cmb_icon_size = QComboBox()
        self._cmb_icon_size.addItem("Normal (16 px)", 16)
        self._cmb_icon_size.addItem("Cómodo (18 px)", 18)
        self._cmb_icon_size.addItem("Grande (22 px)", 22)
        self._cmb_icon_size.currentIndexChanged.connect(self._emit_live)
        icon_row.addWidget(self._cmb_icon_size)
        icon_row.addStretch(1)
        self._chk_sidebar = QCheckBox("Mostrar menú lateral al iniciar")
        self._chk_sidebar.toggled.connect(self._emit_live)
        icon_row.addWidget(self._chk_sidebar)
        sec_ui_lay.addLayout(icon_row)
        lay.addWidget(sec_ui)

        # Sección 2: Gestión de Riesgo, SL/TP y Disciplina (prominente y siempre visible arriba)
        sec_risk, sec_risk_lay = self._make_section(
            "Gestión de Riesgo, SL/TP y Disciplina", "shield", COLOR_GREEN
        )
        self._chk_auto_close = QCheckBox(
            "Auto-cerrar operaciones manuales al tocar SL o TP en tiempo real"
        )
        self._chk_auto_close.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_auto_close.toggled.connect(self._emit_live)
        lbl_auto_help = QLabel(
            "Activado (práctica en vivo): cierra la operación automáticamente al precio exacto de SL o TP. "
            "Desactivado (broker real): no cierra, solo emite una alerta visual y sonora para que confirmes."
        )
        lbl_auto_help.setObjectName("Muted")
        lbl_auto_help.setWordWrap(True)

        self._chk_lock_sl_widening = QCheckBox(
            "Bloquear ampliación de SL en operaciones abiertas (Candado disciplinario)"
        )
        self._chk_lock_sl_widening.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_lock_sl_widening.toggled.connect(self._emit_live)
        lbl_lock_help = QLabel(
            "Activado: impide alejar tu Stop Loss en contra del plan; solo te permite protegerlo o moverlo a Breakeven. "
            "Desactivado: permite ampliar el SL pero etiqueta automáticamente 'Moví el SL' en el Diario."
        )
        lbl_lock_help.setObjectName("Muted")
        lbl_lock_help.setWordWrap(True)

        sec_risk_lay.addWidget(self._chk_auto_close)
        sec_risk_lay.addWidget(lbl_auto_help)
        sec_risk_lay.addSpacing(4)
        sec_risk_lay.addWidget(self._chk_lock_sl_widening)
        sec_risk_lay.addWidget(lbl_lock_help)

        gym_reset_row = QHBoxLayout()
        gym_reset_row.setSpacing(10)
        self._btn_reset_gym = QPushButton(" Resetear Modo Gimnasio (borrar prácticas)")
        self._btn_reset_gym.setIcon(app_icon("gym", COLOR_RED))
        self._btn_reset_gym.setStyleSheet(
            f"background-color: rgba(239, 68, 68, 0.16); color: {COLOR_RED}; "
            f"border: 1px solid {COLOR_RED}; font-weight: 800; padding: 6px 12px;"
        )
        self._btn_reset_gym.setToolTip(
            "Reinicia la sesión actual del Gimnasio y borra únicamente los trades practicados (origin='gym'). "
            "Tu Diario Manual y Paper Trading quedan intactos."
        )
        self._btn_reset_gym.clicked.connect(self._on_reset_gym_clicked)
        lbl_gym_reset_hint = QLabel(
            "Solo borra prácticas del Gimnasio (origin='gym'). Nunca toca tu Diario Manual ni Paper Trading."
        )
        lbl_gym_reset_hint.setObjectName("Muted")
        lbl_gym_reset_hint.setWordWrap(True)
        gym_reset_row.addWidget(self._btn_reset_gym)
        gym_reset_row.addWidget(lbl_gym_reset_hint, 1)
        sec_risk_lay.addSpacing(6)
        sec_risk_lay.addLayout(gym_reset_row)
        lay.addWidget(sec_risk)

        # Sección 2b: Membrana Adaptativa y Auto (Solo Paper) — Fase 4
        sec_auto, sec_auto_lay = self._make_section(
            "Paper Trading, Membrana Adaptativa y Auto (Solo Paper)", "strategy", ACCENT_CYAN
        )
        paper_row = QHBoxLayout()
        paper_row.setSpacing(10)
        paper_row.addWidget(QLabel("Capital virtual Paper:"))
        self._spin_paper_balance = QDoubleSpinBox()
        self._spin_paper_balance.setRange(10.0, 10_000_000.0)
        self._spin_paper_balance.setDecimals(2)
        self._spin_paper_balance.setSingleStep(100.0)
        self._spin_paper_balance.setPrefix("$")
        self._spin_paper_balance.setMinimumWidth(140)
        self._spin_paper_balance.setToolTip(
            "Elige el capital virtual con el que quieres practicar en Paper Trading (ej. $100, $500, $1,000)."
        )
        self._spin_paper_balance.valueChanged.connect(self._emit_live)
        paper_row.addWidget(self._spin_paper_balance)

        paper_row.addSpacing(8)
        paper_row.addWidget(QLabel("Riesgo/operación:"))
        self._spin_paper_risk = QDoubleSpinBox()
        self._spin_paper_risk.setRange(0.1, 25.0)
        self._spin_paper_risk.setDecimals(1)
        self._spin_paper_risk.setSingleStep(0.5)
        self._spin_paper_risk.setSuffix(" %")
        self._spin_paper_risk.setToolTip("Porcentaje del balance Paper arriesgado en cada operación.")
        self._spin_paper_risk.valueChanged.connect(self._emit_live)
        paper_row.addWidget(self._spin_paper_risk)

        self._btn_apply_paper = QPushButton(" Aplicar / Reiniciar balance")
        self._btn_apply_paper.setIcon(app_icon("paper", COLOR_GREEN))
        self._btn_apply_paper.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.18); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; font-weight: 800; padding: 5px 10px;"
        )
        self._btn_apply_paper.setToolTip(
            "Fija/reinicia el balance actual de Paper Trading a esta cantidad. "
            "Cerrar la app o cambiar otros ajustes ya conserva automáticamente tu balance acumulado."
        )
        self._btn_apply_paper.clicked.connect(self._on_apply_paper_balance)
        paper_row.addWidget(self._btn_apply_paper)
        paper_row.addStretch(1)
        sec_auto_lay.addLayout(paper_row)
        auto_row1 = QHBoxLayout()
        auto_row1.setSpacing(12)
        auto_row1.addWidget(QLabel("Umbral mínimo de probabilidad Auto:"))
        self._spin_auto_prob = QSpinBox()
        self._spin_auto_prob.setRange(35, 85)
        self._spin_auto_prob.setSingleStep(1)
        self._spin_auto_prob.setSuffix(" %")
        self._spin_auto_prob.setToolTip(
            "Probabilidad mínima P(TP) que exige el modo Auto (Solo Paper) para abrir en simulado."
        )
        self._spin_auto_prob.valueChanged.connect(self._emit_live)
        auto_row1.addWidget(self._spin_auto_prob)

        auto_row1.addSpacing(12)
        auto_row1.addWidget(QLabel("Freno tras pérdidas seguidas en Auto:"))
        self._spin_auto_losses = QSpinBox()
        self._spin_auto_losses.setRange(1, 10)
        self._spin_auto_losses.setSuffix(" pérdidas")
        self._spin_auto_losses.setToolTip(
            "Desactiva automáticamente Auto (Solo Paper) si encadena este número de pérdidas seguidas."
        )
        self._spin_auto_losses.valueChanged.connect(self._emit_live)
        auto_row1.addWidget(self._spin_auto_losses)

        auto_row1.addSpacing(12)
        auto_row1.addWidget(QLabel("Máx. abiertas en Auto:"))
        self._spin_auto_max_open = QSpinBox()
        self._spin_auto_max_open.setRange(1, 10)
        self._spin_auto_max_open.setSuffix(" pos.")
        self._spin_auto_max_open.setToolTip(
            "Tope global de operaciones Paper abiertas al mismo tiempo entre todos los pares (además de máx. 1 por par)."
        )
        self._spin_auto_max_open.valueChanged.connect(self._emit_live)
        auto_row1.addWidget(self._spin_auto_max_open)
        auto_row1.addStretch(1)
        sec_auto_lay.addLayout(auto_row1)

        auto_row2 = QHBoxLayout()
        auto_row2.setSpacing(12)
        self._chk_auto_playbook_switch = QCheckBox(
            "Permitir cambio automático de Playbook por régimen en Auto (temporalidad fija)"
        )
        self._chk_auto_playbook_switch.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_auto_playbook_switch.toggled.connect(self._emit_live)
        auto_row2.addWidget(self._chk_auto_playbook_switch)

        auto_row2.addSpacing(8)
        auto_row2.addWidget(QLabel("Confirmar cambio tras:"))
        self._spin_auto_confirm_candles = QSpinBox()
        self._spin_auto_confirm_candles.setRange(1, 5)
        self._spin_auto_confirm_candles.setSuffix(" velas")
        self._spin_auto_confirm_candles.setToolTip(
            "Velas cerradas seguidas en un nuevo régimen antes de que Auto rote de Playbook. "
            "Usar 2–3 velas evita cambios por ruido (ping-pong)."
        )
        self._spin_auto_confirm_candles.valueChanged.connect(self._emit_live)
        auto_row2.addWidget(self._spin_auto_confirm_candles)
        auto_row2.addStretch(1)
        sec_auto_lay.addLayout(auto_row2)

        auto_row3 = QHBoxLayout()
        auto_row3.setSpacing(12)
        self._chk_auto_asset_rotation = QCheckBox(
            "Rotar automáticamente a otro par libre si el actual no es operable o ya tiene trade en espera"
        )
        self._chk_auto_asset_rotation.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_auto_asset_rotation.setToolTip(
            "Si el par actual está indeciso/volátil/sin volumen, o si ya abrió una operación (que queda "
            "vigilada en 2º plano hasta SL/TP) y aún queda cupo global libre, Auto busca otro par más operable."
        )
        self._chk_auto_asset_rotation.toggled.connect(self._emit_live)
        auto_row3.addWidget(self._chk_auto_asset_rotation)

        auto_row3.addSpacing(8)
        auto_row3.addWidget(QLabel("Buscar tras:"))
        self._spin_auto_idle_candles = QSpinBox()
        self._spin_auto_idle_candles.setRange(2, 20)
        self._spin_auto_idle_candles.setSuffix(" velas")
        self._spin_auto_idle_candles.setToolTip(
            "Velas cerradas sin señal 4/4 antes de escanear otros pares del mismo mercado (temporalidad fija)."
        )
        self._spin_auto_idle_candles.valueChanged.connect(self._emit_live)
        auto_row3.addWidget(self._spin_auto_idle_candles)
        auto_row3.addStretch(1)
        sec_auto_lay.addLayout(auto_row3)

        # Fila 3a: Selector de grupo de criptos para AUTO PAR con colores en vivo (Verde/Amarillo/Rojo)
        pool_row = QHBoxLayout()
        pool_row.setSpacing(10)
        pool_row.addWidget(QLabel("Grupo criptos AUTO PAR:"))
        self._cmb_auto_asset_pool = QComboBox()
        self._cmb_auto_asset_pool.addItem("Todas las criptos (8 pares)", "all")
        self._cmb_auto_asset_pool.addItem("Grupo A · Líderes (BTC, ETH, SOL, BNB)", "group_a")
        self._cmb_auto_asset_pool.addItem("Grupo B · Altcoins (AVAX, ADA, DOGE, XRP)", "group_b")
        self._cmb_auto_asset_pool.setToolTip(
            "Limita qué bloque de monedas vigila AUTO PAR en esta PC (ideal para dividir 2 PCs en 15m sin repetirse). "
            "Los colores verde/amarillo/rojo muestran qué conjunto tiene mejor actividad ahora."
        )
        self._cmb_auto_asset_pool.currentIndexChanged.connect(self._emit_live)
        pool_row.addWidget(self._cmb_auto_asset_pool)

        self._btn_eval_pools = QPushButton(" Evaluar grupos")
        self._btn_eval_pools.setIcon(app_icon("search", ACCENT_CYAN))
        self._btn_eval_pools.setToolTip(
            "Consulta la actividad 24h de Binance y colorea los grupos (verde/amarillo/rojo) según el mercado actual."
        )
        self._btn_eval_pools.clicked.connect(self.refresh_asset_pools_requested.emit)
        pool_row.addWidget(self._btn_eval_pools)
        pool_row.addStretch(1)
        sec_auto_lay.addLayout(pool_row)

        self._lbl_pool_rec = QLabel(
            "Pulsa 'Evaluar grupos' para recomendar en vivo qué grupo de criptos está más limpio ahora."
        )
        self._lbl_pool_rec.setObjectName("Muted")
        self._lbl_pool_rec.setWordWrap(True)
        sec_auto_lay.addWidget(self._lbl_pool_rec)

        # Fila 3b: Reglas reales de broker en Paper (perfil, apalancamiento, cortos, mínimo orden, SL mínimo)
        broker_row1 = QHBoxLayout()
        broker_row1.setSpacing(10)
        broker_row1.addWidget(QLabel("Perfil broker Paper:"))
        self._cmb_broker_profile = QComboBox()
        self._cmb_broker_profile.addItem("Crypto Futuros 1× (sin préstamo · BUY/SELL · 5+2 bps)", "crypto_futures_1x")
        self._cmb_broker_profile.addItem("Crypto Futuros (5× · BUY/SELL · 5+2 bps)", "crypto_futures")
        self._cmb_broker_profile.addItem("Crypto Spot (1× · solo BUY · 10+2 bps)", "crypto_spot")
        self._cmb_broker_profile.addItem("Forex CFD (30× · BUY/SELL · 0+1.5 bps)", "forex_cfd")
        self._cmb_broker_profile.addItem("Personalizado", "custom")
        self._cmb_broker_profile.setToolTip(
            "Aplica límites reales de broker en Paper Trading (apalancamiento, cortos permitidos, comisiones y mínimos)."
        )
        self._cmb_broker_profile.currentIndexChanged.connect(self._on_broker_profile_changed)
        broker_row1.addWidget(self._cmb_broker_profile)

        self._chk_paper_allow_short = QCheckBox("Permitir cortos (SELL)")
        self._chk_paper_allow_short.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_paper_allow_short.setToolTip(
            "Desactivado en Spot (solo compras). Activado en Futuros y Forex CFD."
        )
        self._chk_paper_allow_short.toggled.connect(self._on_broker_values_edited)
        broker_row1.addWidget(self._chk_paper_allow_short)
        broker_row1.addStretch(1)
        sec_auto_lay.addLayout(broker_row1)

        broker_row2 = QHBoxLayout()
        broker_row2.setSpacing(10)
        broker_row2.addWidget(QLabel("Apalanc. máx.:"))
        self._spin_paper_leverage = QDoubleSpinBox()
        self._spin_paper_leverage.setRange(1.0, 100.0)
        self._spin_paper_leverage.setDecimals(1)
        self._spin_paper_leverage.setSingleStep(1.0)
        self._spin_paper_leverage.setSuffix("×")
        self._spin_paper_leverage.setToolTip(
            "Apalancamiento máximo para calcular el poder de compra y el margen reservado (1× Spot, 5× Futuros, 30× Forex)."
        )
        self._spin_paper_leverage.valueChanged.connect(self._on_broker_values_edited)
        broker_row2.addWidget(self._spin_paper_leverage)

        broker_row2.addWidget(QLabel("Mín. orden:"))
        self._spin_paper_min_notional = QDoubleSpinBox()
        self._spin_paper_min_notional.setRange(1.0, 1_000.0)
        self._spin_paper_min_notional.setDecimals(2)
        self._spin_paper_min_notional.setSingleStep(1.0)
        self._spin_paper_min_notional.setPrefix("$")
        self._spin_paper_min_notional.setToolTip(
            "Tamaño nocional mínimo exigido por el broker (ej. $5 Binance Futuros, $10 Spot)."
        )
        self._spin_paper_min_notional.valueChanged.connect(self._on_broker_values_edited)
        broker_row2.addWidget(self._spin_paper_min_notional)

        broker_row2.addWidget(QLabel("SL mín.:"))
        self._spin_paper_min_sl_pct = QDoubleSpinBox()
        self._spin_paper_min_sl_pct.setRange(0.02, 5.0)
        self._spin_paper_min_sl_pct.setDecimals(2)
        self._spin_paper_min_sl_pct.setSingleStep(0.05)
        self._spin_paper_min_sl_pct.setSuffix(" %")
        self._spin_paper_min_sl_pct.setToolTip(
            "Distancia mínima realista de Stop Loss respecto al precio de entrada (evita stops imposibles)."
        )
        self._spin_paper_min_sl_pct.valueChanged.connect(self._on_broker_values_edited)
        broker_row2.addWidget(self._spin_paper_min_sl_pct)
        broker_row2.addStretch(1)
        sec_auto_lay.addLayout(broker_row2)

        # Fila 4: Comisiones/Spread reales en Paper + Filtro Anti-Fricción en Auto
        friction_row = QHBoxLayout()
        friction_row.setSpacing(10)
        friction_row.addWidget(QLabel("Perfil comisiones:"))
        self._cmb_fee_profile = QComboBox()
        self._cmb_fee_profile.addItem("Spot (10+2 bps)", "spot")
        self._cmb_fee_profile.addItem("Futuros (4+2 bps)", "futures")
        self._cmb_fee_profile.addItem("Personalizado", "custom")
        self._cmb_fee_profile.currentIndexChanged.connect(self._on_fee_profile_changed)
        friction_row.addWidget(self._cmb_fee_profile)

        friction_row.addWidget(QLabel("Fee/lado:"))
        self._spin_paper_fee_bps = QDoubleSpinBox()
        self._spin_paper_fee_bps.setRange(0.0, 50.0)
        self._spin_paper_fee_bps.setDecimals(1)
        self._spin_paper_fee_bps.setSingleStep(1.0)
        self._spin_paper_fee_bps.setSuffix(" bps")
        self._spin_paper_fee_bps.setToolTip("Comisión por lado en Paper Trading (10 bps = 0.10% Binance Spot; 4 bps = Futuros).")
        self._spin_paper_fee_bps.valueChanged.connect(self._on_fee_values_edited)
        friction_row.addWidget(self._spin_paper_fee_bps)

        friction_row.addWidget(QLabel("Spread:"))
        self._spin_paper_spread_bps = QDoubleSpinBox()
        self._spin_paper_spread_bps.setRange(0.0, 30.0)
        self._spin_paper_spread_bps.setDecimals(1)
        self._spin_paper_spread_bps.setSingleStep(0.5)
        self._spin_paper_spread_bps.setSuffix(" bps")
        self._spin_paper_spread_bps.setToolTip("Spread estimado descontado en Paper y Modo Sombra.")
        self._spin_paper_spread_bps.valueChanged.connect(self._on_fee_values_edited)
        friction_row.addWidget(self._spin_paper_spread_bps)

        friction_row.addWidget(QLabel("Máx. fricción Auto:"))
        self._spin_auto_max_friction = QDoubleSpinBox()
        self._spin_auto_max_friction.setRange(0.05, 1.0)
        self._spin_auto_max_friction.setDecimals(2)
        self._spin_auto_max_friction.setSingleStep(0.05)
        self._spin_auto_max_friction.setSuffix(" R")
        self._spin_auto_max_friction.setToolTip(
            "Si comisiones + spread consumen más de este límite en R respecto al SL, Auto omite la entrada y la manda a Sombra."
        )
        self._spin_auto_max_friction.valueChanged.connect(self._emit_live)
        friction_row.addWidget(self._spin_auto_max_friction)
        friction_row.addStretch(1)
        sec_auto_lay.addLayout(friction_row)

        # Fila 5: Correlación por dirección + Cooldown tras SL
        corr_row = QHBoxLayout()
        corr_row.setSpacing(10)
        corr_row.addWidget(QLabel("Máx. mismo lado (correlación):"))
        self._spin_auto_max_same_side = QSpinBox()
        self._spin_auto_max_same_side.setRange(1, 10)
        self._spin_auto_max_same_side.setSuffix(" pos.")
        self._spin_auto_max_same_side.setToolTip(
            "Máximo de operaciones simultáneas en la misma dirección (BUY o SELL) dentro del mismo mercado."
        )
        self._spin_auto_max_same_side.valueChanged.connect(self._emit_live)
        corr_row.addWidget(self._spin_auto_max_same_side)

        corr_row.addSpacing(10)
        corr_row.addWidget(QLabel("Cooldown tras SL:"))
        self._spin_auto_sl_cooldown = QSpinBox()
        self._spin_auto_sl_cooldown.setRange(0, 20)
        self._spin_auto_sl_cooldown.setSuffix(" velas")
        self._spin_auto_sl_cooldown.setToolTip(
            "Velas cerradas de espera antes de volver a entrar en una moneda que acaba de tocar SL."
        )
        self._spin_auto_sl_cooldown.valueChanged.connect(self._emit_live)
        corr_row.addWidget(self._spin_auto_sl_cooldown)
        corr_row.addSpacing(10)
        self._chk_auto_block_counter_mtf = QCheckBox("Bloquear CONTRA MTF en tendencia")
        self._chk_auto_block_counter_mtf.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_auto_block_counter_mtf.setToolTip(
            "Activado por defecto. En régimen TRENDING, envía a Modo Sombra cualquier señal que vaya en contra "
            "de la tendencia superior (MTF 1h) para evitar la causa principal de pérdidas."
        )
        self._chk_auto_block_counter_mtf.toggled.connect(self._emit_live)
        corr_row.addWidget(self._chk_auto_block_counter_mtf)
        corr_row.addStretch(1)
        sec_auto_lay.addLayout(corr_row)

        # Fila 5b: Percepción Avanzada — Contexto de Futuros de Cripto (Funding / OI / Taker)
        fut_row = QHBoxLayout()
        fut_row.setSpacing(10)
        self._chk_auto_futures_ctx = QCheckBox("Contexto Futuros Cripto (Funding · OI · Taker)")
        self._chk_auto_futures_ctx.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_auto_futures_ctx.setToolTip(
            "Lee en segundo plano (sin API key ni latencia) Funding Rate, Open Interest y flujo Taker de Binance Futures."
        )
        self._chk_auto_futures_ctx.toggled.connect(self._emit_live)
        fut_row.addWidget(self._chk_auto_futures_ctx)

        self._chk_auto_block_funding = QCheckBox("Bloquear Funding extremo en contra (≥ 8 bps)")
        self._chk_auto_block_funding.setToolTip(
            "Solo bloquea extremos severos de sobre-apalancamiento en el mismo sentido (ej. ≥ +8 bps en BUY), enviando a Sombra."
        )
        self._chk_auto_block_funding.toggled.connect(self._emit_live)
        fut_row.addWidget(self._chk_auto_block_funding)
        fut_row.addStretch(1)
        sec_auto_lay.addLayout(fut_row)

        # Fila 5c: Mejora 3 — Riesgo Dinámico por Convicción + Techo duro de riesgo vivo
        dyn_row = QHBoxLayout()
        dyn_row.setSpacing(8)
        self._chk_auto_dyn_risk = QCheckBox("Riesgo dinámico:")
        self._chk_auto_dyn_risk.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_auto_dyn_risk.setToolTip(
            "Reduce riesgo en Warmup/racha negativa (0.50×–0.75×) y sube a 1.25× solo en alta convicción."
        )
        self._chk_auto_dyn_risk.toggled.connect(self._emit_live)
        dyn_row.addWidget(self._chk_auto_dyn_risk)

        dyn_row.addWidget(QLabel("Mín:"))
        self._spin_dyn_min = QDoubleSpinBox()
        self._spin_dyn_min.setRange(0.25, 2.0)
        self._spin_dyn_min.setDecimals(2)
        self._spin_dyn_min.setSingleStep(0.25)
        self._spin_dyn_min.setSuffix("%")
        self._spin_dyn_min.valueChanged.connect(self._emit_live)
        dyn_row.addWidget(self._spin_dyn_min)

        dyn_row.addWidget(QLabel("Máx:"))
        self._spin_dyn_max = QDoubleSpinBox()
        self._spin_dyn_max.setRange(1.0, 3.5)
        self._spin_dyn_max.setDecimals(2)
        self._spin_dyn_max.setSingleStep(0.25)
        self._spin_dyn_max.setSuffix("%")
        self._spin_dyn_max.valueChanged.connect(self._emit_live)
        dyn_row.addWidget(self._spin_dyn_max)

        dyn_row.addWidget(QLabel("Techo vivo:"))
        self._spin_dyn_cap = QDoubleSpinBox()
        self._spin_dyn_cap.setRange(1.0, 6.0)
        self._spin_dyn_cap.setDecimals(1)
        self._spin_dyn_cap.setSingleStep(0.5)
        self._spin_dyn_cap.setSuffix("%")
        self._spin_dyn_cap.setToolTip(
            "Riesgo vivo máximo simultáneo en toda la cuenta (posiciones en Auto-BE neto cuentan 0%)."
        )
        self._spin_dyn_cap.valueChanged.connect(self._emit_live)
        dyn_row.addWidget(self._spin_dyn_cap)
        dyn_row.addStretch(1)
        sec_auto_lay.addLayout(dyn_row)

        # Fila 5d: Mejora 5 — Time-Decay + GBDT Campeón vs. Retador
        td_row = QHBoxLayout()
        td_row.setSpacing(8)
        self._chk_time_decay = QCheckBox("Time-Decay (vida media):")
        self._chk_time_decay.setToolTip(
            "Da más peso al mercado reciente en Bayesiano y Walk-Forward sin borrar memoria estructural."
        )
        self._chk_time_decay.toggled.connect(self._emit_live)
        td_row.addWidget(self._chk_time_decay)

        self._spin_half_life = QDoubleSpinBox()
        self._spin_half_life.setRange(7.0, 180.0)
        self._spin_half_life.setDecimals(0)
        self._spin_half_life.setSingleStep(5.0)
        self._spin_half_life.setSuffix(" d")
        self._spin_half_life.valueChanged.connect(self._emit_live)
        td_row.addWidget(self._spin_half_life)

        td_row.addWidget(QLabel("Mín. GBDT:"))
        self._spin_gbdt_min = QSpinBox()
        self._spin_gbdt_min.setRange(100, 500)
        self._spin_gbdt_min.setSingleStep(25)
        self._spin_gbdt_min.setSuffix(" ops")
        self._spin_gbdt_min.setToolTip(
            "Muestra limpia mínima para habilitar al retador GBDT (profundidad 2) frente a Logística L2."
        )
        self._spin_gbdt_min.valueChanged.connect(self._emit_live)
        td_row.addWidget(self._spin_gbdt_min)
        td_row.addStretch(1)
        sec_auto_lay.addLayout(td_row)

        # Fila 6: Gestión autónoma en Paper (Auto-Breakeven neto + Auto-Trailing opcional)
        mgmt_row = QHBoxLayout()
        mgmt_row.setSpacing(10)
        self._chk_paper_auto_be = QCheckBox("Auto-Breakeven neto en:")
        self._chk_paper_auto_be.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_paper_auto_be.setToolTip(
            "Mueve automáticamente el SL de Paper a Breakeven neto (cubriendo comisión + spread) al alcanzar este múltiplo R."
        )
        self._chk_paper_auto_be.toggled.connect(self._emit_live)
        mgmt_row.addWidget(self._chk_paper_auto_be)

        self._spin_paper_be_trigger = QDoubleSpinBox()
        self._spin_paper_be_trigger.setRange(0.75, 2.0)
        self._spin_paper_be_trigger.setDecimals(2)
        self._spin_paper_be_trigger.setSingleStep(0.1)
        self._spin_paper_be_trigger.setSuffix(" R")
        self._spin_paper_be_trigger.valueChanged.connect(self._emit_live)
        mgmt_row.addWidget(self._spin_paper_be_trigger)

        mgmt_row.addSpacing(8)
        self._chk_paper_auto_trailing = QCheckBox("Auto-Trailing desde:")
        self._chk_paper_auto_trailing.setToolTip(
            "Opcional (apagado por defecto): en trades con TP ≥ 2R arrastra el SL a favor por múltiplos de ATR."
        )
        self._chk_paper_auto_trailing.toggled.connect(self._emit_live)
        mgmt_row.addWidget(self._chk_paper_auto_trailing)

        self._spin_paper_trail_trigger = QDoubleSpinBox()
        self._spin_paper_trail_trigger.setRange(1.0, 3.0)
        self._spin_paper_trail_trigger.setDecimals(2)
        self._spin_paper_trail_trigger.setSingleStep(0.1)
        self._spin_paper_trail_trigger.setSuffix(" R")
        self._spin_paper_trail_trigger.valueChanged.connect(self._emit_live)
        mgmt_row.addWidget(self._spin_paper_trail_trigger)

        self._spin_paper_trail_atr = QDoubleSpinBox()
        self._spin_paper_trail_atr.setRange(0.5, 2.5)
        self._spin_paper_trail_atr.setDecimals(2)
        self._spin_paper_trail_atr.setSingleStep(0.1)
        self._spin_paper_trail_atr.setSuffix("× ATR")
        self._spin_paper_trail_atr.valueChanged.connect(self._emit_live)
        mgmt_row.addWidget(self._spin_paper_trail_atr)
        mgmt_row.addStretch(1)
        sec_auto_lay.addLayout(mgmt_row)

        # Fila 7: Auxiliar Chartista (Cuarentena Sombra + permiso de ejecución para patrones VALIDADO)
        chartist_row = QHBoxLayout()
        chartist_row.setSpacing(12)
        self._chk_chartist_enabled = QCheckBox("Activar Auxiliar Chartista (aprende en Sombra al cierre de vela)")
        self._chk_chartist_enabled.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._chk_chartist_enabled.setToolTip(
            "Detecta 10 patrones de velas y figuras chartistas al cierre de vela en cuarentena (Modo Sombra) "
            "sin interferir con los Playbooks 4/4."
        )
        self._chk_chartist_enabled.toggled.connect(self._emit_live)
        chartist_row.addWidget(self._chk_chartist_enabled)

        self._chk_chartist_allow_exec = QCheckBox("Permitir ejecución Paper (solo patrones VALIDADO)")
        self._chk_chartist_allow_exec.setToolTip(
            "Apagado por defecto. Si se activa, solo los patrones que superen cuarentena con E[R] neto > +0.05R "
            "podrán proponer órdenes al ejecutor central bajo las mismas reglas de broker."
        )
        self._chk_chartist_allow_exec.toggled.connect(self._emit_live)
        chartist_row.addWidget(self._chk_chartist_allow_exec)
        chartist_row.addStretch(1)
        sec_auto_lay.addLayout(chartist_row)

        learn_reset_row = QHBoxLayout()
        learn_reset_row.setSpacing(10)
        self._btn_reset_learning = QPushButton(" Reiniciar pesos de aprendizaje del par actual")
        self._btn_reset_learning.setIcon(app_icon("reset", COLOR_AMBER))
        self._btn_reset_learning.setStyleSheet(
            f"background-color: rgba(245, 158, 11, 0.16); color: {COLOR_AMBER}; "
            f"border: 1px solid {COLOR_AMBER}; font-weight: 800; padding: 6px 12px;"
        )
        self._btn_reset_learning.setToolTip(
            "Reinicia pesos calibrados, stats Bayesianos y propuestas pendientes del par/temporalidad actual sin borrar tu Diario."
        )
        self._btn_reset_learning.clicked.connect(self._on_reset_learning_clicked)
        lbl_lr_hint = QLabel(
            "Limpia únicamente pesos y estadísticas adaptativas del par/temporalidad activo (tu Diario queda intacto)."
        )
        lbl_lr_hint.setObjectName("Muted")
        lbl_lr_hint.setWordWrap(True)
        learn_reset_row.addWidget(self._btn_reset_learning)
        learn_reset_row.addWidget(lbl_lr_hint, 1)
        sec_auto_lay.addLayout(learn_reset_row)

        # Fila 8: Cerebro portátil (.json) para entrenar en 2 PCs (Exportar / Importar idempotente)
        brain_row = QHBoxLayout()
        brain_row.setSpacing(10)
        self._btn_export_brain = QPushButton(" Exportar cerebro (.json)")
        self._btn_export_brain.setIcon(app_icon("save", ACCENT_CYAN))
        self._btn_export_brain.setStyleSheet(
            f"background-color: rgba(56, 189, 248, 0.14); color: {ACCENT_CYAN}; "
            f"border: 1px solid {ACCENT_CYAN}; font-weight: 800; padding: 6px 12px;"
        )
        self._btn_export_brain.setToolTip(
            "Exporta operaciones cerradas, Modo Sombra, Auxiliar Chartista, autopsias y fichas de Auto-Estudio "
            "a un archivo .json portátil para pasarlo a otra PC."
        )
        self._btn_export_brain.clicked.connect(self.export_brain_requested.emit)

        self._btn_import_brain = QPushButton(" Importar cerebro (.json)")
        self._btn_import_brain.setIcon(app_icon("strategy", COLOR_GREEN))
        self._btn_import_brain.setStyleSheet(
            f"background-color: rgba(16, 185, 129, 0.16); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; font-weight: 800; padding: 6px 12px;"
        )
        self._btn_import_brain.setToolTip(
            "Fusiona un archivo .json de otra PC con deduplicación automática y recalcula la Membrana Bayesiana "
            "sin inflar estadísticas ni tocar tu balance Paper actual."
        )
        self._btn_import_brain.clicked.connect(self.import_brain_requested.emit)

        lbl_brain_hint = QLabel(
            "Une el aprendizaje de 2 PCs (deduplicado y recalibrado) sin tocar tu balance Paper ni tus notas manuales."
        )
        lbl_brain_hint.setObjectName("Muted")
        lbl_brain_hint.setWordWrap(True)
        brain_row.addWidget(self._btn_export_brain)
        brain_row.addWidget(self._btn_import_brain)
        brain_row.addWidget(lbl_brain_hint, 1)
        sec_auto_lay.addLayout(brain_row)
        lay.addWidget(sec_auto)

        # Sección 3: Gráfico y Velas
        sec_chart, sec_chart_lay = self._make_section("Gráfico y Velas", "live", COLOR_GREEN)

        ch_row1 = QHBoxLayout()
        ch_row1.setSpacing(12)
        ch_row1.addWidget(QLabel("Velas visibles al centrar:"))
        self._spin_bars = QSpinBox()
        self._spin_bars.setRange(30, 200)
        self._spin_bars.setSingleStep(10)
        self._spin_bars.setSuffix(" velas")
        self._spin_bars.valueChanged.connect(self._emit_live)
        ch_row1.addWidget(self._spin_bars)

        ch_row1.addSpacing(12)
        ch_row1.addWidget(QLabel("Temporalidad al iniciar:"))
        self._cmb_default_tf = QComboBox()
        self._cmb_default_tf.addItems(self._timeframes)
        self._cmb_default_tf.currentTextChanged.connect(self._emit_live)
        ch_row1.addWidget(self._cmb_default_tf)
        ch_row1.addStretch(1)
        sec_chart_lay.addLayout(ch_row1)

        ch_row2 = QHBoxLayout()
        ch_row2.setSpacing(18)
        self._chk_grid = QCheckBox("Mostrar cuadrícula de fondo")
        self._chk_grid.toggled.connect(self._emit_live)
        self._chk_levels = QCheckBox("Mostrar líneas automáticas de Entrada / SL / TP")
        self._chk_levels.toggled.connect(self._emit_live)
        ch_row2.addWidget(self._chk_grid)
        ch_row2.addWidget(self._chk_levels)
        ch_row2.addStretch(1)
        sec_chart_lay.addLayout(ch_row2)
        lay.addWidget(sec_chart)

        # Sección 3: Segundo Plano, Overlay Flotante y Alertas Sonoras
        sec_ov, sec_ov_lay = self._make_section("Segundo Plano, Overlay y Alertas", "overlay", COLOR_AMBER)

        ov_row1 = QHBoxLayout()
        ov_row1.setSpacing(10)
        ov_row1.addWidget(QLabel("Opacidad Overlay normal:"))
        self._slider_ov_opacity = QSlider(Qt.Orientation.Horizontal)
        self._slider_ov_opacity.setRange(70, 100)
        self._lbl_ov_pct = QLabel("96%")
        self._slider_ov_opacity.valueChanged.connect(self._on_opacity_changed)
        ov_row1.addWidget(self._slider_ov_opacity, 1)
        ov_row1.addWidget(self._lbl_ov_pct)
        sec_ov_lay.addLayout(ov_row1)

        ov_row2 = QHBoxLayout()
        ov_row2.setSpacing(10)
        ov_row2.addWidget(QLabel("Opacidad Modo Fantasma:"))
        self._slider_ghost_opacity = QSlider(Qt.Orientation.Horizontal)
        self._slider_ghost_opacity.setRange(35, 85)
        self._lbl_ghost_pct = QLabel("68%")
        self._slider_ghost_opacity.valueChanged.connect(self._on_opacity_changed)
        ov_row2.addWidget(self._slider_ghost_opacity, 1)
        ov_row2.addWidget(self._lbl_ghost_pct)
        sec_ov_lay.addLayout(ov_row2)

        ov_row3 = QHBoxLayout()
        ov_row3.setSpacing(16)
        self._chk_show_overlay = QCheckBox("Mostrar Overlay al iniciar")
        self._chk_show_overlay.toggled.connect(self._emit_live)
        self._chk_sound = QCheckBox("Alertas sonoras activadas")
        self._chk_sound.toggled.connect(self._emit_live)
        self._btn_test_sound = QPushButton(" Probar sonido")
        self._btn_test_sound.setIcon(app_icon("test_sound", ACCENT_CYAN))
        self._btn_test_sound.clicked.connect(self.test_sound_requested.emit)
        ov_row3.addWidget(self._chk_show_overlay)
        ov_row3.addWidget(self._chk_sound)
        ov_row3.addStretch(1)
        ov_row3.addWidget(self._btn_test_sound)
        sec_ov_lay.addLayout(ov_row3)

        self._chk_run_in_background = QCheckBox(
            "Al cerrar la ventana (X), mantener Trader en segundo plano (bandeja / minimizado)"
        )
        self._chk_run_in_background.setToolTip(
            "Cuando está activo, cerrar la ventana pausa el repintado del gráfico para ahorrar CPU/GPU "
            "mientras Auto, Paper, el Auxiliar Chartista y las alertas siguen operando en vivo. "
            "Usa 'Herramientas → Salir completamente' (Ctrl+Q) para cerrar del todo."
        )
        self._chk_run_in_background.toggled.connect(self._emit_live)
        sec_ov_lay.addWidget(self._chk_run_in_background)
        lay.addWidget(sec_ov)

        # Sección 4: Estado de Conexión y Rutas (solo lectura)
        sec_diag, sec_diag_lay = self._make_section("Conexión y Rutas Locales (Solo Lectura)", "shield", TEXT_MUTED)
        self._lbl_diag = QLabel(self._build_diag_text())
        self._lbl_diag.setWordWrap(True)
        self._lbl_diag.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._lbl_diag.setStyleSheet(
            f"color: {TEXT_MUTED}; background-color: #0f172a; border-radius: 6px; padding: 10px;"
        )
        sec_diag_lay.addWidget(self._lbl_diag)
        lay.addWidget(sec_diag)
        lay.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

        self.load_preferences(initial_prefs)
        self._building = False

    def _make_section(self, title: str, icon_name: str, accent: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("Panel")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        ico = QLabel()
        ico.setStyleSheet("background: transparent;")
        ico.setPixmap(app_pixmap(icon_name, accent, 18))
        lbl = QLabel(title)
        lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 800; background: transparent;")
        hdr.addWidget(ico)
        hdr.addWidget(lbl, 1)
        lay.addLayout(hdr)
        return card, lay

    def _build_diag_text(self) -> str:
        if self._settings is None:
            return "Diagnóstico disponible al ejecutar la aplicación completa."
        fcfg = self._settings.feeds.forex
        st = self._settings.storage
        return (
            f"Proveedor Forex: {fcfg.provider.upper()}  ·  API Key Twelve Data: {mask_secret(fcfg.api_key)}\n"
            f"Base de datos SQLite: {st.db_path}\n"
            f"Carpeta de capturas: {st.screenshots_dir}\n"
            f"Preferencias UI: {st.ui_preferences_path}"
        )

    def load_preferences(self, prefs: UiPreferences) -> None:
        clean = prefs.normalized()
        self._base_prefs = clean
        prev_building = self._building
        self._building = True
        try:
            self._spin_font.setValue(clean.font_size)
            self._slider_font.setValue(clean.font_size)
            idx_icon = self._cmb_icon_size.findData(clean.icon_size)
            self._cmb_icon_size.setCurrentIndex(idx_icon if idx_icon >= 0 else 1)
            self._chk_sidebar.setChecked(clean.sidebar_visible)

            self._spin_bars.setValue(clean.visible_bars)
            idx_tf = self._cmb_default_tf.findText(clean.default_timeframe)
            if idx_tf >= 0:
                self._cmb_default_tf.setCurrentIndex(idx_tf)
            self._chk_grid.setChecked(clean.show_grid)
            self._chk_levels.setChecked(clean.show_levels)

            self._slider_ov_opacity.setValue(int(round(clean.overlay_opacity * 100)))
            self._slider_ghost_opacity.setValue(int(round(clean.ghost_opacity * 100)))
            self._lbl_ov_pct.setText(f"{self._slider_ov_opacity.value()}%")
            self._lbl_ghost_pct.setText(f"{self._slider_ghost_opacity.value()}%")
            self._chk_show_overlay.setChecked(clean.show_overlay_on_start)
            self._chk_sound.setChecked(clean.sound_enabled)
            self._chk_run_in_background.setChecked(clean.run_in_background_on_close)
            self._chk_auto_close.setChecked(clean.auto_close_manual_sl_tp)
            self._chk_lock_sl_widening.setChecked(clean.lock_sl_widening)
            self._spin_auto_prob.setValue(int(round(clean.auto_min_probability * 100)))
            self._spin_auto_losses.setValue(clean.auto_max_consecutive_losses)
            self._spin_auto_max_open.setValue(clean.max_auto_open_positions)
            self._chk_auto_playbook_switch.setChecked(clean.auto_allow_playbook_switch)
            self._spin_auto_confirm_candles.setValue(clean.auto_playbook_confirm_candles)
            self._chk_auto_asset_rotation.setChecked(clean.auto_allow_asset_rotation)
            self._spin_auto_idle_candles.setValue(clean.auto_asset_idle_candles)
            idx_ap = self._cmb_auto_asset_pool.findData(clean.auto_asset_pool)
            self._cmb_auto_asset_pool.setCurrentIndex(idx_ap if idx_ap >= 0 else 0)
            self._spin_paper_fee_bps.setValue(clean.paper_fee_bps_per_side)
            self._spin_paper_spread_bps.setValue(clean.paper_spread_bps)
            self._sync_fee_profile_combo(clean.paper_fee_bps_per_side, clean.paper_spread_bps)
            self._spin_auto_max_friction.setValue(clean.auto_max_friction_r)
            self._spin_auto_max_same_side.setValue(clean.auto_max_same_side_positions)
            self._spin_auto_sl_cooldown.setValue(clean.auto_sl_cooldown_candles)
            self._chk_auto_block_counter_mtf.setChecked(clean.auto_block_counter_mtf_trending)
            self._chk_auto_futures_ctx.setChecked(clean.auto_futures_context_enabled)
            self._chk_auto_block_funding.setChecked(clean.auto_block_extreme_funding_crowding)
            self._chk_auto_dyn_risk.setChecked(clean.auto_dynamic_risk_enabled)
            self._spin_dyn_min.setValue(clean.auto_min_dynamic_risk_pct)
            self._spin_dyn_max.setValue(clean.auto_max_dynamic_risk_pct)
            self._spin_dyn_cap.setValue(clean.auto_max_total_open_risk_pct)
            self._chk_time_decay.setChecked(clean.learning_time_decay_enabled)
            self._spin_half_life.setValue(clean.learning_half_life_days)
            self._spin_gbdt_min.setValue(clean.learning_gbdt_min_samples)
            self._chk_paper_auto_be.setChecked(clean.paper_auto_breakeven_enabled)
            self._spin_paper_be_trigger.setValue(clean.paper_auto_breakeven_trigger_r)
            self._chk_paper_auto_trailing.setChecked(clean.paper_auto_trailing_enabled)
            self._spin_paper_trail_trigger.setValue(clean.paper_auto_trailing_trigger_r)
            self._spin_paper_trail_atr.setValue(clean.paper_auto_trailing_atr_mult)
            self._chk_chartist_enabled.setChecked(clean.chartist_assistant_enabled)
            self._chk_chartist_allow_exec.setChecked(clean.chartist_assistant_allow_execution)
            self._spin_paper_balance.setValue(clean.paper_initial_balance)
            self._spin_paper_risk.setValue(clean.paper_risk_per_trade_pct)
            self._spin_paper_leverage.setValue(clean.paper_max_leverage)
            self._chk_paper_allow_short.setChecked(clean.paper_allow_short)
            self._spin_paper_min_notional.setValue(clean.paper_min_notional_usd)
            self._spin_paper_min_sl_pct.setValue(clean.paper_min_sl_pct)
            idx_bp = self._cmb_broker_profile.findData(clean.paper_broker_profile)
            self._cmb_broker_profile.setCurrentIndex(idx_bp if idx_bp >= 0 else 3)
            self._update_preset_checks(clean.font_size)
        finally:
            self._building = prev_building

    def current_preferences(self) -> UiPreferences:
        icon_sz = self._cmb_icon_size.currentData()
        return replace(
            self._base_prefs,
            font_size=self._spin_font.value(),
            icon_size=int(icon_sz) if icon_sz is not None else 18,
            sidebar_visible=self._chk_sidebar.isChecked(),
            visible_bars=self._spin_bars.value(),
            show_grid=self._chk_grid.isChecked(),
            show_levels=self._chk_levels.isChecked(),
            default_timeframe=self._cmb_default_tf.currentText() or "5m",
            show_overlay_on_start=self._chk_show_overlay.isChecked(),
            overlay_opacity=self._slider_ov_opacity.value() / 100.0,
            ghost_opacity=self._slider_ghost_opacity.value() / 100.0,
            sound_enabled=self._chk_sound.isChecked(),
            run_in_background_on_close=self._chk_run_in_background.isChecked(),
            auto_close_manual_sl_tp=self._chk_auto_close.isChecked(),
            lock_sl_widening=self._chk_lock_sl_widening.isChecked(),
            auto_min_probability=self._spin_auto_prob.value() / 100.0,
            auto_max_consecutive_losses=self._spin_auto_losses.value(),
            max_auto_open_positions=self._spin_auto_max_open.value(),
            auto_allow_playbook_switch=self._chk_auto_playbook_switch.isChecked(),
            auto_playbook_confirm_candles=self._spin_auto_confirm_candles.value(),
            auto_allow_asset_rotation=self._chk_auto_asset_rotation.isChecked(),
            auto_asset_idle_candles=self._spin_auto_idle_candles.value(),
            auto_asset_pool=str(self._cmb_auto_asset_pool.currentData() or "all"),
            auto_max_same_side_positions=self._spin_auto_max_same_side.value(),
            auto_sl_cooldown_candles=self._spin_auto_sl_cooldown.value(),
            auto_block_counter_mtf_trending=self._chk_auto_block_counter_mtf.isChecked(),
            auto_futures_context_enabled=self._chk_auto_futures_ctx.isChecked(),
            auto_block_extreme_funding_crowding=self._chk_auto_block_funding.isChecked(),
            auto_dynamic_risk_enabled=self._chk_auto_dyn_risk.isChecked(),
            auto_min_dynamic_risk_pct=self._spin_dyn_min.value(),
            auto_max_dynamic_risk_pct=self._spin_dyn_max.value(),
            auto_max_total_open_risk_pct=self._spin_dyn_cap.value(),
            learning_time_decay_enabled=self._chk_time_decay.isChecked(),
            learning_half_life_days=self._spin_half_life.value(),
            learning_gbdt_min_samples=self._spin_gbdt_min.value(),
            auto_max_friction_r=self._spin_auto_max_friction.value(),
            paper_fee_bps_per_side=self._spin_paper_fee_bps.value(),
            paper_spread_bps=self._spin_paper_spread_bps.value(),
            paper_auto_breakeven_enabled=self._chk_paper_auto_be.isChecked(),
            paper_auto_breakeven_trigger_r=self._spin_paper_be_trigger.value(),
            paper_auto_trailing_enabled=self._chk_paper_auto_trailing.isChecked(),
            paper_auto_trailing_trigger_r=self._spin_paper_trail_trigger.value(),
            paper_auto_trailing_atr_mult=self._spin_paper_trail_atr.value(),
            chartist_assistant_enabled=self._chk_chartist_enabled.isChecked(),
            chartist_assistant_allow_execution=self._chk_chartist_allow_exec.isChecked(),
            paper_initial_balance=self._spin_paper_balance.value(),
            paper_current_balance=self._base_prefs.paper_current_balance,
            paper_risk_per_trade_pct=self._spin_paper_risk.value(),
            paper_broker_profile=str(self._cmb_broker_profile.currentData() or "custom"),
            paper_max_leverage=self._spin_paper_leverage.value(),
            paper_allow_short=self._chk_paper_allow_short.isChecked(),
            paper_min_notional_usd=self._spin_paper_min_notional.value(),
            paper_min_sl_pct=self._spin_paper_min_sl_pct.value(),
        ).normalized()

    def _update_preset_checks(self, px: int) -> None:
        for val, btn in self._font_preset_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(val == px)
            btn.blockSignals(False)

    def _sync_fee_profile_combo(self, fee_bps: float, spread_bps: float) -> None:
        self._cmb_fee_profile.blockSignals(True)
        try:
            if abs(fee_bps - 10.0) < 1e-6 and abs(spread_bps - 2.0) < 1e-6:
                target = "spot"
            elif abs(fee_bps - 4.0) < 1e-6 and abs(spread_bps - 2.0) < 1e-6:
                target = "futures"
            else:
                target = "custom"
            idx = self._cmb_fee_profile.findData(target)
            if idx >= 0:
                self._cmb_fee_profile.setCurrentIndex(idx)
        finally:
            self._cmb_fee_profile.blockSignals(False)

    def _on_fee_profile_changed(self) -> None:
        if self._building:
            return
        prof = self._cmb_fee_profile.currentData()
        if prof == "spot":
            self._building = True
            self._spin_paper_fee_bps.setValue(10.0)
            self._spin_paper_spread_bps.setValue(2.0)
            self._building = False
            self._emit_live()
        elif prof == "futures":
            self._building = True
            self._spin_paper_fee_bps.setValue(4.0)
            self._spin_paper_spread_bps.setValue(2.0)
            self._building = False
            self._emit_live()

    def _on_broker_profile_changed(self) -> None:
        if self._building:
            return
        from trader.domain.trading.broker_rules import profile_spec_for

        pid = str(self._cmb_broker_profile.currentData() or "custom")
        spec = profile_spec_for(pid)
        if spec is None:
            self._emit_live()
            return
        self._building = True
        try:
            self._spin_paper_fee_bps.setValue(spec.fee_bps_per_side)
            self._spin_paper_spread_bps.setValue(spec.spread_bps)
            self._spin_paper_leverage.setValue(spec.max_leverage)
            self._chk_paper_allow_short.setChecked(spec.allow_short)
            self._spin_paper_min_notional.setValue(spec.min_notional_usd)
            self._spin_paper_min_sl_pct.setValue(spec.min_sl_pct)
            self._sync_fee_profile_combo(spec.fee_bps_per_side, spec.spread_bps)
        finally:
            self._building = False
        self._emit_live()

    def _on_broker_values_edited(self) -> None:
        if self._building:
            return
        from trader.domain.trading.broker_rules import BROKER_PROFILES

        matched = "custom"
        for pid, spec in BROKER_PROFILES.items():
            if (
                abs(self._spin_paper_fee_bps.value() - spec.fee_bps_per_side) < 1e-6
                and abs(self._spin_paper_spread_bps.value() - spec.spread_bps) < 1e-6
                and abs(self._spin_paper_leverage.value() - spec.max_leverage) < 1e-6
                and self._chk_paper_allow_short.isChecked() == spec.allow_short
                and abs(self._spin_paper_min_notional.value() - spec.min_notional_usd) < 1e-6
                and abs(self._spin_paper_min_sl_pct.value() - spec.min_sl_pct) < 1e-6
            ):
                matched = pid
                break
        self._cmb_broker_profile.blockSignals(True)
        idx = self._cmb_broker_profile.findData(matched)
        if idx >= 0:
            self._cmb_broker_profile.setCurrentIndex(idx)
        self._cmb_broker_profile.blockSignals(False)
        self._emit_live()

    def _on_fee_values_edited(self) -> None:
        if self._building:
            return
        self._sync_fee_profile_combo(
            self._spin_paper_fee_bps.value(),
            self._spin_paper_spread_bps.value(),
        )
        self._on_broker_values_edited()

    def _on_opacity_changed(self) -> None:
        self._lbl_ov_pct.setText(f"{self._slider_ov_opacity.value()}%")
        self._lbl_ghost_pct.setText(f"{self._slider_ghost_opacity.value()}%")
        self._emit_live()

    def _show_feedback(self, message: str, *, color: str = COLOR_GREEN) -> None:
        self._lbl_feedback.setText(message)
        self._lbl_feedback.setStyleSheet(
            f"background-color: rgba(15, 23, 42, 230); color: {color}; "
            f"border: 1px solid {color}; border-radius: 8px; padding: 8px 12px; font-weight: 700;"
        )
        self._lbl_feedback.show()

    def _flash_button(self, button: QPushButton, temp_text: str, normal_text: str) -> None:
        button.setText(temp_text)
        QTimer.singleShot(1800, lambda: button.setText(normal_text))

    def _emit_live(self, *_args: object) -> None:
        if self._building:
            return
        prefs = self.current_preferences()
        self._update_preset_checks(prefs.font_size)
        self._btn_save.setText(" Guardar *")
        self._show_feedback(
            "Cambios aplicados en vista previa — pulsa 'Guardar' arriba para conservarlos al reiniciar.",
            color=COLOR_AMBER,
        )
        self.preferences_changed.emit(prefs)

    def _on_save_clicked(self) -> None:
        prefs = self.current_preferences()
        self.save_requested.emit(prefs)
        self._flash_button(self._btn_save, " ✓ ¡Guardado!", " Guardar")
        self._show_feedback(
            "✓ Preferencias guardadas correctamente en data/ui_preferences.json.",
            color=COLOR_GREEN,
        )

    def _on_reset(self) -> None:
        defaults = UiPreferences()
        self.load_preferences(defaults)
        self.preferences_changed.emit(defaults)
        self.save_requested.emit(defaults)
        self._flash_button(self._btn_reset, " ✓ Restablecido", " Restablecer")
        self._btn_save.setText(" Guardar")
        self._show_feedback(
            "✓ Valores por defecto restablecidos y guardados.",
            color=COLOR_AMBER,
        )

    def _on_reset_gym_clicked(self) -> None:
        msg = QMessageBox(self)
        msg.setWindowTitle("Resetear Modo Gimnasio")
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setText("¿Deseas resetear por completo el Modo Gimnasio?")
        msg.setInformativeText(
            "• Se reiniciará la sesión activa del Gimnasio.\n"
            "• Se eliminarán únicamente las operaciones practicadas en el Gimnasio (origin='gym').\n"
            "• Tus operaciones del Diario Manual, Paper Trading y Auto-Estudio NO serán modificadas."
        )
        btn_yes = msg.addButton("Sí, resetear Gimnasio", QMessageBox.ButtonRole.AcceptRole)
        msg.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() is btn_yes:
            self.reset_gym_requested.emit()

    def notify_gym_reset(self, deleted_count: int) -> None:
        self._flash_button(
            self._btn_reset_gym,
            " ✓ ¡Gimnasio reseteado!",
            " Resetear Modo Gimnasio (borrar prácticas)",
        )
        self._show_feedback(
            f"✓ Modo Gimnasio reiniciado ({deleted_count} práctica(s) borradas). "
            "Tu Diario Manual y Paper Trading quedaron intactos.",
            color=COLOR_GREEN,
        )

    def _on_reset_learning_clicked(self) -> None:
        msg = QMessageBox(self)
        msg.setWindowTitle("Reiniciar aprendizaje del par actual")
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setText("¿Reiniciar los pesos de aprendizaje del par y temporalidad actuales?")
        msg.setInformativeText(
            "• Se eliminarán los pesos calibrados, contadores Bayesianos y propuestas pendientes de este par.\n"
            "• La membrana volverá a estado Warmup para este par.\n"
            "• Tus operaciones del Diario Manual, Paper y Gimnasio NO se borran."
        )
        btn_yes = msg.addButton("Sí, reiniciar pesos", QMessageBox.ButtonRole.AcceptRole)
        msg.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() is btn_yes:
            self.reset_learning_requested.emit()

    def notify_learning_reset(self, symbol: str, timeframe: str, deleted_rows: int) -> None:
        self._flash_button(
            self._btn_reset_learning,
            " ✓ ¡Pesos reiniciados!",
            " Reiniciar pesos de aprendizaje del par actual",
        )
        self._show_feedback(
            f"✓ Pesos de aprendizaje reiniciados para {symbol} {timeframe} "
            f"({deleted_rows} registros limpiados; Diario intacto).",
            color=COLOR_GREEN,
        )

    def _on_apply_paper_balance(self) -> None:
        bal = self._spin_paper_balance.value()
        risk = self._spin_paper_risk.value()
        self._base_prefs = replace(
            self._base_prefs,
            paper_initial_balance=bal,
            paper_current_balance=bal,
            paper_risk_per_trade_pct=risk,
        ).normalized()
        self.apply_paper_balance_requested.emit(bal, risk)
        self._flash_button(
            self._btn_apply_paper,
            " ✓ ¡Balance aplicado!",
            " Aplicar / Reiniciar balance",
        )
        self._show_feedback(
            f"✓ Balance Paper fijado/reiniciado en ${bal:,.2f} (riesgo {risk:.1f}% por operación).",
            color=COLOR_GREEN,
        )

    @staticmethod
    def _status_dot_icon(color_hex: str) -> QIcon:
        pm = QPixmap(10, 10)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color_hex))
        p.drawEllipse(1, 1, 8, 8)
        p.end()
        return QIcon(pm)

    def apply_asset_pool_assessments(self, assessments: Sequence[object]) -> None:
        """Colorea el selector de grupos AUTO PAR (verde/amarillo/rojo) con recomendación en vivo."""
        if not assessments:
            return
        color_map = {
            "recomendado": COLOR_GREEN,
            "cautela": COLOR_AMBER,
            "no_recomendado": COLOR_RED,
        }
        badge_map = {
            "recomendado": "Recomendado",
            "cautela": "Moderado",
            "no_recomendado": "Poco favorable",
        }
        by_id = {str(getattr(a, "pool_id", "")): a for a in assessments}
        self._cmb_auto_asset_pool.blockSignals(True)
        try:
            for idx in range(self._cmb_auto_asset_pool.count()):
                pid = str(self._cmb_auto_asset_pool.itemData(idx) or "")
                ass = by_id.get(pid)
                if ass is None:
                    continue
                st = str(getattr(ass, "status", "cautela"))
                col = color_map.get(st, COLOR_AMBER)
                lbl = str(getattr(ass, "label", pid))
                sc = float(getattr(ass, "score", 50.0))
                b_txt = badge_map.get(st, "Moderado")
                self._cmb_auto_asset_pool.setItemText(idx, f"{lbl} · {b_txt} ({sc:.0f}/100)")
                self._cmb_auto_asset_pool.setItemIcon(idx, self._status_dot_icon(col))
                self._cmb_auto_asset_pool.setItemData(idx, QBrush(QColor(col)), Qt.ItemDataRole.ForegroundRole)
                self._cmb_auto_asset_pool.setItemData(
                    idx,
                    str(getattr(ass, "reason", "")),
                    Qt.ItemDataRole.ToolTipRole,
                )
        finally:
            self._cmb_auto_asset_pool.blockSignals(False)

        best = max(assessments, key=lambda a: float(getattr(a, "score", 0.0)))
        best_col = color_map.get(str(getattr(best, "status", "cautela")), ACCENT_CYAN)
        self._lbl_pool_rec.setText(
            f"Sugerencia actual: {getattr(best, 'label', '')} — {getattr(best, 'reason', '')}"
        )
        self._lbl_pool_rec.setStyleSheet(f"color: {best_col}; font-weight: 700;")

    def notify_brain_exported(self, summary_text: str) -> None:
        self._flash_button(self._btn_export_brain, " ✓ ¡Exportado!", " Exportar cerebro (.json)")
        self._show_feedback(f"✓ {summary_text}", color=COLOR_GREEN)

    def notify_brain_imported(self, summary_text: str, *, ok: bool = True) -> None:
        if ok:
            self._flash_button(self._btn_import_brain, " ✓ ¡Importado!", " Importar cerebro (.json)")
        self._show_feedback(
            f"{'✓' if ok else '⚠'} {summary_text}",
            color=COLOR_GREEN if ok else COLOR_RED,
        )
