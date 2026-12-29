"""Vista clara de la estrategia activa, indicadores en uso y lecturas en vivo."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.ui.chart_widget import format_price_label
from trader.adapters.ui.icons import app_pixmap
from trader.adapters.ui.theme import (
    ACCENT_CYAN,
    BG_DARK,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from trader.adapters.ui.view_model import MarketViewModel
from trader.domain.engine.rules import EngineParams
from trader.domain.models import Side, SignalStage


class StrategyOverviewWidget(QWidget):
    """Muestra con total transparencia qué estrategia e indicadores usa el motor."""

    def __init__(
        self,
        engine_params: EngineParams,
        vm: MarketViewModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._params = engine_params
        self._vm = vm

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background-color: {BG_DARK}; border: none; }}")

        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(6, 4, 6, 12)
        lay.setSpacing(12)

        # 1. Tarjeta principal: Identidad de la estrategia
        hero = QFrame()
        hero.setObjectName("Panel")
        h_lay = QVBoxLayout(hero)
        h_lay.setContentsMargins(16, 14, 16, 14)
        h_lay.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        hero_ico = QLabel()
        hero_ico.setPixmap(app_pixmap("strategy", ACCENT_CYAN, 22))
        lbl_name = QLabel("Seguimiento de Tendencia con Confluencias (4/4)")
        lbl_name.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 18px; font-weight: 800;")
        badge = QLabel("TENDENCIAL · 2 ETAPAS · SIN REPAINT")
        badge.setStyleSheet(
            f"background-color: rgba(56, 189, 248, 0.16); color: {ACCENT_CYAN}; "
            f"border: 1px solid {ACCENT_CYAN}; border-radius: 6px; padding: 3px 9px; "
            "font-size: 11px; font-weight: 800;"
        )
        top_row.addWidget(hero_ico)
        top_row.addWidget(lbl_name)
        top_row.addStretch(1)
        top_row.addWidget(badge)
        h_lay.addLayout(top_row)

        desc = QLabel(
            "El motor busca movimientos con dirección clara apoyados por impulso sano y volumen real. "
            "Primero te avisa en amarillo (PREPARANDO) cuando se alinean 3 de 4 condiciones en la vela en curso, "
            "y solo CONFIRMA cuando la vela cierra oficialmente cumpliendo las 4 condiciones (sin repaint)."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 13px; line-height: 1.4;")
        h_lay.addWidget(desc)

        self._lbl_live_strip = QLabel("")
        self._lbl_live_strip.setStyleSheet(
            f"background-color: #0f172a; color: {ACCENT_CYAN}; border: 1px solid #263244; "
            "border-radius: 6px; padding: 8px 12px; font-weight: 700;"
        )
        h_lay.addWidget(self._lbl_live_strip)
        lay.addWidget(hero)

        # 1.5 Guía clara de qué significa cada indicación en pantalla
        stages_title = QLabel("Qué significa cada aviso del panel derecho (Cuándo entrar y cuándo esperar)")
        stages_title.setObjectName("Title")
        lay.addWidget(stages_title)

        stages_row = QHBoxLayout()
        stages_row.setSpacing(10)
        for st_title, st_color, st_body in (
            (
                "1. ESPERA (Gris)",
                TEXT_MUTED,
                "Menos de 3 condiciones alineadas. El mercado aún no da ventaja clara: solo observa y NO entres.",
            ),
            (
                "2. CASI LISTO · COMPRA / VENTA (Ámbar)",
                COLOR_AMBER,
                "3/4 condiciones (o 4/4 con la vela todavía abierta). Prepárate y revisa SL/TP, pero ESPERA a que el reloj llegue a 00:00 para evitar mechas falsas.",
            ),
            (
                "3. COMPRAR / VENDER AHORA (Verde / Rojo)",
                COLOR_GREEN,
                "La vela cerró oficialmente con 4/4 condiciones confirmadas (sin repaint). Aquí es la entrada según el plan, respetando siempre tu Stop Loss.",
            ),
        ):
            st_card = QFrame()
            st_card.setObjectName("Card")
            st_card.setStyleSheet(
                f"QFrame#Card {{ background-color: #192231; border: 1px solid #263244; "
                f"border-top: 3px solid {st_color}; border-radius: 8px; }}"
            )
            st_lay = QVBoxLayout(st_card)
            st_lay.setContentsMargins(12, 10, 12, 10)
            st_lay.setSpacing(5)
            lbl_h = QLabel(st_title)
            lbl_h.setStyleSheet(f"color: {st_color}; font-weight: 800; background: transparent;")
            lbl_b = QLabel(st_body)
            lbl_b.setWordWrap(True)
            lbl_b.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
            st_lay.addWidget(lbl_h)
            st_lay.addWidget(lbl_b)
            stages_row.addWidget(st_card, 1)
        lay.addLayout(stages_row)

        # 2. Cuadrícula de los 4 indicadores activos
        sec_title = QLabel("Indicadores que está usando el sistema (en tiempo real)")
        sec_title.setObjectName("Title")
        lay.addWidget(sec_title)

        grid = QGridLayout()
        grid.setSpacing(10)

        p = self._params
        rr = (
            p.atr_target_multiplier / p.atr_stop_multiplier
            if p.atr_stop_multiplier > 0
            else 0.0
        )

        card_ema, self._lbl_live_ema = self._make_indicator_card(
            icon_name="live",
            title=f"1. Tendencia y Precio — EMA {p.ema_fast} y EMA {p.ema_slow}",
            role="Medias móviles exponenciales (dirección del mercado)",
            rule=(
                f"Compra: EMA {p.ema_fast} > EMA {p.ema_slow} y precio por encima de EMA {p.ema_fast}.\n"
                f"Venta: EMA {p.ema_fast} < EMA {p.ema_slow} y precio por debajo de EMA {p.ema_fast}."
            ),
            accent=ACCENT_CYAN,
        )
        card_rsi, self._lbl_live_rsi = self._make_indicator_card(
            icon_name="rsi",
            title=f"2. Fuerza / Impulso — RSI ({p.rsi_period})",
            role="Índice de Fuerza Relativa (filtra entradas agotadas)",
            rule=(
                f"Compra: RSI entre {p.rsi_buy_min:.0f} y {p.rsi_buy_max:.0f} (impulso alcista sin sobrecompra).\n"
                f"Venta: RSI entre {p.rsi_sell_min:.0f} y {p.rsi_sell_max:.0f} (impulso bajista sin sobreventa)."
            ),
            accent=COLOR_GREEN,
        )
        card_vol, self._lbl_live_vol = self._make_indicator_card(
            icon_name="volume",
            title=f"3. Participación — Volumen Relativo ({p.volume_period} velas)",
            role="Compara el volumen actual contra su media móvil",
            rule=(
                f"Exige al menos {p.volume_multiplier:.1f}× el volumen promedio de las últimas "
                f"{p.volume_period} velas para filtrar rupturas débiles o falsas."
            ),
            accent=COLOR_AMBER,
        )
        card_atr, self._lbl_live_atr = self._make_indicator_card(
            icon_name="atr",
            title=f"4. Volatilidad y Riesgo — ATR ({p.atr_period})",
            role="Rango Verdadero Promedio (ajusta SL y TP al par)",
            rule=(
                f"Stop Loss sugerido: {p.atr_stop_multiplier:.1f}× ATR · "
                f"Take Profit sugerido: {p.atr_target_multiplier:.1f}× ATR "
                f"(relación beneficio/riesgo 1:{rr:.2f})."
            ),
            accent=COLOR_RED,
        )

        grid.addWidget(card_ema, 0, 0)
        grid.addWidget(card_rsi, 0, 1)
        grid.addWidget(card_vol, 1, 0)
        grid.addWidget(card_atr, 1, 1)
        lay.addLayout(grid)

        # 3. Reglas de disparo, protecciones y guía de uso
        rules_card = QFrame()
        rules_card.setObjectName("Panel")
        r_lay = QVBoxLayout(rules_card)
        r_lay.setContentsMargins(16, 14, 16, 14)
        r_lay.setSpacing(6)

        lbl_rules_hdr = QLabel("Reglas de disparo, protecciones y cuándo usarla")
        lbl_rules_hdr.setObjectName("Title")
        r_lay.addWidget(lbl_rules_hdr)

        bullet_lines = [
            f"• Etapa 1 (PREPARANDO): se activa intravela con {p.min_confluences_preparing}/4 condiciones para que pongas atención.",
            f"• Etapa 2 (CONFIRMADA): solo se dispara al cerrar la vela con {p.min_confluences_confirmed}/4 condiciones.",
            f"• Cooldown anti-ruido: tras confirmar una señal, espera {p.cooldown_candles} velas cerradas antes de repetir en el mismo sentido.",
            "• Dónde funciona mejor: mercados con tendencia clara (sesiones con liquidez).",
            "• Cuándo tener cuidado: mercados laterales / en rango donde las EMAs se cruzan continuamente.",
            "• Seguridad: modo 100% estudio, alertas y simulación (nunca ejecuta órdenes con dinero real).",
        ]
        lbl_bullets = QLabel("\n".join(bullet_lines))
        lbl_bullets.setWordWrap(True)
        lbl_bullets.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 13px; line-height: 1.5;")
        r_lay.addWidget(lbl_bullets)
        lay.addWidget(rules_card)
        lay.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

        self.refresh_live()

    def _make_indicator_card(
        self,
        *,
        icon_name: str,
        title: str,
        role: str,
        rule: str,
        accent: str,
    ) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        card.setStyleSheet(
            f"QFrame#Card {{ background-color: #192231; border: 1px solid #263244; "
            f"border-left: 3px solid {accent}; border-radius: 8px; }}"
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(5)

        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        ico = QLabel()
        ico.setStyleSheet("background: transparent;")
        ico.setPixmap(app_pixmap(icon_name, accent, 18))
        lbl_t = QLabel(title)
        lbl_t.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 14px; font-weight: 800; background: transparent;")
        title_row.addWidget(ico)
        title_row.addWidget(lbl_t, 1)
        lay.addLayout(title_row)

        lbl_role = QLabel(role)
        lbl_role.setStyleSheet(f"color: {accent}; font-size: 11px; font-weight: 700; background: transparent;")
        lbl_rule = QLabel(rule)
        lbl_rule.setWordWrap(True)
        lbl_rule.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; background: transparent;")

        lbl_live = QLabel("En vivo: esperando velas...")
        lbl_live.setAlignment(Qt.AlignmentFlag.AlignLeft)
        lbl_live.setStyleSheet(
            f"color: {TEXT_PRIMARY}; background-color: #0f172a; border-radius: 5px; "
            "padding: 5px 8px; font-size: 12px; font-weight: 700;"
        )

        lay.addWidget(lbl_role)
        lay.addWidget(lbl_rule)
        lay.addWidget(lbl_live)
        return card, lbl_live

    def refresh_live(self) -> None:
        """Actualiza los valores en vivo del par seleccionado desde el ViewModel."""
        sym = self._vm.active_symbol
        tf = self._vm.active_timeframe
        sig = self._vm.signal

        if sig is None:
            self._lbl_live_strip.setText(
                f"Activo actual: {sym} · {tf}  |  Estado: Esperando datos / calentamiento del motor"
            )
            self._lbl_live_ema.setText("En vivo: esperando velas...")
            self._lbl_live_rsi.setText("En vivo: esperando velas...")
            self._lbl_live_vol.setText("En vivo: esperando velas...")
            self._lbl_live_atr.setText("En vivo: esperando velas...")
            return

        stage_txt = {
            SignalStage.NEUTRAL: "ESPERA",
            SignalStage.PREPARING: "PREPARANDO",
            SignalStage.CONFIRMED: "CONFIRMADA",
        }[sig.stage]
        side_txt = (
            "COMPRA" if sig.side is Side.BUY else ("VENTA" if sig.side is Side.SELL else "NEUTRAL")
        )
        self._lbl_live_strip.setText(
            f"Activo actual: {sym} · {tf}  |  Precio: {format_price_label(sig.price)}  |  "
            f"Estado: {stage_txt} ({side_txt} · {sig.confluences}/{sig.max_confluences})"
        )

        ind = sig.indicators
        ema_f = ind.get("ema_fast", 0.0)
        ema_s = ind.get("ema_slow", 0.0)
        rsi = ind.get("rsi", 0.0)
        vol_ratio = ind.get("volume_ratio", 0.0)
        atr = ind.get("atr", 0.0)

        dir_txt = "Alcista (EMA rápida > lenta)" if ema_f > ema_s else "Bajista (EMA rápida < lenta)"
        self._lbl_live_ema.setText(
            f"En vivo: EMA {self._params.ema_fast}={format_price_label(ema_f)} · "
            f"EMA {self._params.ema_slow}={format_price_label(ema_s)} ({dir_txt})"
        )
        self._lbl_live_rsi.setText(f"En vivo: RSI = {rsi:.1f}")
        self._lbl_live_vol.setText(
            f"En vivo: {vol_ratio:.2f}× respecto a media (requiere ≥ {self._params.volume_multiplier:.1f}×)"
        )
        self._lbl_live_atr.setText(f"En vivo: ATR = {format_price_label(atr)}")

    def apply_font_size(self, font_size: int) -> None:
        """Escala dinámicamente las lecturas en vivo según la preferencia de fuente."""
        px = max(11, min(22, int(font_size)))
        live_style = (
            f"color: {TEXT_PRIMARY}; background-color: #0f172a; border-radius: 5px; "
            f"padding: 6px 8px; font-size: {max(11, px - 1)}px; font-weight: 700;"
        )
        for lbl in (self._lbl_live_ema, self._lbl_live_rsi, self._lbl_live_vol, self._lbl_live_atr):
            lbl.setStyleSheet(live_style)
        self._lbl_live_strip.setStyleSheet(
            f"background-color: #0f172a; color: {ACCENT_CYAN}; border: 1px solid #263244; "
            f"border-radius: 6px; padding: 8px 12px; font-size: {px}px; font-weight: 700;"
        )
