"""Pestaña Estrategia renovada: tarjetas didácticas ('Cómo se trabaja') desde strategies.yaml."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from trader.adapters.ui.chart_widget import format_price_label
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
from trader.adapters.ui.view_model import MarketViewModel
from trader.config import StrategiesCatalog, StrategyGroupConfig, load_strategies_catalog
from trader.domain.engine.rules import EngineParams
from trader.domain.models import MarketType, Side, SignalStage
from trader.domain.regime.classifier import MarketRegime
from trader.domain.strategies.recommender import (
    GroupMetadata,
    RecommendationStatus,
    StrategyRecommender,
)


def _badge_style(status: RecommendationStatus) -> tuple[str, str]:
    if status is RecommendationStatus.RECOMENDADO:
        return "Recomendado ahora", COLOR_GREEN
    if status is RecommendationStatus.CAUTELA:
        return "Usar con cautela", COLOR_AMBER
    if status is RecommendationStatus.ESPERAR_VOLATILIDAD:
        return "Pausar (Volatilidad)", COLOR_RED
    return "No recomendado aquí", COLOR_RED


class StrategyOverviewWidget(QWidget):
    """Muestra las tarjetas didácticas de los 5 grupos núcleo, régimen en vivo y lecturas."""

    request_activate_group = Signal(str)
    request_toggle_suggest_switch = Signal(bool)
    request_toggle_experimental = Signal(bool)

    def __init__(
        self,
        engine_params: EngineParams,
        vm: MarketViewModel,
        *,
        catalog: StrategiesCatalog | None = None,
        suggest_regime_switch: bool = True,
        show_experimental: bool = False,
        study_badge_provider: Callable[[str, str, str], str | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._params = engine_params
        self._vm = vm
        self._catalog = catalog or load_strategies_catalog()
        self._active_market = MarketType.CRYPTO
        self._show_experimental = show_experimental
        self._study_badge_provider = study_badge_provider

        metas = tuple(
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
        self._recommender = StrategyRecommender(metas)
        self._groups_by_id: dict[str, StrategyGroupConfig] = {g.id: g for g in self._catalog.groups}
        self._card_widgets: dict[str, dict[str, object]] = {}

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

        # 1. Cabecera en vivo: Régimen + Controles de sugerencia/experimentales
        hero = QFrame()
        hero.setObjectName("Panel")
        h_lay = QVBoxLayout(hero)
        h_lay.setContentsMargins(16, 14, 16, 14)
        h_lay.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        hero_ico = QLabel()
        hero_ico.setPixmap(app_pixmap("strategy", ACCENT_CYAN, 22))
        lbl_name = QLabel("Playbooks y Estrategias del Copiloto")
        lbl_name.setObjectName("Title")
        self._lbl_regime_pill = QLabel("RÉGIMEN: ANALIZANDO")
        self._lbl_regime_pill.setStyleSheet(
            f"background-color: rgba(56, 189, 248, 0.16); color: {ACCENT_CYAN}; "
            f"border: 1px solid {ACCENT_CYAN}; border-radius: 6px; padding: 3px 9px; font-weight: 800;"
        )
        top_row.addWidget(hero_ico)
        top_row.addWidget(lbl_name)
        top_row.addStretch(1)
        top_row.addWidget(self._lbl_regime_pill)
        h_lay.addLayout(top_row)

        self._lbl_live_strip = QLabel("")
        self._lbl_live_strip.setWordWrap(True)
        self._lbl_live_strip.setStyleSheet(
            f"background-color: #0f172a; color: {ACCENT_CYAN}; border: 1px solid #263244; "
            "border-radius: 6px; padding: 8px 12px; font-weight: 700;"
        )
        h_lay.addWidget(self._lbl_live_strip)

        # Lecturas numéricas en vivo (compatibles con pruebas existentes y consulta rápida)
        live_row = QHBoxLayout()
        live_row.setSpacing(8)
        self._lbl_live_ema = self._make_live_pill("EMA: esperando...")
        self._lbl_live_rsi = self._make_live_pill("RSI: esperando...")
        self._lbl_live_vol = self._make_live_pill("Vol: esperando...")
        self._lbl_live_atr = self._make_live_pill("ATR: esperando...")
        for lbl in (self._lbl_live_ema, self._lbl_live_rsi, self._lbl_live_vol, self._lbl_live_atr):
            live_row.addWidget(lbl, 1)
        h_lay.addLayout(live_row)

        opts_row = QHBoxLayout()
        opts_row.setSpacing(16)
        self._chk_suggest = QCheckBox("Sugerir cambio automático al cambiar régimen")
        self._chk_suggest.setChecked(suggest_regime_switch)
        self._chk_suggest.toggled.connect(self.request_toggle_suggest_switch.emit)
        self._chk_experimental = QCheckBox("Mostrar experimentales")
        self._chk_experimental.setChecked(show_experimental)
        self._chk_experimental.toggled.connect(self._on_toggle_experimental)
        opts_row.addWidget(self._chk_suggest)
        opts_row.addWidget(self._chk_experimental)
        opts_row.addStretch(1)
        h_lay.addLayout(opts_row)
        lay.addWidget(hero)

        # 2. Guía rápida de los 3 estados del panel derecho
        stages_row = QHBoxLayout()
        stages_row.setSpacing(10)
        for st_title, st_color, st_body in (
            ("1. ESPERA (Gris)", TEXT_MUTED, "Menos de 3 condiciones alineadas: observa, NO entres."),
            ("2. CASI LISTO (Ámbar)", COLOR_AMBER, "3/4 (o 4/4 intravela): prepárate, espera al cierre 00:00 para evitar mechas falsas."),
            ("3. COMPRAR / VENDER AHORA", COLOR_GREEN, "Vela cerrada con 4/4 confirmadas (sin repaint): entrada según el plan respetando SL."),
        ):
            st_card = QFrame()
            st_card.setObjectName("Card")
            st_card.setStyleSheet(
                f"QFrame#Card {{ background-color: #192231; border: 1px solid #263244; "
                f"border-top: 3px solid {st_color}; border-radius: 8px; }}"
            )
            st_lay = QVBoxLayout(st_card)
            st_lay.setContentsMargins(10, 8, 10, 8)
            st_lay.setSpacing(3)
            lbl_h = QLabel(st_title)
            lbl_h.setStyleSheet(f"color: {st_color}; font-weight: 800; background: transparent;")
            lbl_b = QLabel(st_body)
            lbl_b.setWordWrap(True)
            lbl_b.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
            st_lay.addWidget(lbl_h)
            st_lay.addWidget(lbl_b)
            stages_row.addWidget(st_card, 1)
        lay.addLayout(stages_row)

        # 3. Tarjetas didácticas de los grupos (alimentadas 100% desde config/strategies.yaml)
        self._cards_container = QVBoxLayout()
        self._cards_container.setSpacing(12)
        lay.addLayout(self._cards_container)
        lay.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

        self._build_group_cards()
        self.refresh_live()

    @staticmethod
    def _make_live_pill(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(
            f"color: {TEXT_PRIMARY}; background-color: #0f172a; border: 1px solid #263244; "
            "border-radius: 6px; padding: 5px 8px; font-weight: 700;"
        )
        return lbl

    def set_market_context(self, market: MarketType) -> None:
        self._active_market = market
        self.refresh_live()

    def _on_toggle_experimental(self, checked: bool) -> None:
        self._show_experimental = checked
        self.request_toggle_experimental.emit(checked)
        for gid, refs in self._card_widgets.items():
            cfg = self._groups_by_id.get(gid)
            frame = refs["frame"]
            if isinstance(frame, QFrame) and cfg is not None:
                frame.setVisible(checked or cfg.tier == "core")

    def _build_group_cards(self) -> None:
        for cfg in self._catalog.groups:
            card = QFrame()
            card.setObjectName("Panel")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(16, 14, 16, 14)
            c_lay.setSpacing(10)

            # 1. Encabezado + Insignia de recomendación + Botón Activar
            hdr = QHBoxLayout()
            hdr.setSpacing(10)
            lbl_title = QLabel(cfg.name)
            lbl_title.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 800; background: transparent;")
            lbl_rec = QLabel("Recomendado ahora")
            lbl_rec.setStyleSheet(
                f"color: {COLOR_GREEN}; border: 1px solid {COLOR_GREEN}; border-radius: 6px; padding: 2px 8px; font-weight: 800;"
            )
            lbl_study_badge = QLabel("")
            lbl_study_badge.setStyleSheet(
                f"color: {ACCENT_CYAN}; background-color: rgba(56, 189, 248, 0.12); "
                f"border: 1px solid {ACCENT_CYAN}; border-radius: 6px; padding: 2px 8px; font-weight: 700;"
            )
            lbl_study_badge.hide()
            btn_act = QPushButton("Activar")
            btn_act.setIcon(app_icon("confirm", ACCENT_CYAN))
            btn_act.clicked.connect(lambda _c, gid=cfg.id: self.request_activate_group.emit(gid))
            hdr.addWidget(lbl_title)
            hdr.addWidget(lbl_rec)
            hdr.addWidget(lbl_study_badge)
            hdr.addStretch(1)
            hdr.addWidget(btn_act)
            c_lay.addLayout(hdr)

            lbl_rec_reason = QLabel("")
            lbl_rec_reason.setWordWrap(True)
            lbl_rec_reason.setObjectName("Muted")
            c_lay.addWidget(lbl_rec_reason)

            # 2. Bloque "Cómo se trabaja" (1. Filtro · 2. Zona · 3. Gatillo)
            how_box = QFrame()
            how_box.setObjectName("Card")
            how_lay = QVBoxLayout(how_box)
            how_lay.setContentsMargins(12, 10, 12, 10)
            how_lay.setSpacing(4)
            lbl_how_h = QLabel("Cómo se trabaja (Equipo: Filtro → Zona → Gatillo)")
            lbl_how_h.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 800; background: transparent;")
            lbl_how_body = QLabel(
                f"1. Filtro: {cfg.guide.filter_step}\n"
                f"2. Zona: {cfg.guide.zone_step}\n"
                f"3. Gatillo: {cfg.guide.trigger_step}"
            )
            lbl_how_body.setWordWrap(True)
            lbl_how_body.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
            how_lay.addWidget(lbl_how_h)
            how_lay.addWidget(lbl_how_body)
            c_lay.addWidget(how_box)

            # 3. Dónde usarla / Dónde evitarla + Qué dibuja y riesgo
            meta_row = QHBoxLayout()
            meta_row.setSpacing(10)

            where_lbl = QLabel(
                f"Dónde usarla: {cfg.guide.where_to_use}\n"
                f"Dónde evitarla: {cfg.guide.where_to_avoid}"
            )
            where_lbl.setWordWrap(True)
            where_lbl.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent;")

            risk_lbl = QLabel(
                f"Qué dibuja: {', '.join(cfg.overlays)}\n"
                f"Gestión de riesgo: {cfg.guide.risk_management}"
            )
            risk_lbl.setWordWrap(True)
            risk_lbl.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent;")

            meta_row.addWidget(where_lbl, 1)
            meta_row.addWidget(risk_lbl, 1)
            c_lay.addLayout(meta_row)

            # 4. Clave de lectura
            tip_lbl = QLabel(f"Clave de lectura: {cfg.guide.reading_tip}")
            tip_lbl.setWordWrap(True)
            tip_lbl.setStyleSheet(
                f"color: {COLOR_AMBER}; background-color: rgba(245, 158, 11, 0.10); "
                "border-radius: 6px; padding: 6px 10px; font-weight: 600;"
            )
            c_lay.addWidget(tip_lbl)

            if cfg.tier != "core" and not self._show_experimental:
                card.hide()

            self._cards_container.addWidget(card)
            self._card_widgets[cfg.id] = {
                "frame": card,
                "badge": lbl_rec,
                "study_badge": lbl_study_badge,
                "reason": lbl_rec_reason,
                "button": btn_act,
            }

    def refresh_live(self) -> None:
        sym = self._vm.active_symbol
        tf = self._vm.active_timeframe
        sig = self._vm.signal
        ctx = self._vm.strategy_context
        active_gid = self._vm.active_group_id
        has_real_vol = self._active_market is MarketType.CRYPTO

        regime_enum = MarketRegime.RANGING
        if ctx is not None:
            try:
                regime_enum = MarketRegime(ctx.regime)
            except ValueError:
                regime_enum = MarketRegime.RANGING
            self._lbl_regime_pill.setText(f"RÉGIMEN: {ctx.regime.upper()}")
        else:
            self._lbl_regime_pill.setText("RÉGIMEN: ANALIZANDO")

        if sig is None:
            self._lbl_live_strip.setText(
                f"Activo: {sym} · {tf} ({self._active_market.value.upper()})  |  Grupo activo: {active_gid}"
            )
            self._lbl_live_ema.setText("EMA: esperando velas...")
            self._lbl_live_rsi.setText("RSI: esperando velas...")
            self._lbl_live_vol.setText("Vol: esperando velas...")
            self._lbl_live_atr.setText("ATR: esperando velas...")
        else:
            stage_txt = {
                SignalStage.NEUTRAL: "ESPERA",
                SignalStage.PREPARING: "PREPARANDO",
                SignalStage.CONFIRMED: "CONFIRMADA",
            }[sig.stage]
            side_txt = "COMPRA" if sig.side is Side.BUY else ("VENTA" if sig.side is Side.SELL else "NEUTRAL")
            self._lbl_live_strip.setText(
                f"Activo: {sym} · {tf}  |  Precio: {format_price_label(sig.price)}  |  "
                f"Grupo: {active_gid}  |  {stage_txt} ({side_txt} {sig.confluences}/{sig.max_confluences})"
            )
            ind = sig.indicators
            ema_f = ind.get("ema_fast", 0.0)
            ema_s = ind.get("ema_slow", 0.0)
            rsi = ind.get("rsi", 0.0)
            vol_ratio = ind.get("volume_ratio", 0.0)
            atr = ind.get("atr", 0.0)
            self._lbl_live_ema.setText(
                f"EMA {self._params.ema_fast}={format_price_label(ema_f)} · EMA {self._params.ema_slow}={format_price_label(ema_s)}"
            )
            self._lbl_live_rsi.setText(f"RSI = {rsi:.1f}")
            self._lbl_live_vol.setText(f"Vol = {vol_ratio:.2f}×")
            self._lbl_live_atr.setText(f"ATR = {format_price_label(atr)}")

        # Actualizar insignias de recomendación y botón ACTIVA en cada tarjeta
        for gid, refs in self._card_widgets.items():
            cfg = self._groups_by_id.get(gid)
            if cfg is None:
                continue
            meta = GroupMetadata(
                id=cfg.id,
                name=cfg.name,
                tier=cfg.tier,
                target_regimes=cfg.target_regimes,
                ideal_markets=cfg.ideal_markets,
                min_timeframe=cfg.min_timeframe,
                ideal_timeframes=cfg.ideal_timeframes,
                requires_real_volume=cfg.requires_real_volume,
                volume_fallback_for_forex=cfg.volume_fallback_for_forex,
            )
            rec = self._recommender.evaluate_group(
                meta,
                market=self._active_market,
                has_real_volume=has_real_vol,
                timeframe=tf,
                regime=regime_enum,
            )
            badge_txt, badge_color = _badge_style(rec.status)
            badge_lbl = refs["badge"]
            study_lbl = refs.get("study_badge")
            reason_lbl = refs["reason"]
            btn = refs["button"]
            frame = refs["frame"]

            if isinstance(study_lbl, QLabel):
                study_txt = (
                    self._study_badge_provider(sym, tf, gid)
                    if self._study_badge_provider is not None
                    else None
                )
                if study_txt:
                    study_lbl.setText(f"✓ {study_txt}")
                    study_lbl.show()
                else:
                    study_lbl.hide()

            if isinstance(badge_lbl, QLabel):
                badge_lbl.setText(badge_txt)
                badge_lbl.setStyleSheet(
                    f"color: {badge_color}; border: 1px solid {badge_color}; "
                    "border-radius: 6px; padding: 2px 8px; font-weight: 800; background: transparent;"
                )
            if isinstance(reason_lbl, QLabel):
                reason_lbl.setText(rec.reason)
            if isinstance(btn, QPushButton):
                is_active = gid == active_gid
                btn.setEnabled(not rec.hard_blocked and not is_active)
                if is_active:
                    btn.setText(" ✓ ACTIVA")
                    btn.setStyleSheet(
                        f"background-color: rgba(16, 185, 129, 0.22); color: {COLOR_GREEN}; "
                        f"border: 1px solid {COLOR_GREEN}; font-weight: 800;"
                    )
                elif rec.hard_blocked:
                    btn.setText("Solo Cripto")
                    btn.setStyleSheet(f"color: {TEXT_MUTED};")
                else:
                    btn.setText(" Activar")
                    btn.setStyleSheet("")
            if isinstance(frame, QFrame):
                border_c = COLOR_GREEN if gid == active_gid else "#263244"
                frame.setStyleSheet(
                    f"QFrame#Panel {{ background-color: #131a24; border: 1px solid {border_c}; border-radius: 10px; }}"
                )

    def apply_font_size(self, font_size: int) -> None:
        px = max(11, min(22, int(font_size)))
        self._lbl_live_strip.setStyleSheet(
            f"background-color: #0f172a; color: {ACCENT_CYAN}; border: 1px solid #263244; "
            f"border-radius: 6px; padding: 8px 12px; font-size: {px}px; font-weight: 700;"
        )
