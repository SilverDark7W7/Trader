"""Los 5 playbooks núcleo (tier: core) trabajando por equipo (Filtro -> Zona -> Gatillo)."""

from __future__ import annotations

from trader.domain.engine.hub import MarketSnapshot
from trader.domain.engine.rules import EngineParams
from trader.domain.models import Side, SignalStage
from trader.domain.regime.classifier import MarketRegime, RegimeState
from trader.domain.strategies.protocol import (
    ChartOverlay,
    GroupEvaluation,
    OverlayKind,
    StrategyProtocol,
    StrategyRole,
    StrategyVote,
)

CORE_GROUP_IDS: tuple[str, ...] = (
    "impulso_rapido",
    "tendencia_institucional",
    "cazador_rangos",
    "ruptura_volatilidad",
    "flujo_intradia_vwap",
)

PLAYBOOK_STYLE_TAGS: dict[str, str] = {
    "impulso_rapido": "Tendencia",
    "tendencia_institucional": "Tendencia",
    "cazador_rangos": "Reversión (contra-extremo)",
    "ruptura_volatilidad": "Ruptura",
    "flujo_intradia_vwap": "Intradía",
}

PLAYBOOK_DEFAULT_CONDITIONS: dict[str, tuple[str, str, str, str]] = {
    "impulso_rapido": ("Tendencia", "Precio", "Fuerza", "Volumen"),
    "tendencia_institucional": ("Macro SMA", "Zona Fib", "Rechazo", "Giro RSI"),
    "cazador_rangos": ("Rango ADX", "Banda BB", "RSI Extremo", "Regreso BB"),
    "ruptura_volatilidad": ("Squeeze", "Sesgo Macro", "Ruptura", "Expansión"),
    "flujo_intradia_vwap": ("Sesgo VWAP", "Retesteo", "EMA 20", "Vol. Real"),
}


def playbook_style_tag(group_id: str) -> str:
    """Devuelve la micro-etiqueta de naturaleza del Playbook (Tendencia/Reversión/Ruptura/Intradía)."""
    return PLAYBOOK_STYLE_TAGS.get(group_id, "Estrategia")


def _decide_stage(
    score: int,
    max_score: int,
    min_prep: int,
    is_closed: bool,
    side: Side | None,
) -> tuple[SignalStage, Side | None]:
    if side is None or score < min_prep:
        return SignalStage.NEUTRAL, None
    if score >= max_score and is_closed:
        return SignalStage.CONFIRMED, side
    return SignalStage.PREPARING, side


def _mtf_mentor_suffix(snapshot: MarketSnapshot, side: Side | None) -> str:
    mtf = snapshot.mtf
    if mtf is None or not mtf.ready or mtf.direction is None or side is None:
        return ""
    dir_txt = "alcista" if mtf.direction is Side.BUY else "bajista"
    if mtf.direction is side:
        return f" A favor de {mtf.timeframe} ({dir_txt})."
    return f" Precaución: en contra de {mtf.timeframe} ({dir_txt})."


class ImpulsoRapidoPlaybook:
    """1. Impulso Rápido: EMA 20/50 + Precio + RSI + Volumen real (Cripto) o ATR (Forex)."""

    group_id = "impulso_rapido"
    required_indicators = frozenset({"ema_20", "ema_50", "rsi_14", "atr_14", "volume_20", "adx_14"})
    requires_real_volume = False

    def __init__(self, params: EngineParams | None = None) -> None:
        self._p = params or EngineParams()

    def evaluate(self, snapshot: MarketSnapshot, regime: RegimeState) -> GroupEvaluation:
        overlays = (
            ChartOverlay("ema_20", OverlayKind.SERIES, f"EMA {self._p.ema_fast}", "#38bdf8"),
            ChartOverlay("ema_50", OverlayKind.SERIES, f"EMA {self._p.ema_slow}", "#f59e0b"),
        )
        if (
            snapshot.ema_fast is None
            or snapshot.ema_slow is None
            or snapshot.rsi is None
            or snapshot.atr is None
        ):
            return GroupEvaluation(
                group_id=self.group_id,
                stage=SignalStage.NEUTRAL,
                side=None,
                confluences=0,
                max_confluences=4,
                stop_loss=None,
                take_profit=None,
                reason="calentando indicadores",
                mentor_message="Esperando historial suficiente para calcular EMA 20/50, RSI y ATR.",
                volume_mode_note="",
                votes=(),
                overlays=overlays,
            )

        c = snapshot.candle
        ef, es, rsi, atr = snapshot.ema_fast, snapshot.ema_slow, snapshot.rsi, snapshot.atr
        side = Side.BUY if ef >= es else Side.SELL

        trend_ok = (ef > es) if side is Side.BUY else (ef < es)
        price_ok = (c.close > ef) if side is Side.BUY else (c.close < ef)
        rsi_ok = (
            (self._p.rsi_buy_min <= rsi < self._p.rsi_buy_max)
            if side is Side.BUY
            else (self._p.rsi_sell_min < rsi <= self._p.rsi_sell_max)
        )

        # Volumen real en Cripto (vs mediana 20v; proyección solo visual en vela abierta, 0 repaint al cierre)
        if snapshot.has_real_volume:
            vol_ratio = snapshot.volume_ratio or 0.0
            vol_ok = vol_ratio >= self._p.volume_multiplier
            if not snapshot.is_closed and snapshot.projected_volume_ratio is not None:
                proj_r = snapshot.projected_volume_ratio
                vol_note = (
                    f"Volumen real: {vol_ratio:.2f}× · proy. ~{proj_r:.2f}× mediana 20v "
                    f"(req ≥ {self._p.volume_multiplier:.1f}× al cierre)"
                )
            else:
                vol_note = f"Volumen real Cripto: {vol_ratio:.2f}× mediana 20v (req ≥ {self._p.volume_multiplier:.1f}×)"
            vol_missing = f"volumen real ({vol_ratio:.2f}× vs {self._p.volume_multiplier:.1f}× mediana requerido; riesgo de movimiento sin fuerza)"
        else:
            body_r = snapshot.body_atr_ratio or 0.0
            range_r = snapshot.range_atr_ratio or 0.0
            vol_ok = body_r >= 0.55 or range_r >= 1.20
            vol_note = f"Forex (sin vol. real): expansión vela {body_r:.2f}× cuerpo / {range_r:.2f}× rango ATR"
            vol_missing = f"expansión de vela en Forex ({body_r:.2f}× cuerpo ATR; falta impulso limpio)"

        score = int(trend_ok) + int(price_ok) + int(rsi_ok) + int(vol_ok)
        stage, active_side = _decide_stage(score, 4, self._p.min_confluences_preparing, snapshot.is_closed, side)

        sl = (
            c.close - atr * self._p.atr_stop_multiplier
            if side is Side.BUY
            else c.close + atr * self._p.atr_stop_multiplier
        )
        tp = (
            c.close + atr * self._p.atr_target_multiplier
            if side is Side.BUY
            else c.close - atr * self._p.atr_target_multiplier
        )

        votes = (
            StrategyVote("ema_trend_filter", StrategyRole.FILTER, side if trend_ok else None, trend_ok, int(trend_ok), 1, f"EMA20 {'>' if ef > es else '<'} EMA50", short_label="Tendencia"),
            StrategyVote("ema_price_zone", StrategyRole.SETUP, side if price_ok else None, price_ok, int(price_ok), 1, "Precio del lado correcto de EMA20", short_label="Precio"),
            StrategyVote("rsi_momentum", StrategyRole.TRIGGER, side if rsi_ok else None, rsi_ok, int(rsi_ok), 1, f"RSI {rsi:.1f}", short_label="Fuerza"),
            StrategyVote("volume_or_atr", StrategyRole.TRIGGER, side if vol_ok else None, vol_ok, int(vol_ok), 1, vol_note, volume_mode_note=vol_note, short_label="Volumen" if snapshot.has_real_volume else "Expansión"),
        )

        side_es = "compra" if side is Side.BUY else "venta"
        if stage is SignalStage.CONFIRMED:
            mentor = f"Impulso de {side_es} confirmado al cierre (4/4). Respeta tu SL.{_mtf_mentor_suffix(snapshot, side)}"
        else:
            missing: list[str] = []
            if not trend_ok:
                missing.append("cruce limpio EMA 20/50")
            if not price_ok:
                missing.append("precio sobre/bajo EMA 20")
            if not rsi_ok:
                missing.append(f"RSI en zona sana (actual {rsi:.1f})")
            if not vol_ok:
                missing.append(vol_missing)
            if not missing:
                mentor = f"4/4 alineado para {side_es}. Espera al cierre de la vela para evitar mechas falsas.{_mtf_mentor_suffix(snapshot, side)}"
            else:
                regime_warn = " Atención: mercado en RANGO." if regime.regime is MarketRegime.RANGING else ""
                mentor = f"Falta {missing[0]}.{regime_warn}{_mtf_mentor_suffix(snapshot, side)}"

        reason = ", ".join(v.reason for v in votes if v.passed) or "sin confluencias"
        return GroupEvaluation(
            group_id=self.group_id,
            stage=stage,
            side=active_side,
            confluences=score,
            max_confluences=4,
            stop_loss=sl,
            take_profit=tp,
            reason=reason,
            mentor_message=mentor,
            volume_mode_note=vol_note,
            votes=votes,
            overlays=overlays,
        )


class TendenciaInstitucionalPlaybook:
    """2. Tendencia Institucional: SMA 50/200 -> Zona Dorada Fib (0.50-0.618) -> Rechazo + RSI."""

    group_id = "tendencia_institucional"
    required_indicators = frozenset({"sma_50", "sma_200", "rsi_14", "atr_14", "adx_14", "swing_fib"})
    requires_real_volume = False

    def evaluate(self, snapshot: MarketSnapshot, regime: RegimeState) -> GroupEvaluation:
        overlays_list: list[ChartOverlay] = [
            ChartOverlay("sma_50", OverlayKind.SERIES, "SMA 50", "#38bdf8"),
            ChartOverlay("sma_200", OverlayKind.SERIES, "SMA 200", "#a855f7"),
        ]
        fib = snapshot.fib
        if fib is not None:
            overlays_list.extend(
                [
                    ChartOverlay(
                        "fib_golden_zone",
                        OverlayKind.ZONE,
                        "Zona Dorada Fib (0.50–0.618)",
                        "#F59E0B",
                        value_low=fib.golden_low,
                        value_high=fib.golden_high,
                    ),
                    ChartOverlay("fib_382", OverlayKind.LEVEL, "Fib 0.382", "#F59E0B", value_low=fib.r382),
                    ChartOverlay("fib_500", OverlayKind.LEVEL, "Fib 0.50", "#F59E0B", value_low=fib.r500),
                    ChartOverlay("fib_618", OverlayKind.LEVEL, "Fib 0.618", "#F59E0B", value_low=fib.r618),
                    ChartOverlay("fib_786", OverlayKind.LEVEL, "Fib 0.786", "#F59E0B", value_low=fib.r786),
                ]
            )
        overlays = tuple(overlays_list)

        if snapshot.sma_50 is None or snapshot.sma_200 is None or snapshot.rsi is None or snapshot.atr is None:
            return GroupEvaluation(
                group_id=self.group_id,
                stage=SignalStage.NEUTRAL,
                side=None,
                confluences=0,
                max_confluences=4,
                stop_loss=None,
                take_profit=None,
                reason="calentando SMA 200",
                mentor_message="Esperando 200 velas para confirmar sesgo institucional SMA 50/200.",
                volume_mode_note="",
                votes=(),
                overlays=overlays,
            )

        c = snapshot.candle
        atr = snapshot.atr
        side = Side.BUY if snapshot.sma_50 >= snapshot.sma_200 else Side.SELL
        macro_ok = (
            snapshot.sma_50 > snapshot.sma_200 and c.close > snapshot.sma_200
            if side is Side.BUY
            else snapshot.sma_50 < snapshot.sma_200 and c.close < snapshot.sma_200
        )

        # Zona Dorada Fibonacci causal (0.50 - 0.618 con tolerancia 0.15*ATR)
        fib_ok = (
            fib is not None
            and fib.direction is side
            and (
                fib.in_golden_zone(c.close, tolerance=atr * 0.15)
                or fib.in_golden_zone(c.low if side is Side.BUY else c.high, tolerance=atr * 0.10)
            )
        )

        # Vela de rechazo a favor de la tendencia
        candle_range = max(c.high - c.low, 1e-9)
        if side is Side.BUY:
            lower_wick = min(c.open, c.close) - c.low
            rejection_ok = c.close > c.open and (lower_wick / candle_range >= 0.30 or (c.close - c.open) >= atr * 0.35)
        else:
            upper_wick = c.high - max(c.open, c.close)
            rejection_ok = c.close < c.open and (upper_wick / candle_range >= 0.30 or (c.open - c.close) >= atr * 0.35)

        # Giro de RSI a favor del impulso
        prev_rsi = snapshot.prev_rsi if snapshot.prev_rsi is not None else snapshot.rsi
        rsi_turn_ok = (
            (snapshot.rsi > prev_rsi and 40.0 <= snapshot.rsi <= 68.0)
            if side is Side.BUY
            else (snapshot.rsi < prev_rsi and 32.0 <= snapshot.rsi <= 60.0)
        )

        score = int(macro_ok) + int(fib_ok) + int(rejection_ok) + int(rsi_turn_ok)
        stage, active_side = _decide_stage(score, 4, 3, snapshot.is_closed, side)

        if fib is not None and fib.direction is side:
            sl = (fib.r786 - atr * 0.3) if side is Side.BUY else (fib.r786 + atr * 0.3)
            risk = abs(c.close - sl)
            tp_2r = c.close + 2.0 * risk if side is Side.BUY else c.close - 2.0 * risk
            tp = max(tp_2r, fib.swing_high) if side is Side.BUY else min(tp_2r, fib.swing_low)
        else:
            sl = c.close - atr * 1.5 if side is Side.BUY else c.close + atr * 1.5
            tp = c.close + atr * 3.0 if side is Side.BUY else c.close - atr * 3.0

        votes = (
            StrategyVote("sma_50_200_macro", StrategyRole.FILTER, side if macro_ok else None, macro_ok, int(macro_ok), 1, "Sesgo macro SMA 50/200", short_label="Macro SMA"),
            StrategyVote("fib_pullback", StrategyRole.SETUP, side if fib_ok else None, fib_ok, int(fib_ok), 1, "Retroceso Zona Dorada Fib 0.50–0.618", short_label="Zona Fib"),
            StrategyVote("rejection_candle", StrategyRole.TRIGGER, side if rejection_ok else None, rejection_ok, int(rejection_ok), 1, "Vela de rechazo institucional", short_label="Rechazo"),
            StrategyVote("rsi_turn", StrategyRole.TRIGGER, side if rsi_turn_ok else None, rsi_turn_ok, int(rsi_turn_ok), 1, f"Giro RSI ({snapshot.rsi:.1f})", short_label="Giro RSI"),
        )

        side_es = "compra" if side is Side.BUY else "venta"
        if stage is SignalStage.CONFIRMED:
            mentor = f"Rebote institucional en Zona Dorada confirmado ({side_es}). SL detrás de Fib 0.786.{_mtf_mentor_suffix(snapshot, side)}"
        elif not macro_ok:
            mentor = "Sin sesgo institucional claro: el precio aún no respeta el cruce SMA 50/200."
        elif not fib_ok:
            mentor = "Sesgo macro listo, esperando retroceso a la Zona Dorada Fibonacci (0.50–0.618) para no perseguir el precio."
        elif not rejection_ok:
            mentor = "Precio en Zona Dorada: falta vela de rechazo confirmada; entrar antes arriesga atrapar un cuchillo cayendo."
        elif not rsi_turn_ok:
            mentor = f"Zona y rechazo presentes, pero RSI ({snapshot.rsi:.1f}) aún no gira a favor."
        else:
            mentor = f"Setup institucional completo para {side_es}: espera el cierre oficial de la vela.{_mtf_mentor_suffix(snapshot, side)}"

        return GroupEvaluation(
            group_id=self.group_id,
            stage=stage,
            side=active_side,
            confluences=score,
            max_confluences=4,
            stop_loss=sl,
            take_profit=tp,
            reason=", ".join(v.reason for v in votes if v.passed) or "esperando retroceso Fib",
            mentor_message=mentor,
            volume_mode_note="Basado en estructura SMA/Fibonacci + acción del precio (apto Cripto y Forex).",
            votes=votes,
            overlays=overlays,
        )


class CazadorRangosPlaybook:
    """3. Cazador de Rangos: ADX < 20 -> Toque Bollinger (20, 2) -> RSI extremo + regreso."""

    group_id = "cazador_rangos"
    required_indicators = frozenset({"bollinger", "rsi_14", "atr_14", "adx_14"})
    requires_real_volume = False

    def evaluate(self, snapshot: MarketSnapshot, regime: RegimeState) -> GroupEvaluation:
        overlays = (
            ChartOverlay("bb_upper", OverlayKind.SERIES, "Bollinger Sup", "#94a3b8"),
            ChartOverlay("bb_mid", OverlayKind.SERIES, "Bollinger Media", "#38bdf8"),
            ChartOverlay("bb_lower", OverlayKind.SERIES, "Bollinger Inf", "#94a3b8"),
        )
        if (
            snapshot.bb_mid is None
            or snapshot.bb_upper is None
            or snapshot.bb_lower is None
            or snapshot.rsi is None
            or snapshot.atr is None
            or snapshot.adx is None
        ):
            return GroupEvaluation(
                group_id=self.group_id,
                stage=SignalStage.NEUTRAL,
                side=None,
                confluences=0,
                max_confluences=4,
                stop_loss=None,
                take_profit=None,
                reason="calentando Bollinger y ADX",
                mentor_message="Esperando historial para Bandas de Bollinger (20,2) y ADX 14.",
                volume_mode_note="",
                votes=(),
                overlays=overlays,
            )

        c = snapshot.candle
        atr = snapshot.atr
        adx = snapshot.adx
        rsi = snapshot.rsi

        range_ok = adx < 20.0
        touch_low = c.low <= snapshot.bb_lower
        touch_high = c.high >= snapshot.bb_upper

        if touch_low and not touch_high:
            side: Side | None = Side.BUY
        elif touch_high and not touch_low:
            side = Side.SELL
        else:
            side = Side.BUY if c.close <= snapshot.bb_mid else Side.SELL

        band_ok = touch_low if side is Side.BUY else touch_high
        rsi_ext_ok = (rsi <= 32.0) if side is Side.BUY else (rsi >= 68.0)
        reentry_ok = (
            (c.close > snapshot.bb_lower and c.close > c.open)
            if side is Side.BUY
            else (c.close < snapshot.bb_upper and c.close < c.open)
        )

        score = int(range_ok) + int(band_ok) + int(rsi_ext_ok) + int(reentry_ok)
        stage, active_side = _decide_stage(score, 4, 3, snapshot.is_closed, side)

        sl = c.close - atr * 1.3 if side is Side.BUY else c.close + atr * 1.3
        tp = snapshot.bb_mid if abs(snapshot.bb_mid - c.close) >= atr * 0.8 else (
            c.close + atr * 1.8 if side is Side.BUY else c.close - atr * 1.8
        )

        votes = (
            StrategyVote("range_adx_filter", StrategyRole.FILTER, side if range_ok else None, range_ok, int(range_ok), 1, f"ADX {adx:.1f} < 20 (rango)", short_label="Rango ADX"),
            StrategyVote("bollinger_touch", StrategyRole.SETUP, side if band_ok else None, band_ok, int(band_ok), 1, "Toque banda extrema Bollinger", short_label="Banda BB"),
            StrategyVote("rsi_extreme", StrategyRole.TRIGGER, side if rsi_ext_ok else None, rsi_ext_ok, int(rsi_ext_ok), 1, f"RSI extremo ({rsi:.1f})", short_label="RSI Extremo"),
            StrategyVote("band_reentry", StrategyRole.TRIGGER, side if reentry_ok else None, reentry_ok, int(reentry_ok), 1, "Cierre de regreso dentro de banda", short_label="Regreso BB"),
        )

        side_es = "rebote alcista" if side is Side.BUY else "giro bajista"
        if stage is SignalStage.CONFIRMED:
            mentor = f"Reversión en rango confirmada ({side_es}). Objetivo natural: banda media de Bollinger."
        elif not range_ok:
            mentor = f"Mercado NO está en rango (ADX {adx:.1f} ≥ 20): peligro de operar contra tendencia fuerte."
        elif not band_ok:
            mentor = "Mercado en rango listo; espera a que el precio toque la banda superior o inferior de Bollinger."
        elif not rsi_ext_ok:
            mentor = f"Toque a banda sin agotamiento suficiente (RSI {rsi:.1f}; busca ≤32 o ≥68)."
        elif not reentry_ok:
            mentor = "Precio extendido en extremo: espera cierre volviendo hacia dentro de la banda."
        else:
            mentor = f"Condiciones de rango listas para {side_es}: espera cierre de vela."

        return GroupEvaluation(
            group_id=self.group_id,
            stage=stage,
            side=active_side,
            confluences=score,
            max_confluences=4,
            stop_loss=sl,
            take_profit=tp,
            reason=", ".join(v.reason for v in votes if v.passed) or "esperando extremo de rango",
            mentor_message=mentor,
            volume_mode_note="Reversión a la media basada en Bollinger + RSI + ADX (apto Cripto y Forex).",
            votes=votes,
            overlays=overlays,
        )


class RupturaVolatilidadPlaybook:
    """4. Ruptura de Volatilidad (Squeeze): Bollinger dentro de Keltner -> ruptura con expansión."""

    group_id = "ruptura_volatilidad"
    required_indicators = frozenset({"bollinger", "keltner", "sma_200", "atr_14", "volume_20", "adx_14"})
    requires_real_volume = False

    def __init__(self) -> None:
        self._recent_squeeze_bars: int = 0

    def evaluate(self, snapshot: MarketSnapshot, regime: RegimeState) -> GroupEvaluation:
        overlays = (
            ChartOverlay("bb_upper", OverlayKind.SERIES, "Bollinger Sup", "#38bdf8"),
            ChartOverlay("bb_lower", OverlayKind.SERIES, "Bollinger Inf", "#38bdf8"),
            ChartOverlay("kc_upper", OverlayKind.SERIES, "Keltner Sup", "#f59e0b"),
            ChartOverlay("kc_lower", OverlayKind.SERIES, "Keltner Inf", "#f59e0b"),
            ChartOverlay("sma_200", OverlayKind.SERIES, "SMA 200", "#a855f7"),
        )
        if (
            snapshot.bb_upper is None
            or snapshot.bb_lower is None
            or snapshot.kc_upper is None
            or snapshot.kc_lower is None
            or snapshot.atr is None
        ):
            return GroupEvaluation(
                group_id=self.group_id,
                stage=SignalStage.NEUTRAL,
                side=None,
                confluences=0,
                max_confluences=4,
                stop_loss=None,
                take_profit=None,
                reason="calentando Bollinger y Keltner",
                mentor_message="Esperando velas para detectar compresión Bollinger/Keltner.",
                volume_mode_note="",
                votes=(),
                overlays=overlays,
            )

        is_sq_now = regime.is_squeeze
        if snapshot.is_closed:
            if is_sq_now:
                self._recent_squeeze_bars = 5
            elif self._recent_squeeze_bars > 0:
                self._recent_squeeze_bars -= 1

        squeeze_ok = is_sq_now or self._recent_squeeze_bars > 0
        c = snapshot.candle
        atr = snapshot.atr

        break_up = c.close > snapshot.bb_upper and c.close > snapshot.kc_upper
        break_dn = c.close < snapshot.bb_lower and c.close < snapshot.kc_lower
        if break_up:
            side = Side.BUY
        elif break_dn:
            side = Side.SELL
        else:
            side = Side.BUY if (snapshot.sma_200 is None or c.close >= snapshot.sma_200) else Side.SELL

        breakout_ok = break_up if side is Side.BUY else break_dn
        bias_ok = (
            (snapshot.sma_200 is None or (c.close >= snapshot.sma_200 if side is Side.BUY else c.close <= snapshot.sma_200))
            and (snapshot.mtf is None or not snapshot.mtf.ready or snapshot.mtf.direction is None or snapshot.mtf.direction is side)
        )

        if snapshot.has_real_volume:
            vol_r = snapshot.volume_ratio or 0.0
            expansion_ok = vol_r >= 1.5
            vol_note = f"Volumen real ruptura: {vol_r:.2f}× (req ≥ 1.5×)"
        else:
            range_r = snapshot.range_atr_ratio or 0.0
            expansion_ok = range_r >= 1.35
            vol_note = f"Forex (sin vol. real): expansión rango {range_r:.2f}× ATR (req ≥ 1.35×)"

        score = int(squeeze_ok) + int(bias_ok) + int(breakout_ok) + int(expansion_ok)
        stage, active_side = _decide_stage(score, 4, 3, snapshot.is_closed, side)

        sl = c.close - atr * 1.5 if side is Side.BUY else c.close + atr * 1.5
        tp = c.close + atr * 3.0 if side is Side.BUY else c.close - atr * 3.0

        votes = (
            StrategyVote("squeeze_compression", StrategyRole.FILTER, side if squeeze_ok else None, squeeze_ok, int(squeeze_ok), 1, "Compresión Bollinger en Keltner", short_label="Squeeze"),
            StrategyVote("macro_bias", StrategyRole.SETUP, side if bias_ok else None, bias_ok, int(bias_ok), 1, "Alineado con SMA 200 / MTF", short_label="Sesgo Macro"),
            StrategyVote("channel_breakout", StrategyRole.TRIGGER, side if breakout_ok else None, breakout_ok, int(breakout_ok), 1, "Cierre fuera de canal", short_label="Ruptura"),
            StrategyVote("expansion_confirm", StrategyRole.TRIGGER, side if expansion_ok else None, expansion_ok, int(expansion_ok), 1, vol_note, volume_mode_note=vol_note, short_label="Expansión"),
        )

        side_es = "alcista" if side is Side.BUY else "bajista"
        if stage is SignalStage.CONFIRMED:
            mentor = f"Ruptura de volatilidad {side_es} confirmada tras Squeeze.{_mtf_mentor_suffix(snapshot, side)}"
        elif not squeeze_ok:
            mentor = "Sin compresión reciente (Bollinger fuera de Keltner): espera una fase de acumulación."
        elif not breakout_ok:
            mentor = "Compresión activa (Squeeze): espera cierre claro fuera de las bandas antes de entrar."
        elif not expansion_ok:
            mentor = f"Ruptura débil sin fuerza ({vol_note}); riesgo alto de falsa ruptura."
        elif not bias_ok:
            mentor = "Ruptura en contra del sesgo SMA 200 / temporalidad superior: evita atraparte en contra-tendencia."
        else:
            mentor = f"Ruptura {side_es} formándose: espera cierre oficial de la vela."

        return GroupEvaluation(
            group_id=self.group_id,
            stage=stage,
            side=active_side,
            confluences=score,
            max_confluences=4,
            stop_loss=sl,
            take_profit=tp,
            reason=", ".join(v.reason for v in votes if v.passed) or "esperando compresión Squeeze",
            mentor_message=mentor,
            volume_mode_note=vol_note,
            votes=votes,
            overlays=overlays,
        )


class FlujoIntradiaVwapPlaybook:
    """5. Flujo Intradía (VWAP + Pivotes): exclusivo Cripto (volumen real obligatorio)."""

    group_id = "flujo_intradia_vwap"
    required_indicators = frozenset({"vwap", "ema_20", "atr_14", "volume_20", "adx_14", "swing_fib"})
    requires_real_volume = True

    def evaluate(self, snapshot: MarketSnapshot, regime: RegimeState) -> GroupEvaluation:
        overlays_list: list[ChartOverlay] = [
            ChartOverlay("vwap", OverlayKind.SERIES, "VWAP Diario", "#F472B6"),
            ChartOverlay("ema_20", OverlayKind.SERIES, "EMA 20", "#38BDF8"),
        ]
        if snapshot.last_pivot_high is not None:
            overlays_list.append(
                ChartOverlay(
                    "pivot_high",
                    OverlayKind.LEVEL,
                    "Resistencia",
                    "#CBD5E1",
                    value_low=snapshot.last_pivot_high,
                )
            )
        if snapshot.last_pivot_low is not None:
            overlays_list.append(
                ChartOverlay(
                    "pivot_low",
                    OverlayKind.LEVEL,
                    "Soporte",
                    "#CBD5E1",
                    value_low=snapshot.last_pivot_low,
                )
            )
        overlays = tuple(overlays_list)
        if not snapshot.has_real_volume:
            return GroupEvaluation(
                group_id=self.group_id,
                stage=SignalStage.NEUTRAL,
                side=None,
                confluences=0,
                max_confluences=4,
                stop_loss=None,
                take_profit=None,
                reason="bloqueado en Forex (sin volumen real)",
                mentor_message="Flujo Intradía VWAP requiere volumen real de exchange (solo Cripto Binance). Cambia a un grupo compatible con Forex.",
                volume_mode_note="No disponible en Forex (sin volumen real centralizado).",
                votes=(),
                overlays=overlays,
            )

        if snapshot.vwap is None or snapshot.ema_fast is None or snapshot.atr is None:
            return GroupEvaluation(
                group_id=self.group_id,
                stage=SignalStage.NEUTRAL,
                side=None,
                confluences=0,
                max_confluences=4,
                stop_loss=None,
                take_profit=None,
                reason="calentando VWAP",
                mentor_message="Calculando VWAP intradía (UTC) y EMA 20...",
                volume_mode_note="",
                votes=(),
                overlays=overlays,
            )

        c = snapshot.candle
        vwap = snapshot.vwap
        ef = snapshot.ema_fast
        atr = snapshot.atr
        vol_r = snapshot.volume_ratio or 0.0

        side = Side.BUY if c.close >= vwap else Side.SELL
        bias_ok = (c.close > vwap) if side is Side.BUY else (c.close < vwap)
        ema_ok = (c.close > ef and ef >= vwap) if side is Side.BUY else (c.close < ef and ef <= vwap)

        near_vwap = abs((c.low if side is Side.BUY else c.high) - vwap) <= atr * 0.65
        near_pivot = (
            (snapshot.last_pivot_low is not None and abs(c.low - snapshot.last_pivot_low) <= atr * 0.5)
            if side is Side.BUY
            else (snapshot.last_pivot_high is not None and abs(c.high - snapshot.last_pivot_high) <= atr * 0.5)
        )
        zone_ok = near_vwap or near_pivot
        vol_ok = vol_r >= 1.5

        score = int(bias_ok) + int(zone_ok) + int(ema_ok) + int(vol_ok)
        stage, active_side = _decide_stage(score, 4, 3, snapshot.is_closed, side)

        sl = c.close - atr * 1.4 if side is Side.BUY else c.close + atr * 1.4
        tp = c.close + atr * 2.8 if side is Side.BUY else c.close - atr * 2.8

        votes = (
            StrategyVote("vwap_bias", StrategyRole.FILTER, side if bias_ok else None, bias_ok, int(bias_ok), 1, "Sesgo respecto a VWAP diario", short_label="Sesgo VWAP"),
            StrategyVote("vwap_retest", StrategyRole.SETUP, side if zone_ok else None, zone_ok, int(zone_ok), 1, "Retesteo VWAP / pivote", short_label="Retesteo"),
            StrategyVote("ema20_align", StrategyRole.TRIGGER, side if ema_ok else None, ema_ok, int(ema_ok), 1, "Alineación EMA 20", short_label="EMA 20"),
            StrategyVote("real_volume", StrategyRole.TRIGGER, side if vol_ok else None, vol_ok, int(vol_ok), 1, f"Volumen real {vol_r:.2f}×", short_label="Vol. Real"),
        )

        side_es = "compra" if side is Side.BUY else "venta"
        if stage is SignalStage.CONFIRMED:
            mentor = f"Flujo intradía VWAP confirmado ({side_es}) con volumen real {vol_r:.2f}×.{_mtf_mentor_suffix(snapshot, side)}"
        elif not zone_ok:
            mentor = "Precio lejos del VWAP y pivotes: espera retesteo limpio para buen ratio riesgo/beneficio."
        elif not ema_ok:
            mentor = "Retesteo detectado, pero falta alineación con EMA 20."
        elif not vol_ok:
            mentor = f"Falta volumen real de confirmación ({vol_r:.2f}× vs 1.5× requerido)."
        else:
            mentor = f"Flujo VWAP alineado para {side_es}: espera el cierre de vela."

        return GroupEvaluation(
            group_id=self.group_id,
            stage=stage,
            side=active_side,
            confluences=score,
            max_confluences=4,
            stop_loss=sl,
            take_profit=tp,
            reason=", ".join(v.reason for v in votes if v.passed) or "esperando retesteo VWAP",
            mentor_message=mentor,
            volume_mode_note=f"Volumen real obligatorio Binance: {vol_r:.2f}× (req ≥ 1.5×)",
            votes=votes,
            overlays=overlays,
        )


ALL_PLAYBOOKS: dict[str, type[StrategyProtocol]] = {
    "impulso_rapido": ImpulsoRapidoPlaybook,
    "tendencia_institucional": TendenciaInstitucionalPlaybook,
    "cazador_rangos": CazadorRangosPlaybook,
    "ruptura_volatilidad": RupturaVolatilidadPlaybook,
    "flujo_intradia_vwap": FlujoIntradiaVwapPlaybook,
}


def get_playbook(group_id: str, params: EngineParams | None = None) -> StrategyProtocol:
    """Instancia el playbook correspondiente (con fallback seguro a impulso_rapido)."""
    if group_id == "impulso_rapido":
        return ImpulsoRapidoPlaybook(params=params)
    cls = ALL_PLAYBOOKS.get(group_id)
    if cls is None:
        return ImpulsoRapidoPlaybook(params=params)
    return cls()
