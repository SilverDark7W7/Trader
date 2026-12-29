"""Recomendador contextual puro de SL/TP y R:R + evaluador de cautelas suaves.

Diseñado para evaluarse bajo demanda (0 costo en el hot path por tick) y con el
contrato `HistoricalRiskHint` listo para enchufar MAE/MFE real en la Fase 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from trader.domain.journal.levels import compute_sl_from_atr, compute_tp_from_rr
from trader.domain.models import Side

_LOW_TFS: frozenset[str] = frozenset({"1m", "2m", "3m"})
_INTRADAY_FAST_TFS: frozenset[str] = frozenset({"1m", "2m", "3m", "5m"})
_SLOW_GROUPS: frozenset[str] = frozenset({"tendencia_institucional", "ruptura_volatilidad"})
_INTRADAY_GROUPS: frozenset[str] = frozenset({"flujo_intradia_vwap", "impulso_rapido"})


@dataclass(frozen=True, slots=True)
class HistoricalRiskHint:
    """Contrato extensible para estadísticas históricas MAE/MFE (Fase 3)."""

    sl_atr_mult: float
    rr_reward: float
    sample_size: int
    note: str = ""


@dataclass(frozen=True, slots=True)
class RiskContext:
    """Contexto de mercado ya disponible en el snapshot para evaluar SL/TP bajo demanda."""

    regime: str = "unknown"
    mtf_trend: str = "neutral"
    relative_volume: float = 1.0
    has_real_volume: bool = True
    strategy_group_id: str = "impulso_rapido"
    timeframe: str = "5m"
    atr_pct: float = 0.0
    historical_hint: HistoricalRiskHint | None = None


@dataclass(frozen=True, slots=True)
class RiskRecommendation:
    """Sugerencia explicable de SL/TP y R:R (contextual hoy; MAE/MFE en Fase 3)."""

    sl_atr_mult: float
    rr_risk: float
    rr_reward: float
    sl_price: float
    tp_price: float
    badge: str
    reason: str
    source: str = "contextual"


@dataclass(frozen=True, slots=True)
class RiskWarning:
    """Aviso suave no bloqueante sobre los niveles que está eligiendo el usuario."""

    code: str
    severity: Literal["info", "caution"]
    message: str


def _mtf_alignment(side: Side, mtf_trend: str) -> bool | None:
    norm = mtf_trend.strip().lower()
    if norm in ("alcista", "bullish", "up", "buy"):
        return side is Side.BUY
    if norm in ("bajista", "bearish", "down", "sell"):
        return side is Side.SELL
    return None


def _format_rr_badge(sl_atr_mult: float, rr_risk: float, rr_reward: float) -> str:
    return f"Sugerido ahora: SL {sl_atr_mult:g}× ATR · R:R {rr_risk:g}:{rr_reward:g}"


def recommend_trade_levels(
    *,
    side: Side,
    entry_price: float,
    atr: float,
    atr_pct: float = 0.0,
    regime: str = "unknown",
    mtf_trend: str = "neutral",
    relative_volume: float = 1.0,
    has_real_volume: bool = True,
    strategy_group_id: str = "impulso_rapido",
    timeframe: str = "5m",
    historical_hint: HistoricalRiskHint | None = None,
) -> RiskRecommendation:
    """Sugiere SL/TP y R:R según régimen, MTF, volumen/ATR y grupo activo."""
    safe_entry = max(1e-9, float(entry_price))
    safe_atr = max(0.0, float(atr))
    computed_atr_pct = (
        float(atr_pct)
        if atr_pct > 0.0
        else ((safe_atr / safe_entry) * 100.0 if safe_atr > 0.0 else 0.0)
    )
    reg = regime.strip().lower()
    tf = timeframe.strip().lower()
    gid = strategy_group_id.strip().lower()
    aligned = _mtf_alignment(side, mtf_trend)
    vol_desc = (
        f"volumen real ({relative_volume:.1f}×)"
        if has_real_volume
        else f"expansión relativa al ATR ({relative_volume:.1f}×, Forex)"
    )

    # Gancho Fase 3: si ya existen estadísticas históricas MAE/MFE suficientes, priorizarlas
    if historical_hint is not None and historical_hint.sample_size >= 15:
        sl_mult = max(0.5, min(3.0, float(historical_hint.sl_atr_mult)))
        rr_out = max(0.5, min(5.0, float(historical_hint.rr_reward)))
        sl_p = compute_sl_from_atr(side, safe_entry, safe_atr, sl_mult)
        tp_p = compute_tp_from_rr(side, safe_entry, sl_p, 1.0, rr_out)
        note = historical_hint.note or (
            f"Basado en MAE/MFE histórico ({historical_hint.sample_size} operaciones cerradas)."
        )
        return RiskRecommendation(
            sl_atr_mult=sl_mult,
            rr_risk=1.0,
            rr_reward=rr_out,
            sl_price=sl_p,
            tp_price=tp_p,
            badge=_format_rr_badge(sl_mult, 1.0, rr_out),
            reason=note,
            source="mae_mfe",
        )

    # Fallback seguro si todavía no hay ATR calculado
    if safe_atr <= 0.0:
        sl_mult = 1.5
        rr_out = 1.5 if (reg == "ranging" or aligned is False or tf in _INTRADAY_FAST_TFS) else 2.0
        sl_p = compute_sl_from_atr(side, safe_entry, 0.0, sl_mult)
        tp_p = compute_tp_from_rr(side, safe_entry, sl_p, 1.0, rr_out)
        return RiskRecommendation(
            sl_atr_mult=sl_mult,
            rr_risk=1.0,
            rr_reward=rr_out,
            sl_price=sl_p,
            tp_price=tp_p,
            badge=f"Sugerido ahora: SL 0.5% · R:R 1:{rr_out:g}",
            reason="ATR aún en calentamiento; se usa margen base 0.5% conservador hasta recibir más velas.",
            source="contextual",
        )

    # 1) Régimen VOLATILE o ATR% elevado
    high_vol_threshold = 1.2 if has_real_volume else 0.50
    if reg == "volatile" or computed_atr_pct >= high_vol_threshold:
        sl_mult = 2.0 if (computed_atr_pct >= high_vol_threshold * 1.6) else 1.8
        rr_out = 1.5
        reason = (
            f"Volatilidad elevada (ATR {computed_atr_pct:.2f}%): exige más espacio de SL "
            f"para evitar barridas por mecha y objetivo moderado 1:1.5 ({vol_desc})."
        )
    # 2) RANGING o en contra de la temporalidad mayor (MTF)
    elif reg == "ranging" or aligned is False:
        if gid == "cazador_rangos" and reg == "ranging" and computed_atr_pct < (0.35 if has_real_volume else 0.12):
            sl_mult = 1.0
            rr_out = 1.0
            reason = (
                "Rango estrecho con Cazador de Rangos: conviene SL ceñido (1× ATR) y "
                "tomar beneficio rápido en la media (1:1)."
            )
        else:
            sl_mult = 1.0 if reg == "ranging" else 1.2
            rr_out = 1.5
            why_ctx = "mercado lateral (RANGO)" if reg == "ranging" else "operación en contra del MTF superior"
            reason = (
                f"Contexto de {why_ctx}: objetivos muy largos suelen devolverse antes de llegar; "
                f"mejor SL {sl_mult:g}× ATR y R:R 1:1.5."
            )
    # 3) TENDENCIA + MTF a favor + buen volumen/expansión
    elif reg == "trending" and aligned is True and relative_volume >= 1.2:
        sl_mult = 1.5
        if gid == "tendencia_institucional":
            rr_out = 2.5
            reason = (
                f"Tendencia alineada con MTF y {vol_desc}: Tendencia Institucional "
                "respalda dejar correr hasta 1:2.5 con SL normal de 1.5× ATR."
            )
        elif gid in _INTRADAY_GROUPS and tf in _INTRADAY_FAST_TFS:
            rr_out = 2.0
            reason = (
                f"Tendencia a favor del MTF con {vol_desc} en {tf}: impulso sólido para "
                "objetivo intradía realista de 1:2 con margen contra mechas."
            )
        else:
            rr_out = 2.0
            reason = (
                f"Tendencia + MTF a favor y {vol_desc}: el impulso respalda buscar 1:2 "
                "con SL estándar de 1.5× ATR."
            )
    # 4) Compresión SQUEEZE
    elif reg == "squeeze":
        sl_mult = 1.5
        rr_out = 2.0 if aligned is not False else 1.5
        reason = (
            f"Compresión (Squeeze) evaluada con {vol_desc}: margen de 1.5× ATR detrás del rango "
            f"y objetivo {1:g}:{rr_out:g} al romper volatilidad."
        )
    # 5) Intradía rápido (1m–5m) sin tendencia fuerte confirmada
    elif gid in _INTRADAY_GROUPS and tf in _INTRADAY_FAST_TFS:
        sl_mult = 1.5
        rr_out = 1.5 if (relative_volume < 1.2 or tf in _LOW_TFS) else 2.0
        reason = (
            f"Operativa intradía en {tf} evaluada con {vol_desc}: objetivo realista 1:{rr_out:g} "
            "para no depender de recorridos extremos."
        )
    # 6) Caso equilibrado estándar
    else:
        sl_mult = 1.5
        rr_out = 2.0
        reason = (
            f"Balance estándar ({vol_desc}): SL a 1.5× ATR contra ruido normal "
            "y objetivo 1:2 para mantener esperanza positiva."
        )

    sl_p = compute_sl_from_atr(side, safe_entry, safe_atr, sl_mult)
    tp_p = compute_tp_from_rr(side, safe_entry, sl_p, 1.0, rr_out)
    return RiskRecommendation(
        sl_atr_mult=sl_mult,
        rr_risk=1.0,
        rr_reward=rr_out,
        sl_price=sl_p,
        tp_price=tp_p,
        badge=_format_rr_badge(sl_mult, 1.0, rr_out),
        reason=reason,
        source="contextual",
    )


def evaluate_trade_levels_warnings(
    *,
    side: Side,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    atr: float,
    regime: str = "unknown",
    mtf_trend: str = "neutral",
    strategy_group_id: str = "impulso_rapido",
    timeframe: str = "5m",
    is_open_trade: bool = False,
) -> tuple[RiskWarning, ...]:
    """Evalúa avisos suaves no bloqueantes para ayudar al usuario a decidir mejor."""
    if entry_price <= 0.0 or stop_loss <= 0.0 or take_profit <= 0.0:
        return ()

    sl_dist = abs(entry_price - stop_loss)
    tp_dist = abs(take_profit - entry_price)
    rr = (tp_dist / sl_dist) if sl_dist > 0.0 else 0.0
    reg = regime.strip().lower()
    tf = timeframe.strip().lower()
    gid = strategy_group_id.strip().lower()
    aligned = _mtf_alignment(side, mtf_trend)

    is_be_or_profit_sl = is_open_trade and (
        (side is Side.BUY and stop_loss >= entry_price)
        or (side is Side.SELL and stop_loss <= entry_price)
    )

    warnings: list[RiskWarning] = []

    # 1) SL demasiado ajustado (< 0.75× ATR) — omitir si el usuario ya protegió en Breakeven
    if not is_be_or_profit_sl and atr > 0.0 and sl_dist < 0.75 * atr:
        warnings.append(
            RiskWarning(
                code="tight_sl",
                severity="caution",
                message=(
                    f"SL muy ajustado ({sl_dist / atr:.2f}× ATR) para el ATR actual: "
                    "alto riesgo de salida por ruido o mechas."
                ),
            )
        )

    # 2) TP demasiado ambicioso para el contexto (R:R >= 2.5 en RANGO o contra MTF)
    if sl_dist > 0.0 and rr >= 2.5 and (reg == "ranging" or aligned is False):
        warnings.append(
            RiskWarning(
                code="ambitious_tp",
                severity="caution",
                message=(
                    f"Objetivo ambicioso (1:{rr:.1f}) para el régimen/MTF actual; "
                    "considera 1:1.5 o asegurar parciales antes."
                ),
            )
        )

    # 3) Relación invertida (beneficio < riesgo, ej. 1:0.5)
    if not is_be_or_profit_sl and sl_dist > 0.0 and rr < 1.0:
        warnings.append(
            RiskWarning(
                code="inverted_rr",
                severity="info",
                message=(
                    f"El riesgo supera al beneficio (1:{rr:.2f}): necesitas una tasa de acierto "
                    "alta para mantener esperanza positiva."
                ),
            )
        )

    # 4) Temporalidad muy baja (1m–3m) con SL amplio o estrategia lenta
    if tf in _LOW_TFS and (
        gid in _SLOW_GROUPS or (atr > 0.0 and not is_be_or_profit_sl and sl_dist > 2.5 * atr)
    ):
        warnings.append(
            RiskWarning(
                code="low_tf_noise",
                severity="info",
                message=(
                    f"Temporalidad muy baja ({tf}): el ruido y spread reducen la eficacia "
                    "de stops muy amplios o estrategias de estructura lenta."
                ),
            )
        )

    return tuple(warnings)
