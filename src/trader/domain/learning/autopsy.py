"""Autopsia determinística de operaciones cerradas usando contexto y excursiones MAE/MFE."""

from __future__ import annotations

from datetime import UTC, datetime

from trader.domain.learning.models import TradeAutopsy
from trader.domain.models import TradeRecord

_TREND_GROUPS = frozenset({"impulso_rapido", "tendencia_institucional", "flujo_intradia_vwap"})
_RANGE_GROUPS = frozenset({"cazador_rangos"})


def diagnose_trade(
    trade: TradeRecord,
    *,
    session_expectancy_r: float | None = None,
    session_samples: int = 0,
    now: datetime | None = None,
) -> TradeAutopsy:
    """Clasifica la causa estructural más probable de un trade cerrado (100% puro y auditable)."""
    ts = now or trade.closed_at or datetime.now(tz=UTC)
    r_val = float(trade.r_multiple) if trade.r_multiple is not None else 0.0
    mae_r = float(trade.mae_r) if trade.mae_r is not None else 0.0
    mfe_r = float(trade.mfe_r) if trade.mfe_r is not None else 0.0
    mae_atr = float(trade.mae_atr) if trade.mae_atr is not None else 0.0
    mfe_atr = float(trade.mfe_atr) if trade.mfe_atr is not None else 0.0
    atr = float(trade.indicators_snapshot.get("atr", 0.0))
    sl_dist = abs(trade.entry_price - trade.stop_loss)
    sl_atr_ratio = (sl_dist / atr) if atr > 0.0 else 0.0
    adx = float(trade.adx) if trade.adx is not None else float(trade.indicators_snapshot.get("adx", 0.0))
    regime = (trade.regime or "").strip().lower()
    gid = (trade.strategy_group_id or "").strip().lower()

    metrics: dict[str, float] = {
        "r_multiple": round(r_val, 3),
        "mae_r": round(mae_r, 3),
        "mfe_r": round(mfe_r, 3),
        "mae_atr": round(mae_atr, 3),
        "mfe_atr": round(mfe_atr, 3),
        "sl_atr_ratio": round(sl_atr_ratio, 3),
        "adx": round(adx, 2),
    }

    # 1) Operación ganadora o breakeven -> plan cumplido
    if r_val > 0.0:
        return TradeAutopsy(
            trade_id=trade.trade_id,
            symbol=trade.symbol,
            timeframe=trade.timeframe,
            strategy_group_id=trade.strategy_group_id,
            origin=trade.origin,
            cause_code="GANANCIA_PLAN",
            summary=(
                f"Operación cerrada en positivo ({r_val:+.2f}R) con MFE {mfe_r:.2f}R "
                f"y MAE {mae_r:.2f}R."
            ),
            severity="info",
            metrics=metrics,
            created_at=ts,
        )

    # 2) Pérdida por barrida de mecha (SL ajustado respecto al ATR o hubo impulso favorable / rebote)
    tight_sl = atr > 0.0 and 0.0 < sl_atr_ratio < 1.15
    had_favorable_move = mfe_r >= 0.45 or mfe_atr >= 0.65
    if (tight_sl and (mae_atr >= sl_atr_ratio * 0.9 or had_favorable_move)) or (
        sl_atr_ratio > 0.0 and sl_atr_ratio <= 0.85
    ):
        return TradeAutopsy(
            trade_id=trade.trade_id,
            symbol=trade.symbol,
            timeframe=trade.timeframe,
            strategy_group_id=trade.strategy_group_id,
            origin=trade.origin,
            cause_code="BARRIDA_MECHA",
            summary=(
                f"SL muy ajustado ({sl_atr_ratio:.2f}× ATR) frente al ruido; "
                f"el precio llegó a moverse {mfe_r:.2f}R a favor antes de barrer el SL."
            ),
            severity="high",
            metrics=metrics,
            created_at=ts,
        )

    # 3) Entrada en contra de la temporalidad mayor (MTF)
    if trade.mtf_aligned is False:
        return TradeAutopsy(
            trade_id=trade.trade_id,
            symbol=trade.symbol,
            timeframe=trade.timeframe,
            strategy_group_id=trade.strategy_group_id,
            origin=trade.origin,
            cause_code="CONTRA_MTF",
            summary=(
                f"Entrada en contra de la tendencia mayor ({trade.mtf_trend or 'MTF'}) "
                f"que terminó en {r_val:+.2f}R."
            ),
            severity="high",
            metrics=metrics,
            created_at=ts,
        )

    # 4) Régimen incompatible con el Playbook
    if (gid in _TREND_GROUPS and regime == "ranging") or (
        gid in _RANGE_GROUPS and (regime == "trending" or adx >= 25.0)
    ):
        return TradeAutopsy(
            trade_id=trade.trade_id,
            symbol=trade.symbol,
            timeframe=trade.timeframe,
            strategy_group_id=trade.strategy_group_id,
            origin=trade.origin,
            cause_code="REGIMEN_INADECUADO",
            summary=(
                f"Playbook '{trade.strategy_group_id or 'base'}' operado en régimen "
                f"{regime.upper() or 'DESCONOCIDO'} (ADX {adx:.1f})."
            ),
            severity="high",
            metrics=metrics,
            created_at=ts,
        )

    # 5) Sesión horaria con historial negativo validado
    if (
        session_expectancy_r is not None
        and session_samples >= 10
        and session_expectancy_r < -0.10
    ):
        return TradeAutopsy(
            trade_id=trade.trade_id,
            symbol=trade.symbol,
            timeframe=trade.timeframe,
            strategy_group_id=trade.strategy_group_id,
            origin=trade.origin,
            cause_code="SESION_DEBIL",
            summary=(
                f"Pérdida ({r_val:+.2f}R) durante sesión {trade.session or 'N/D'} "
                f"con expectativa histórica débil ({session_expectancy_r:+.2f}R en {session_samples} ops)."
            ),
            severity="warn",
            metrics=metrics,
            created_at=ts,
        )

    # 6) Falsa ruptura (nunca tomó impulso real a favor: MFE < 0.25R)
    if mfe_r < 0.25:
        return TradeAutopsy(
            trade_id=trade.trade_id,
            symbol=trade.symbol,
            timeframe=trade.timeframe,
            strategy_group_id=trade.strategy_group_id,
            origin=trade.origin,
            cause_code="FALSA_RUPTURA",
            summary=(
                f"El precio nunca desarrolló impulso a favor (MFE {mfe_r:.2f}R < 0.25R) "
                f"y revirtió directo hacia el SL ({r_val:+.2f}R)."
            ),
            severity="warn",
            metrics=metrics,
            created_at=ts,
        )

    # 7) Pérdida normal dentro de la varianza estadística del plan
    return TradeAutopsy(
        trade_id=trade.trade_id,
        symbol=trade.symbol,
        timeframe=trade.timeframe,
        strategy_group_id=trade.strategy_group_id,
        origin=trade.origin,
        cause_code="PERDIDA_NORMAL",
        summary=(
            f"Pérdida dentro de la varianza normal del plan ({r_val:+.2f}R; "
            f"MFE {mfe_r:.2f}R, MAE {mae_r:.2f}R)."
        ),
        severity="info",
        metrics=metrics,
        created_at=ts,
    )
