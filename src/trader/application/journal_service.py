"""Caso de uso del Diario de Trading: registro, cierre, auditoría, resumen diario y Anti-Tilt."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from trader.domain.events import AntiTiltAlert, TradeClosed, TradeLevelsUpdated, TradeRecorded
from trader.domain.journal.context import (
    build_historical_risk_hint,
    classify_market_session,
    compute_excursions,
    normalize_origin,
)
from trader.domain.journal.levels import (
    SlAdjustmentKind,
    audit_sl_adjustment,
    validate_sl_lock,
    validate_sl_tp,
)
from trader.domain.journal.metrics import (
    aggregate_error_counts,
    calculate_trade_outcome,
    compute_daily_review,
    evaluate_anti_tilt,
)
from trader.domain.journal.risk_advisor import HistoricalRiskHint
from trader.domain.models import DailyReview, MarketType, Side, TradeRecord
from trader.ports.storage import StorageRepository


class JournalService:
    """Orquesta operaciones del diario sobre StorageRepository sin acoplar SQLite ni Qt."""

    def __init__(
        self,
        repo: StorageRepository,
        publish: Callable[[object], None] | None = None,
        default_error_tags: Sequence[str] = (),
        anti_tilt_consecutive_losses: int = 3,
    ) -> None:
        self._repo = repo
        self._publish = publish or (lambda _evt: None)
        self._anti_tilt_limit = anti_tilt_consecutive_losses
        if default_error_tags:
            self._repo.ensure_error_tags(default_error_tags)

    def list_error_tags(self) -> list[str]:
        return self._repo.list_error_tags()

    def reset_gym_history(self) -> int:
        """Borra únicamente los trades practicados en Modo Gimnasio (origin='gym')."""
        return self._repo.delete_trades_by_origin("gym")

    def list_trades_by_origin(self, origin_filter: str) -> list[TradeRecord]:
        """Devuelve todas las operaciones históricas de un carril (ej. todas las prácticas 'gym')."""
        target = normalize_origin(origin_filter)
        all_rows = self._repo.list_trades_range(date(2000, 1, 1), date(2100, 1, 1))
        return [t for t in all_rows if normalize_origin(t.origin) == target]

    def list_day_trades(self, day: date, *, origin_filter: str | None = None) -> list[TradeRecord]:
        if origin_filter and normalize_origin(origin_filter) == "gym":
            # En Gimnasio las velas replayed tienen fecha histórica: mostrar todas las prácticas
            return self.list_trades_by_origin("gym")
        trades = self._repo.list_trades_by_day(day)
        if not origin_filter:
            return trades
        if origin_filter == "all":
            seen = {t.trade_id for t in trades}
            extra_gym = [t for t in self.list_trades_by_origin("gym") if t.trade_id not in seen]
            return sorted([*trades, *extra_gym], key=lambda t: t.opened_at)
        target = normalize_origin(origin_filter)
        return [t for t in trades if normalize_origin(t.origin) == target]

    def list_trades_range(
        self,
        start_day: date,
        end_day: date,
        *,
        origin_filter: str | None = None,
    ) -> list[TradeRecord]:
        trades = self._repo.list_trades_range(start_day, end_day)
        if not origin_filter or origin_filter == "all":
            return trades
        target = normalize_origin(origin_filter)
        return [t for t in trades if normalize_origin(t.origin) == target]

    def historical_risk_hint_for(
        self,
        *,
        symbol: str,
        timeframe: str,
        strategy_group_id: str,
        min_samples: int = 20,
    ) -> HistoricalRiskHint | None:
        """Consulta estadísticas MAE/MFE validadas (Auto-Estudio primero, luego historial real)."""
        insights = self._repo.list_learned_insights(
            symbol=symbol,
            timeframe=timeframe,
            strategy_group_id=strategy_group_id,
            verdict="VALIDADO",
        )
        global_ins = next(
            (i for i in insights if i.session == "ALL" and i.regime == "ALL"),
            insights[0] if insights else None,
        )
        if global_ins is not None and (global_ins.study_trades + global_ins.oos_trades) >= min_samples:
            total = global_ins.study_trades + global_ins.oos_trades
            note = (
                f"Respaldado por Auto-Estudio ({total} trades, OOS {global_ins.expectancy_r_oos:+.2f}R): "
                f"75% de ganadoras retrocedió hasta {global_ins.mae_p75_atr:.2f}× ATR "
                f"y alcanzó {global_ins.mfe_p65_atr:.2f}× ATR."
            )
            return HistoricalRiskHint(
                sl_atr_mult=global_ins.recommended_sl_atr,
                rr_reward=global_ins.recommended_rr,
                sample_size=total,
                note=note,
            )

        closed = self._repo.list_closed_trades_for_stats(
            symbol=symbol,
            timeframe=timeframe,
            strategy_group_id=strategy_group_id,
            origins=("manual", "signal", "hotkey", "paper", "paper_signal", "paper_manual"),
        )
        winners = [
            t
            for t in closed
            if (t.r_multiple or 0.0) > 0.0
            and t.mae_atr is not None
            and t.mfe_atr is not None
        ]
        return build_historical_risk_hint(
            winner_mae_atrs=[float(t.mae_atr) for t in winners if t.mae_atr is not None],
            winner_mfe_atrs=[float(t.mfe_atr) for t in winners if t.mfe_atr is not None],
            total_samples=len(closed),
            min_samples=min_samples,
            source_label="manual/paper",
        )

    def open_trade(
        self,
        *,
        market: MarketType,
        symbol: str,
        timeframe: str,
        side: Side,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        origin: str = "manual",
        opened_at: datetime | None = None,
        before_screenshot: Path | None = None,
        indicators_snapshot: dict[str, float] | None = None,
        strategy_group_id: str = "",
        regime: str = "",
        adx: float | None = None,
        atr_pct: float | None = None,
        mtf_trend: str = "",
        mtf_aligned: bool | None = None,
        has_real_volume: bool | None = None,
        notes: str = "",
    ) -> TradeRecord:
        ts_open = opened_at or datetime.now(tz=UTC)
        ind = dict(indicators_snapshot or {})
        resolved_adx = adx if adx is not None else (float(ind["adx"]) if "adx" in ind else None)
        atr_val = float(ind.get("atr", 0.0))
        resolved_atr_pct = (
            atr_pct
            if atr_pct is not None
            else ((atr_val / entry_price) * 100.0 if (entry_price > 0.0 and atr_val > 0.0) else None)
        )
        trade = TradeRecord(
            trade_id=uuid4().hex[:12],
            market=market,
            symbol=symbol.upper(),
            timeframe=timeframe,
            side=side,
            origin=origin,
            opened_at=ts_open,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            notes=notes,
            before_screenshot=before_screenshot,
            indicators_snapshot=ind,
            strategy_group_id=strategy_group_id,
            regime=regime,
            adx=resolved_adx,
            atr_pct=resolved_atr_pct,
            mtf_trend=mtf_trend,
            mtf_aligned=mtf_aligned,
            session=classify_market_session(ts_open),
            hour_utc=ts_open.astimezone(UTC).hour if ts_open.tzinfo is not None else ts_open.hour,
            has_real_volume=(market is MarketType.CRYPTO) if has_real_volume is None else bool(has_real_volume),
        )
        self._repo.save_trade(trade)
        self._publish(TradeRecorded(trade=trade))
        return trade

    def close_trade(
        self,
        trade_id: str,
        *,
        exit_price: float,
        risk_amount: float = 100.0,
        closed_at: datetime | None = None,
        after_screenshot: Path | None = None,
        worst_price: float | None = None,
        best_price: float | None = None,
        atr: float | None = None,
        mae_atr: float | None = None,
        mfe_atr: float | None = None,
        mae_r: float | None = None,
        mfe_r: float | None = None,
        fee_bps_per_side: float = 0.0,
        spread_bps: float = 0.0,
        extra_note: str = "",
    ) -> TradeRecord:
        existing = self._repo.get_trade(trade_id)
        if existing is None:
            raise KeyError(f"Operación no encontrada: {trade_id}")
        orig_sl = float(existing.indicators_snapshot.get("original_sl", existing.stop_loss))
        pnl, r_mult = calculate_trade_outcome(
            side=existing.side,
            entry_price=existing.entry_price,
            stop_loss=existing.stop_loss,
            exit_price=exit_price,
            risk_amount=risk_amount,
            fee_bps_per_side=fee_bps_per_side,
            spread_bps=spread_bps,
            original_stop_loss=orig_sl,
        )
        if mae_r is None or mfe_r is None:
            w_p = exit_price if worst_price is None else worst_price
            b_p = exit_price if best_price is None else best_price
            if existing.side is Side.BUY:
                w_p = min(w_p, existing.entry_price, exit_price)
                b_p = max(b_p, existing.entry_price, exit_price)
            else:
                w_p = max(w_p, existing.entry_price, exit_price)
                b_p = min(b_p, existing.entry_price, exit_price)
            atr_used = (
                atr
                if atr is not None and atr > 0.0
                else float(existing.indicators_snapshot.get("atr", 0.0))
            )
            exc = compute_excursions(
                side=existing.side,
                entry_price=existing.entry_price,
                stop_loss=orig_sl,
                worst_price=w_p,
                best_price=b_p,
                atr=atr_used,
            )
            mae_atr = exc.mae_atr if mae_atr is None else mae_atr
            mfe_atr = exc.mfe_atr if mfe_atr is None else mfe_atr
            mae_r = exc.mae_r if mae_r is None else mae_r
            mfe_r = exc.mfe_r if mfe_r is None else mfe_r

        merged_notes = existing.notes
        if extra_note.strip() and extra_note.strip() not in merged_notes:
            merged_notes = f"{merged_notes}\n{extra_note.strip()}".strip()

        est_fee_usd = 0.0
        if fee_bps_per_side > 0.0 or spread_bps > 0.0:
            from trader.domain.journal.metrics import compute_friction_r

            _fp, fr_r = compute_friction_r(
                existing.entry_price,
                orig_sl,
                fee_bps_per_side=fee_bps_per_side,
                spread_bps=spread_bps,
            )
            est_fee_usd = round(max(0.0, fr_r * float(risk_amount)), 6)

        updated = replace(
            existing,
            closed_at=closed_at or datetime.now(tz=UTC),
            exit_price=exit_price,
            pnl=pnl,
            r_multiple=r_mult,
            notes=merged_notes,
            after_screenshot=after_screenshot or existing.after_screenshot,
            mae_atr=mae_atr,
            mfe_atr=mfe_atr,
            mae_r=mae_r,
            mfe_r=mfe_r,
            estimated_fee_usd=est_fee_usd,
        )
        self._repo.save_trade(updated)
        self._publish(TradeClosed(trade=updated))
        if normalize_origin(updated.origin) not in ("gym", "self_study", "backtest"):
            self._emit_anti_tilt_if_needed(updated.opened_at.date())
        return updated

    def update_trade_levels(
        self,
        trade_id: str,
        *,
        stop_loss: float,
        take_profit: float,
        lock_sl_widening: bool = False,
        extra_note: str = "",
    ) -> tuple[TradeRecord, str]:
        """Actualiza SL y TP de una operación abierta con validación, candado y auditoría."""
        existing = self._repo.get_trade(trade_id)
        if existing is None:
            raise KeyError(f"Operación no encontrada: {trade_id}")
        val = validate_sl_tp(
            existing.side,
            existing.entry_price,
            stop_loss,
            take_profit,
            allow_breakeven_or_profit_sl=True,
        )
        if not val.valid:
            raise ValueError(val.reason)

        ind = dict(existing.indicators_snapshot)
        original_sl = float(ind.get("original_sl", existing.stop_loss))
        ind.setdefault("original_sl", original_sl)

        lock_val = validate_sl_lock(
            existing.side,
            existing.entry_price,
            original_sl,
            stop_loss,
            current_sl=existing.stop_loss,
            lock_sl_widening=lock_sl_widening,
        )
        if not lock_val.valid:
            raise ValueError(lock_val.reason)

        audit = audit_sl_adjustment(
            existing.side,
            existing.entry_price,
            original_sl,
            stop_loss,
            current_sl=existing.stop_loss,
        )
        tags = list(existing.error_tags)
        notes = existing.notes.strip()
        if audit.kind is SlAdjustmentKind.WIDENED and audit.suggest_error_tag:
            if audit.suggest_error_tag not in tags:
                tags.append(audit.suggest_error_tag)
            if audit.note and audit.note not in notes:
                notes = f"{notes}\n{audit.note}".strip()
        elif audit.kind in (SlAdjustmentKind.PROTECTED, SlAdjustmentKind.BREAKEVEN):
            if audit.note and audit.note not in notes:
                notes = f"{notes}\n{audit.note}".strip()
        if extra_note.strip() and extra_note.strip() not in notes:
            notes = f"{notes}\n{extra_note.strip()}".strip()

        updated = replace(
            existing,
            stop_loss=stop_loss,
            take_profit=take_profit,
            error_tags=tuple(tags),
            notes=notes,
            indicators_snapshot=ind,
        )
        self._repo.save_trade(updated)
        self._publish(
            TradeLevelsUpdated(
                trade=updated,
                audit_kind=audit.kind.value,
                audit_note=audit.note,
            )
        )
        return updated, audit.note

    def attach_after_screenshot(self, trade_id: str, after_screenshot: Path) -> TradeRecord | None:
        """Asocia la captura 'Después' a una operación ya cerrada (sin bloquear el hilo datos)."""
        existing = self._repo.get_trade(trade_id)
        if existing is None:
            return None
        updated = replace(existing, after_screenshot=after_screenshot)
        self._repo.save_trade(updated)
        return updated

    def audit_trade(
        self,
        trade_id: str,
        *,
        execution_score: int | None,
        error_tags: Sequence[str],
        notes: str,
    ) -> TradeRecord:
        existing = self._repo.get_trade(trade_id)
        if existing is None:
            raise KeyError(f"Operación no encontrada: {trade_id}")
        if execution_score is not None and not (1 <= execution_score <= 5):
            raise ValueError("execution_score debe estar entre 1 y 5.")
        cleaned_tags = tuple(dict.fromkeys(t.strip() for t in error_tags if t.strip()))
        updated = replace(
            existing,
            execution_score=execution_score,
            error_tags=cleaned_tags,
            notes=notes.strip(),
        )
        self._repo.save_trade(updated)
        self._emit_anti_tilt_if_needed(updated.opened_at.date())
        return updated

    def check_anti_tilt(self, day: date) -> AntiTiltAlert | None:
        trades = [
            t
            for t in self._repo.list_trades_by_day(day)
            if normalize_origin(t.origin) not in ("gym", "self_study", "backtest")
        ]
        return evaluate_anti_tilt(
            trades,
            consecutive_losses_limit=self._anti_tilt_limit,
        )

    def _emit_anti_tilt_if_needed(self, day: date) -> None:
        alert = self.check_anti_tilt(day)
        if alert is not None:
            self._publish(alert)

    def evaluate_day(
        self,
        day: date,
        *,
        reflection: str | None = None,
        improvement_action: str | None = None,
        origin_filter: str | None = None,
    ) -> DailyReview:
        if origin_filter and normalize_origin(origin_filter) == "gym":
            trades = self.list_trades_by_origin("gym")
        else:
            all_trades = self._repo.list_trades_by_day(day)
            if origin_filter and origin_filter != "all":
                target = normalize_origin(origin_filter)
                trades = [t for t in all_trades if normalize_origin(t.origin) == target]
            else:
                # Nunca contaminar la evaluación diaria en vivo con prácticas de Gimnasio o Auto-Estudio
                trades = [
                    t
                    for t in all_trades
                    if normalize_origin(t.origin) not in ("gym", "self_study", "backtest")
                ]
        existing = self._repo.get_daily_review(day)
        final_reflection = (
            reflection
            if reflection is not None
            else (existing.reflection if existing is not None else "")
        )
        final_action = (
            improvement_action
            if improvement_action is not None
            else (existing.improvement_action if existing is not None else "")
        )
        review = compute_daily_review(
            review_date=day,
            trades=trades,
            reflection=final_reflection,
            improvement_action=final_action,
        )
        if not origin_filter or origin_filter == "all":
            self._repo.save_daily_review(review)
        return review

    def weekly_error_ranking(
        self,
        end_day: date,
        *,
        origin_filter: str | None = None,
    ) -> tuple[tuple[str, int], ...]:
        if origin_filter and normalize_origin(origin_filter) == "gym":
            return aggregate_error_counts(self.list_trades_by_origin("gym"))
        start_day = end_day - timedelta(days=6)
        trades = self.list_trades_range(start_day, end_day, origin_filter=origin_filter)
        if not origin_filter or origin_filter == "all":
            trades = [
                t
                for t in trades
                if normalize_origin(t.origin) not in ("gym", "self_study", "backtest")
            ]
        return aggregate_error_counts(trades)
