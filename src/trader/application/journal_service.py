"""Caso de uso del Diario de Trading: registro, cierre, auditoría, resumen diario y Anti-Tilt."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from trader.domain.events import AntiTiltAlert, TradeClosed, TradeLevelsUpdated, TradeRecorded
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

    def list_day_trades(self, day: date) -> list[TradeRecord]:
        return self._repo.list_trades_by_day(day)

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
    ) -> TradeRecord:
        trade = TradeRecord(
            trade_id=uuid4().hex[:12],
            market=market,
            symbol=symbol.upper(),
            timeframe=timeframe,
            side=side,
            origin=origin,
            opened_at=opened_at or datetime.now(tz=UTC),
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            before_screenshot=before_screenshot,
            indicators_snapshot=dict(indicators_snapshot or {}),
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
    ) -> TradeRecord:
        existing = self._repo.get_trade(trade_id)
        if existing is None:
            raise KeyError(f"Operación no encontrada: {trade_id}")
        pnl, r_mult = calculate_trade_outcome(
            side=existing.side,
            entry_price=existing.entry_price,
            stop_loss=existing.stop_loss,
            exit_price=exit_price,
            risk_amount=risk_amount,
        )
        updated = replace(
            existing,
            closed_at=closed_at or datetime.now(tz=UTC),
            exit_price=exit_price,
            pnl=pnl,
            r_multiple=r_mult,
            after_screenshot=after_screenshot or existing.after_screenshot,
        )
        self._repo.save_trade(updated)
        self._publish(TradeClosed(trade=updated))
        self._emit_anti_tilt_if_needed(updated.opened_at.date())
        return updated

    def update_trade_levels(
        self,
        trade_id: str,
        *,
        stop_loss: float,
        take_profit: float,
        lock_sl_widening: bool = False,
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
        trades = self._repo.list_trades_by_day(day)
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
    ) -> DailyReview:
        trades = self._repo.list_trades_by_day(day)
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
        self._repo.save_daily_review(review)
        return review

    def weekly_error_ranking(self, end_day: date) -> tuple[tuple[str, int], ...]:
        start_day = end_day - timedelta(days=6)
        trades = self._repo.list_trades_range(start_day, end_day)
        return aggregate_error_counts(trades)
