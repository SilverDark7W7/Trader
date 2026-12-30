"""Vigilante en tiempo real (hilo de datos) de toque de SL/TP para operaciones manuales."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from trader.application.journal_service import JournalService
from trader.domain.events import (
    CandleUpdated,
    PositionPriceTick,
    TradeClosed,
    TradeLevelsUpdated,
    TradeRecorded,
    TradeSlTpHit,
)
from trader.domain.journal.context import normalize_origin
from trader.domain.journal.levels import HitLevel, check_sl_tp_hit, replay_offline_candles
from trader.domain.models import Candle, Side, TradeRecord


class ManualPositionWatcher:
    """Evalúa operaciones manuales abiertas por tick fuera del hilo Qt (con tracking MAE/MFE)."""

    def __init__(
        self,
        journal: JournalService,
        publish: Callable[[object], None],
        *,
        auto_close_enabled: bool = True,
        default_risk_amount: float = 100.0,
    ) -> None:
        self._journal = journal
        self._publish = publish
        self.auto_close_enabled: bool = auto_close_enabled
        self._default_risk_amount = default_risk_amount
        self._lock = threading.RLock()
        self._open_manual: dict[str, TradeRecord] = {}
        self._excursions: dict[str, list[float]] = {}  # trade_id -> [worst_price, best_price]
        self._alerted_hits: set[tuple[str, str]] = set()

    def track_existing(
        self,
        trades: Sequence[TradeRecord],
        *,
        candles_loader: Callable[[str, str, int], Sequence[Candle]] | None = None,
    ) -> list[TradeRecord]:
        """Re-hidrata manuales abiertas tras reinicio + catch-up offline High/Low (0 µs en vivo)."""
        closed_offline: list[TradeRecord] = []
        for t in trades:
            if t.closed_at is not None or normalize_origin(t.origin) != "manual":
                continue
            worst_p = t.entry_price
            best_p = t.entry_price
            if candles_loader is not None:
                opened_ms = int(t.opened_at.timestamp() * 1000.0)
                candles = candles_loader(t.symbol.upper(), t.timeframe, opened_ms)
                res = replay_offline_candles(
                    side=t.side,
                    entry_price=t.entry_price,
                    stop_loss=t.stop_loss,
                    take_profit=t.take_profit,
                    opened_at_ms=opened_ms,
                    candles=candles,
                )
                worst_p, best_p = res.worst_price, res.best_price
                if res.hit_level is not None and res.hit_price is not None:
                    if self.auto_close_enabled:
                        closed_at = (
                            datetime.fromtimestamp(res.hit_close_time_ms / 1000.0, tz=UTC)
                            if res.hit_close_time_ms is not None
                            else datetime.now(tz=UTC)
                        )
                        closed = self._journal.close_trade(
                            t.trade_id,
                            exit_price=res.hit_price,
                            risk_amount=self._default_risk_amount,
                            closed_at=closed_at,
                            worst_price=worst_p,
                            best_price=best_p,
                            extra_note=(
                                f"Cierre offline (catch-up): tocó {res.hit_level.value} "
                                f"en {res.hit_price:,.5f} mientras la app estuvo cerrada."
                            ),
                        )
                        self._publish(
                            TradeSlTpHit(
                                trade=closed,
                                hit_level=res.hit_level.value,
                                hit_price=res.hit_price,
                                auto_closed=True,
                            )
                        )
                        closed_offline.append(closed)
                        continue
                    with self._lock:
                        self._alerted_hits.add((t.trade_id, res.hit_level.value))
                    self._publish(
                        TradeSlTpHit(
                            trade=t,
                            hit_level=res.hit_level.value,
                            hit_price=res.hit_price,
                            auto_closed=False,
                        )
                    )
            with self._lock:
                self._open_manual[t.trade_id] = t
                self._excursions[t.trade_id] = [worst_p, best_p]
        return closed_offline

    def catch_up_candles(self, symbol: str, timeframe: str, candles: Sequence[Candle]) -> list[TradeRecord]:
        """Actualiza MAE/MFE y cierra si hubo toque offline al llegar histórico sincronizado."""
        sym = symbol.upper()
        with self._lock:
            candidates = [
                t
                for t in self._open_manual.values()
                if t.symbol.upper() == sym and t.timeframe == timeframe
            ]
        if not candidates or not candles:
            return []
        closed_list: list[TradeRecord] = []
        for t in candidates:
            with self._lock:
                pair = self._excursions.get(t.trade_id, [t.entry_price, t.entry_price])
                init_w, init_b = pair[0], pair[1]
            opened_ms = int(t.opened_at.timestamp() * 1000.0)
            res = replay_offline_candles(
                side=t.side,
                entry_price=t.entry_price,
                stop_loss=t.stop_loss,
                take_profit=t.take_profit,
                opened_at_ms=opened_ms,
                candles=candles,
                initial_worst=init_w,
                initial_best=init_b,
            )
            with self._lock:
                if t.trade_id in self._excursions:
                    self._excursions[t.trade_id] = [res.worst_price, res.best_price]
            if res.hit_level is not None and res.hit_price is not None and self.auto_close_enabled:
                with self._lock:
                    if t.trade_id not in self._open_manual:
                        continue
                    self._open_manual.pop(t.trade_id, None)
                    self._excursions.pop(t.trade_id, None)
                closed_at = (
                    datetime.fromtimestamp(res.hit_close_time_ms / 1000.0, tz=UTC)
                    if res.hit_close_time_ms is not None
                    else datetime.now(tz=UTC)
                )
                closed = self._journal.close_trade(
                    t.trade_id,
                    exit_price=res.hit_price,
                    risk_amount=self._default_risk_amount,
                    closed_at=closed_at,
                    worst_price=res.worst_price,
                    best_price=res.best_price,
                    extra_note=(
                        f"Cierre offline (catch-up): tocó {res.hit_level.value} "
                        f"en {res.hit_price:,.5f} mientras la app estuvo cerrada."
                    ),
                )
                self._publish(
                    TradeSlTpHit(
                        trade=closed,
                        hit_level=res.hit_level.value,
                        hit_price=res.hit_price,
                        auto_closed=True,
                    )
                )
                closed_list.append(closed)
        return closed_list

    def excursions_for(self, trade_id: str) -> tuple[float, float] | None:
        """Devuelve (worst_price, best_price) acumulados en memoria para el cierre manual."""
        with self._lock:
            pair = self._excursions.get(trade_id)
            return (pair[0], pair[1]) if pair is not None else None

    def handle(self, event: object) -> None:
        if isinstance(event, TradeRecorded):
            t = event.trade
            if t.closed_at is None and normalize_origin(t.origin) == "manual":
                with self._lock:
                    self._open_manual[t.trade_id] = t
                    self._excursions[t.trade_id] = [t.entry_price, t.entry_price]
            return

        if isinstance(event, TradeLevelsUpdated):
            t = event.trade
            with self._lock:
                if t.trade_id in self._open_manual:
                    self._open_manual[t.trade_id] = t
                    # Al editar niveles, permitir nueva alerta si se alcanza el nuevo SL/TP
                    self._alerted_hits.discard((t.trade_id, HitLevel.SL.value))
                    self._alerted_hits.discard((t.trade_id, HitLevel.TP.value))
            return

        if isinstance(event, TradeClosed):
            tid = event.trade.trade_id
            with self._lock:
                self._open_manual.pop(tid, None)
                self._excursions.pop(tid, None)
                self._alerted_hits.discard((tid, HitLevel.SL.value))
                self._alerted_hits.discard((tid, HitLevel.TP.value))
            return

        if isinstance(event, (CandleUpdated, PositionPriceTick)):
            if isinstance(event, CandleUpdated):
                sym = event.candle.symbol.upper()
                c_close = event.candle.close
                c_high = event.candle.high
                c_low = event.candle.low
            else:
                sym = event.symbol.upper()
                c_close = event.price
                c_high = event.high
                c_low = event.low
            with self._lock:
                candidates = [
                    t for t in self._open_manual.values() if t.symbol.upper() == sym
                ]
            if not candidates:
                return

            for trade in candidates:
                # Tracking O(1) de MAE/MFE en memoria (< 0.3 µs)
                with self._lock:
                    pair = self._excursions.get(trade.trade_id)
                    if pair is not None:
                        if trade.side is Side.BUY:
                            if c_low < pair[0]:
                                pair[0] = c_low
                            if c_high > pair[1]:
                                pair[1] = c_high
                        else:
                            if c_high > pair[0]:
                                pair[0] = c_high
                            if c_low < pair[1]:
                                pair[1] = c_low
                    worst_p, best_p = (pair[0], pair[1]) if pair is not None else (c_close, c_close)

                hit = check_sl_tp_hit(
                    side=trade.side,
                    stop_loss=trade.stop_loss,
                    take_profit=trade.take_profit,
                    price=c_close,
                    high=c_high,
                    low=c_low,
                )
                if hit is None:
                    continue

                hit_price = trade.stop_loss if hit is HitLevel.SL else trade.take_profit
                if self.auto_close_enabled:
                    with self._lock:
                        if trade.trade_id not in self._open_manual:
                            continue
                        self._open_manual.pop(trade.trade_id, None)
                        self._excursions.pop(trade.trade_id, None)
                    closed = self._journal.close_trade(
                        trade.trade_id,
                        exit_price=hit_price,
                        risk_amount=self._default_risk_amount,
                        worst_price=worst_p,
                        best_price=best_p,
                    )
                    self._publish(
                        TradeSlTpHit(
                            trade=closed,
                            hit_level=hit.value,
                            hit_price=hit_price,
                            auto_closed=True,
                        )
                    )
                else:
                    alert_key = (trade.trade_id, hit.value)
                    with self._lock:
                        if alert_key in self._alerted_hits:
                            continue
                        self._alerted_hits.add(alert_key)
                    self._publish(
                        TradeSlTpHit(
                            trade=trade,
                            hit_level=hit.value,
                            hit_price=hit_price,
                            auto_closed=False,
                        )
                    )
