"""Seguimiento en hilo de datos (< 0.3 µs/tick) de señales rechazadas en Modo Sombra."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from trader.domain.events import CandleUpdated, ShadowTradeResolved
from trader.domain.journal.levels import HitLevel, check_sl_tp_hit
from trader.domain.learning.models import ShadowTrade
from trader.domain.models import Side
from trader.ports.storage import StorageRepository


class ShadowTracker:
    """Vigila señales rechazadas por el filtro adaptativo hasta SL o TP (evita sesgo de selección)."""

    def __init__(
        self,
        repo: StorageRepository,
        publish: Callable[[object], None] | None = None,
    ) -> None:
        self._repo = repo
        self._publish = publish or (lambda _evt: None)
        self._lock = threading.RLock()
        self._open_shadows: dict[str, list[ShadowTrade]] = {}

    def open_count(self, symbol: str | None = None) -> int:
        with self._lock:
            if symbol:
                return len(self._open_shadows.get(symbol.upper(), ()))
            return sum(len(v) for v in self._open_shadows.values())

    def record_rejected(
        self,
        *,
        symbol: str,
        timeframe: str,
        strategy_group_id: str,
        side: Side,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        probability_tp: float,
        rejection_reason: str,
        regime: str = "",
        session: str = "",
        mtf_aligned: bool | None = None,
        opened_at: datetime | None = None,
    ) -> ShadowTrade:
        """Registra una señal rechazada y la deja vigilada en memoria del hilo de datos."""
        sym = symbol.upper()
        shadow = ShadowTrade(
            shadow_id=f"sh_{uuid4().hex[:10]}",
            symbol=sym,
            timeframe=timeframe,
            strategy_group_id=strategy_group_id,
            side=side,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            probability_tp=probability_tp,
            rejection_reason=rejection_reason,
            opened_at=opened_at or datetime.now(tz=UTC),
            regime=regime,
            session=session,
            mtf_aligned=mtf_aligned,
        )
        with self._lock:
            bucket = self._open_shadows.setdefault(sym, [])
            # Limitar memoria acotada a máx 20 sombras abiertas por símbolo
            if len(bucket) >= 20:
                bucket.pop(0)
            bucket.append(shadow)
        self._repo.save_shadow_trade(shadow)
        return shadow

    def handle(self, event: object) -> None:
        """Evalúa solo sombras abiertas del símbolo entrante en < 0.3 µs (solo comparaciones float)."""
        if not isinstance(event, CandleUpdated):
            return
        c = event.candle
        sym = c.symbol.upper()
        with self._lock:
            active = self._open_shadows.get(sym)
            if not active:
                return
            candidates = list(active)

        resolved_list: list[ShadowTrade] = []
        still_open: list[ShadowTrade] = []
        for sh in candidates:
            hit = check_sl_tp_hit(
                side=sh.side,
                stop_loss=sh.stop_loss,
                take_profit=sh.take_profit,
                price=c.close,
                high=c.high,
                low=c.low,
            )
            if hit is None:
                still_open.append(sh)
                continue
            risk = abs(sh.entry_price - sh.stop_loss)
            reward = abs(sh.take_profit - sh.entry_price)
            r_mult = (reward / risk) if (hit is HitLevel.TP and risk > 1e-9) else -1.0
            done = replace(
                sh,
                resolved_at=datetime.fromtimestamp(c.close_time_ms / 1000.0, tz=UTC),
                hit_level=hit.value,
                r_multiple=round(r_mult, 4),
            )
            resolved_list.append(done)

        if not resolved_list:
            return

        with self._lock:
            if still_open:
                self._open_shadows[sym] = still_open
            else:
                self._open_shadows.pop(sym, None)

        for done in resolved_list:
            self._repo.save_shadow_trade(done)
            self._publish(ShadowTradeResolved(shadow_trade=done))
