"""Seguimiento en hilo de datos (< 0.3 µs/tick) de señales rechazadas en Modo Sombra."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from trader.domain.events import CandleUpdated, PositionPriceTick, ShadowTradeResolved
from trader.domain.journal.levels import HitLevel, check_sl_tp_hit, replay_offline_candles
from trader.domain.journal.metrics import compute_friction_r
from trader.domain.learning.models import ShadowTrade
from trader.domain.models import Candle, MarketType, Side
from trader.ports.storage import StorageRepository


class ShadowTracker:
    """Vigila señales rechazadas por el filtro adaptativo hasta SL o TP (multi-par + catch-up + fricción neta)."""

    def __init__(
        self,
        repo: StorageRepository,
        publish: Callable[[object], None] | None = None,
        *,
        fee_bps_per_side: float = 0.0,
        spread_bps: float = 0.0,
    ) -> None:
        self._repo = repo
        self._publish = publish or (lambda _evt: None)
        self._fee_bps_per_side = max(0.0, float(fee_bps_per_side))
        self._spread_bps = max(0.0, float(spread_bps))
        self._lock = threading.RLock()
        self._open_shadows: dict[str, list[ShadowTrade]] = {}

    def update_friction(self, *, fee_bps_per_side: float, spread_bps: float) -> None:
        with self._lock:
            self._fee_bps_per_side = max(0.0, float(fee_bps_per_side))
            self._spread_bps = max(0.0, float(spread_bps))

    def _net_r_for_hit(self, sh: ShadowTrade, hit: HitLevel) -> float:
        risk = abs(sh.entry_price - sh.stop_loss)
        reward = abs(sh.take_profit - sh.entry_price)
        gross_r = (reward / risk) if (hit is HitLevel.TP and risk > 1e-9) else -1.0
        with self._lock:
            fee_bps = self._fee_bps_per_side
            spread_bps = self._spread_bps
        # En Forex no aplica comisión Spot de exchange crypto, solo spread
        sym_u = sh.symbol.upper()
        is_crypto = sym_u.endswith(("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")) and len(sym_u) > 4
        eff_fee = fee_bps if is_crypto else 0.0
        _fp, friction_r = compute_friction_r(
            sh.entry_price,
            sh.stop_loss,
            fee_bps_per_side=eff_fee,
            spread_bps=spread_bps,
        )
        return round(gross_r - friction_r, 4)

    def open_count(self, symbol: str | None = None) -> int:
        with self._lock:
            if symbol:
                return len(self._open_shadows.get(symbol.upper(), ()))
            return sum(len(v) for v in self._open_shadows.values())

    def open_shadows(self) -> list[ShadowTrade]:
        """Devuelve todas las señales Sombra actualmente abiertas (para vigilancia multi-par)."""
        with self._lock:
            return [sh for bucket in self._open_shadows.values() for sh in bucket]

    def track_existing(
        self,
        shadows: Sequence[ShadowTrade],
        *,
        candles_loader: Callable[[str, str, int], Sequence[Candle]] | None = None,
    ) -> list[ShadowTrade]:
        """Re-hidrata sombras abiertas tras reinicio y ejecuta catch-up offline con velas High/Low."""
        resolved_offline: list[ShadowTrade] = []
        for sh in shadows:
            if sh.resolved_at is not None:
                continue
            sym = sh.symbol.upper()
            opened_ms = int(sh.opened_at.timestamp() * 1000.0)
            if candles_loader is not None:
                candles = candles_loader(sym, sh.timeframe, opened_ms)
                res = replay_offline_candles(
                    side=sh.side,
                    entry_price=sh.entry_price,
                    stop_loss=sh.stop_loss,
                    take_profit=sh.take_profit,
                    opened_at_ms=opened_ms,
                    candles=candles,
                )
                if res.hit_level is not None and res.hit_close_time_ms is not None:
                    r_mult = self._net_r_for_hit(sh, res.hit_level)
                    done = replace(
                        sh,
                        resolved_at=datetime.fromtimestamp(res.hit_close_time_ms / 1000.0, tz=UTC),
                        hit_level=res.hit_level.value,
                        r_multiple=r_mult,
                    )
                    self._repo.save_shadow_trade(done)
                    self._publish(ShadowTradeResolved(shadow_trade=done))
                    resolved_offline.append(done)
                    continue

            with self._lock:
                bucket = self._open_shadows.setdefault(sym, [])
                if any(existing.shadow_id == sh.shadow_id for existing in bucket):
                    continue
                if len(bucket) >= 20:
                    bucket.pop(0)
                bucket.append(sh)
        return resolved_offline

    def catch_up_candles(self, symbol: str, timeframe: str, candles: Sequence[Candle]) -> list[ShadowTrade]:
        """Revisa sombras abiertas de (symbol, timeframe) frente a histórico recién sincronizado."""
        sym = symbol.upper()
        with self._lock:
            candidates = list(self._open_shadows.get(sym, ()))
        if not candidates or not candles:
            return []

        resolved_list: list[ShadowTrade] = []
        still_open: list[ShadowTrade] = []
        for sh in candidates:
            if sh.timeframe != timeframe:
                still_open.append(sh)
                continue
            opened_ms = int(sh.opened_at.timestamp() * 1000.0)
            res = replay_offline_candles(
                side=sh.side,
                entry_price=sh.entry_price,
                stop_loss=sh.stop_loss,
                take_profit=sh.take_profit,
                opened_at_ms=opened_ms,
                candles=candles,
            )
            if res.hit_level is not None and res.hit_close_time_ms is not None:
                r_mult = self._net_r_for_hit(sh, res.hit_level)
                done = replace(
                    sh,
                    resolved_at=datetime.fromtimestamp(res.hit_close_time_ms / 1000.0, tz=UTC),
                    hit_level=res.hit_level.value,
                    r_multiple=r_mult,
                )
                resolved_list.append(done)
            else:
                still_open.append(sh)

        if not resolved_list:
            return []

        with self._lock:
            if still_open:
                self._open_shadows[sym] = still_open
            else:
                self._open_shadows.pop(sym, None)
        for done in resolved_list:
            self._repo.save_shadow_trade(done)
            self._publish(ShadowTradeResolved(shadow_trade=done))
        return resolved_list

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
        indicators_snapshot: dict[str, float] | None = None,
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
            indicators_snapshot=dict(indicators_snapshot) if indicators_snapshot else {},
        )
        with self._lock:
            bucket = self._open_shadows.setdefault(sym, [])
            if len(bucket) >= 20:
                bucket.pop(0)
            bucket.append(shadow)
        self._repo.save_shadow_trade(shadow)
        return shadow

    def _evaluate_price(
        self,
        sym: str,
        *,
        price: float,
        high: float,
        low: float,
        timestamp_ms: int,
    ) -> None:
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
                price=price,
                high=high,
                low=low,
            )
            if hit is None:
                still_open.append(sh)
                continue
            r_mult = self._net_r_for_hit(sh, hit)
            done = replace(
                sh,
                resolved_at=datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC),
                hit_level=hit.value,
                r_multiple=r_mult,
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

    def handle(self, event: object) -> None:
        """Evalúa solo sombras abiertas del símbolo entrante en < 0.3 µs (CandleUpdated o PositionPriceTick)."""
        if isinstance(event, CandleUpdated):
            c = event.candle
            self._evaluate_price(
                c.symbol.upper(),
                price=c.close,
                high=c.high,
                low=c.low,
                timestamp_ms=c.close_time_ms,
            )
            return
        if isinstance(event, PositionPriceTick):
            self._evaluate_price(
                event.symbol.upper(),
                price=event.price,
                high=event.high,
                low=event.low,
                timestamp_ms=event.timestamp_ms,
            )
