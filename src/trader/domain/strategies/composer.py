"""StrategyComposer: orquesta IndicatorHub perezoso + playbook activo + Régimen + MTF."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from trader.domain.engine.hub import IndicatorHub, MarketSnapshot, MtfContext
from trader.domain.engine.indicators import compute_price_action_features
from trader.domain.engine.rules import EngineParams
from trader.domain.events import (
    SignalCleared,
    SignalConfirmed,
    SignalEvaluated,
    SignalPreparing,
    StrategyContextUpdated,
)
from trader.domain.models import Candle, Side, SignalSnapshot, SignalStage
from trader.domain.regime.classifier import MarketRegime, RegimeState, classify_regime
from trader.domain.strategies.playbooks import get_playbook
from trader.domain.strategies.protocol import GroupEvaluation, StrategyProtocol
from trader.domain.strategies.recommender import (
    GroupMetadata,
    GroupRecommendation,
    RecommendationStatus,
    StrategyRecommender,
)

# Indicadores mínimos para clasificar régimen en todo momento sin sobrecargar CPU
_REGIME_BASE_INDICATORS: frozenset[str] = frozenset({"atr_14", "adx_14", "ema_20", "ema_50"})


class StrategyComposer:
    """Evalúa el grupo activo sobre un IndicatorHub compartido O(1) con 2 etapas y cooldown."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        *,
        group_id: str = "impulso_rapido",
        engine_params: EngineParams | None = None,
        groups_metadata: Sequence[GroupMetadata] = (),
        history_capacity: int = 500,
        timer: Callable[[], float] | None = None,
    ) -> None:
        self.symbol = symbol.upper()
        self.timeframe = timeframe
        self._params = engine_params or EngineParams()
        self._timer = timer
        self._playbook: StrategyProtocol = get_playbook(group_id, params=self._params)
        self._recommender = StrategyRecommender(groups_metadata) if groups_metadata else None
        self._groups_by_id = {g.id: g for g in groups_metadata}

        self.hub = IndicatorHub(
            symbol=self.symbol,
            timeframe=self.timeframe,
            required_indicators=self._playbook.required_indicators | _REGIME_BASE_INDICATORS,
            history_capacity=history_capacity,
            ema_fast_period=self._params.ema_fast,
            ema_slow_period=self._params.ema_slow,
            rsi_period=self._params.rsi_period,
            atr_period=self._params.atr_period,
            volume_period=self._params.volume_period,
        )

        self._cooldown: dict[Side, int] = {Side.BUY: 0, Side.SELL: 0}
        self._last_emitted: tuple[SignalStage, Side | None] = (SignalStage.NEUTRAL, None)
        self.last_snapshot: SignalSnapshot | None = None
        self.last_market_snapshot: MarketSnapshot | None = None
        self.last_regime: RegimeState | None = None
        self.last_evaluation: GroupEvaluation | None = None
        self.last_context: StrategyContextUpdated | None = None

    @property
    def active_group_id(self) -> str:
        return self._playbook.group_id

    def set_group(self, group_id: str) -> None:
        """Cambia el grupo activo y actualiza de forma perezosa los indicadores en IndicatorHub."""
        if group_id == self._playbook.group_id:
            return
        self._playbook = get_playbook(group_id, params=self._params)
        self.hub.set_required_indicators(
            self._playbook.required_indicators | _REGIME_BASE_INDICATORS
        )
        self._last_emitted = (SignalStage.NEUTRAL, None)
        self._cooldown = {Side.BUY: 0, Side.SELL: 0}

    def warmup(self, candles: Sequence[Candle]) -> int:
        return self.hub.warmup(candles)

    def _build_signal_snapshot(
        self,
        msnap: MarketSnapshot,
        ev: GroupEvaluation,
        regime: RegimeState,
        ts: int,
        app_ms: float,
        stage: SignalStage,
        side: Side | None,
    ) -> SignalSnapshot:
        indicators: dict[str, float] = {
            "ema_fast": msnap.ema_fast or 0.0,
            "ema_slow": msnap.ema_slow or 0.0,
            "sma_50": msnap.sma_50 or 0.0,
            "sma_200": msnap.sma_200 or 0.0,
            "rsi": msnap.rsi or 0.0,
            "atr": msnap.atr or 0.0,
            "atr_pct": msnap.atr_pct or 0.0,
            "adx": msnap.adx or 0.0,
            "volume": msnap.candle.volume,
            "volume_avg": msnap.volume_avg or 0.0,
            "volume_median": msnap.volume_median or 0.0,
            "volume_ratio": msnap.volume_ratio or 0.0,
            "projected_volume_ratio": (
                msnap.projected_volume_ratio
                if msnap.projected_volume_ratio is not None
                else (msnap.volume_ratio or 0.0)
            ),
            "body_atr_ratio": msnap.body_atr_ratio or 0.0,
            "range_atr_ratio": msnap.range_atr_ratio or 0.0,
            "vwap": msnap.vwap or 0.0,
            "candle_low": msnap.candle.low,
            "candle_high": msnap.candle.high,
            "buy_score": float(ev.confluences if ev.side is Side.BUY else 0),
            "sell_score": float(ev.confluences if ev.side is Side.SELL else 0),
        }
        pa_side = side or ev.side
        if pa_side is not None and (msnap.atr or 0.0) > 0.0:
            is_buy_pa = pa_side is Side.BUY
            ref_ema_pa = (
                msnap.vwap
                if (self._playbook.group_id == "flujo_intradia_vwap" and (msnap.vwap or 0.0) > 0.0)
                else msnap.ema_fast
            )
            obs_pa = msnap.last_pivot_high if is_buy_pa else msnap.last_pivot_low
            ema_ext, wick_rej, sr_clr = compute_price_action_features(
                is_buy=is_buy_pa,
                open_price=msnap.candle.open,
                high=msnap.candle.high,
                low=msnap.candle.low,
                close=msnap.candle.close,
                atr=msnap.atr or 0.0,
                ref_ema=ref_ema_pa,
                obstacle_price=obs_pa,
            )
            indicators["ema_extension_atr"] = ema_ext
            indicators["wick_rejection_ratio"] = wick_rej
            indicators["sr_clearance_atr"] = sr_clr
        if msnap.last_pivot_low is not None:
            indicators["last_pivot_low"] = msnap.last_pivot_low
        if msnap.last_pivot_high is not None:
            indicators["last_pivot_high"] = msnap.last_pivot_high
        if msnap.bb_lower is not None:
            indicators["bb_lower"] = msnap.bb_lower
        if msnap.bb_upper is not None:
            indicators["bb_upper"] = msnap.bb_upper
        if msnap.bb_mid is not None:
            indicators["bb_mid"] = msnap.bb_mid
        if ev.stop_loss is not None:
            indicators["stop_suggest"] = ev.stop_loss
        if ev.take_profit is not None:
            indicators["target_suggest"] = ev.take_profit

        return SignalSnapshot(
            symbol=self.symbol,
            timeframe=self.timeframe,
            stage=stage,
            side=side,
            confluences=ev.confluences,
            max_confluences=ev.max_confluences,
            price=msnap.candle.close,
            timestamp_ms=ts,
            indicators=indicators,
            reason=ev.reason,
            app_ms=app_ms,
        )

    def _recommendation_for(
        self,
        msnap: MarketSnapshot,
        regime: RegimeState,
    ) -> tuple[GroupRecommendation | None, str]:
        if self._recommender is None:
            return None, self._playbook.group_id
        meta = self._groups_by_id.get(self._playbook.group_id)
        best = self._recommender.best_group_id(
            market=msnap.candle.market,
            has_real_volume=msnap.has_real_volume,
            timeframe=self.timeframe,
            regime=regime.regime,
        )
        if meta is None:
            return None, best
        rec = self._recommender.evaluate_group(
            meta,
            market=msnap.candle.market,
            has_real_volume=msnap.has_real_volume,
            timeframe=self.timeframe,
            regime=regime.regime,
        )
        return rec, best

    def on_candle(
        self,
        candle: Candle,
        *,
        timestamp_ms: int | None = None,
        mtf: MtfContext | None = None,
    ) -> list[object]:
        t0 = self._timer() if self._timer is not None else None
        msnap = self.hub.on_candle(candle, mtf=mtf)
        if msnap is None:
            return []

        regime = classify_regime(msnap)
        ev = self._playbook.evaluate(msnap, regime)

        stage = ev.stage
        side = ev.side
        newly_confirmed: Side | None = None
        if stage is SignalStage.CONFIRMED and side is not None:
            if self._cooldown[side] > 0:
                stage = SignalStage.PREPARING
            else:
                newly_confirmed = side

        if msnap.is_closed:
            for s in (Side.BUY, Side.SELL):
                if s is newly_confirmed:
                    self._cooldown[s] = self._params.cooldown_candles
                elif self._cooldown[s] > 0:
                    self._cooldown[s] -= 1

        ts = candle.close_time_ms if timestamp_ms is None else timestamp_ms
        app_ms = (self._timer() - t0) * 1000.0 if (self._timer is not None and t0 is not None) else 0.0
        sig_snap = self._build_signal_snapshot(msnap, ev, regime, ts, app_ms, stage, side)

        rec, best_id = self._recommendation_for(msnap, regime)
        mtf_tf = mtf.timeframe if mtf is not None else ""
        mtf_dir = (
            "alcista"
            if (mtf is not None and mtf.direction is Side.BUY)
            else ("bajista" if (mtf is not None and mtf.direction is Side.SELL) else "neutral")
        )
        mtf_aligned: bool | None = None
        if mtf is not None and mtf.ready and mtf.direction is not None and side is not None:
            mtf_aligned = mtf.direction is side

        ctx_event = StrategyContextUpdated(
            symbol=self.symbol,
            timeframe=self.timeframe,
            group_id=self._playbook.group_id,
            regime=regime.regime.value,
            regime_reason=regime.reason,
            mtf_timeframe=mtf_tf,
            mtf_direction=mtf_dir,
            mtf_aligned=mtf_aligned,
            recommendation_status=(
                rec.status.value if rec is not None else RecommendationStatus.RECOMENDADO.value
            ),
            recommendation_reason=rec.reason if rec is not None else regime.reason,
            recommended_group_id=best_id,
            mentor_message=ev.mentor_message,
            volume_mode_note=ev.volume_mode_note,
            overlays=ev.overlays,
            votes=ev.votes,
            is_candle_closed=msnap.is_closed,
        )

        events: list[object] = [ctx_event]
        if msnap.is_closed:
            events.append(SignalEvaluated(signal=sig_snap))

        prev_stage, prev_side = self._last_emitted
        if stage is SignalStage.CONFIRMED:
            events.append(SignalConfirmed(signal=sig_snap))
        elif stage is SignalStage.PREPARING:
            if (stage, side) != (prev_stage, prev_side):
                events.append(SignalPreparing(signal=sig_snap))
        elif stage is SignalStage.NEUTRAL and prev_stage is SignalStage.PREPARING:
            events.append(
                SignalCleared(
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    timestamp_ms=ts,
                    reason="confluencias insuficientes",
                )
            )

        self._last_emitted = (stage, side)
        self.last_snapshot = sig_snap
        self.last_market_snapshot = msnap
        self.last_regime = regime
        self.last_evaluation = ev
        self.last_context = ctx_event
        return events
