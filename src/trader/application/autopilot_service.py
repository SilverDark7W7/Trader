"""Caso de uso: AutoPilotService para el botón 'Auto (Solo Paper)' (NUNCA dinero real)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from trader.application.journal_service import JournalService
from trader.application.learning_service import LearningService
from trader.application.paper_trader import PaperTrader
from trader.application.shadow_tracker import ShadowTracker
from trader.domain.events import (
    AutoPilotAssetSwitched,
    AutoPilotGroupSwitched,
    AutoPilotSignalSkipped,
    AutoPilotStateChanged,
    AutoPilotSwitchProgress,
    ChartistNotice,
    DriftStatusUpdated,
    PaperTradeClosed,
    SignalConfirmed,
    StrategyContextUpdated,
)
from trader.domain.journal.context import classify_market_session
from trader.domain.journal.levels import compute_structural_sl_tp
from trader.domain.journal.metrics import compute_friction_r
from trader.domain.journal.risk_advisor import recommend_trade_levels
from trader.domain.trading.position_sizing import (
    ChartistAlignment,
    DynamicRiskConfig,
    compute_dynamic_risk_pct,
)
from trader.domain.learning.autopilot import (
    AutoPilotState,
    evaluate_autopilot_entry,
    evaluate_playbook_switch,
    evaluate_safety_brake,
    select_playbook_for_regime,
)
from trader.domain.learning.chartist_lifecycle import ChartistAdvisory
from trader.domain.learning.models import AutoPilotConfig, DriftStatus, SignalScore
from trader.domain.models import MarketType, Side
from trader.domain.strategies.recommender import GroupMetadata
from trader.ports.futures import FuturesContextPort
from trader.ports.storage import StorageRepository


class AutoPilotService:
    """Controla la simulación adaptativa en PaperTrader con freno automático e histéresis de 3 velas.

    Invariantes de seguridad:
    - Apagado por defecto al arrancar.
    - Opera EXCLUSIVAMENTE en PaperTrader (jamás órdenes reales).
    - NUNCA cambia la temporalidad de velas elegida por el usuario.
    - Jamás cambia de Playbook si existe una posición abierta.
    """

    def __init__(
        self,
        *,
        paper_trader: PaperTrader,
        learning: LearningService,
        shadow_tracker: ShadowTracker,
        journal: JournalService,
        repo: StorageRepository,
        groups_metadata: Sequence[GroupMetadata] = (),
        config: AutoPilotConfig | None = None,
        publish: Callable[[object], None] | None = None,
        on_switch_group: Callable[[str], None] | None = None,
        on_request_asset_scan: Callable[[str, str, MarketType, frozenset[str]], None] | None = None,
        on_note: Callable[[str], None] | None = None,
        futures_context: FuturesContextPort | None = None,
    ) -> None:
        self._paper = paper_trader
        self._learning = learning
        self._shadow = shadow_tracker
        self._journal = journal
        self._repo = repo
        self._groups_metadata = tuple(groups_metadata)
        self._cfg = config or AutoPilotConfig()
        self._publish = publish or (lambda _evt: None)
        self._on_switch_group = on_switch_group
        self._on_request_asset_scan = on_request_asset_scan
        self._on_note = on_note or (lambda _msg: None)
        self._futures_context = futures_context

        self._lock = threading.RLock()
        self._state = AutoPilotState(enabled=False)
        self._last_ctx: dict[str, StrategyContextUpdated] = {}
        self._last_active_symbol: str = ""
        self._last_drift: dict[tuple[str, str], DriftStatus] = {}
        self._chartist_advisory_provider: Callable[[str, str], ChartistAdvisory | None] | None = None

    def set_chartist_advisory_provider(
        self,
        provider: Callable[[str, str], ChartistAdvisory | None] | None,
    ) -> None:
        self._chartist_advisory_provider = provider

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._state.enabled

    @property
    def braked(self) -> bool:
        with self._lock:
            return self._state.braked

    @property
    def brake_reason(self) -> str:
        with self._lock:
            return self._state.brake_reason

    @property
    def consecutive_losses(self) -> int:
        with self._lock:
            return self._state.consecutive_losses

    def update_config(self, config: AutoPilotConfig) -> None:
        with self._lock:
            self._cfg = config

    def set_enabled(self, enabled: bool, *, reason: str = "") -> None:
        """Enciende o apaga Auto (Solo Paper); al encender garantiza PaperTrader activo."""
        with self._lock:
            if enabled:
                self._paper.enabled = True
                self._paper.delegated_to_autopilot = True
                self._state.enabled = True
                self._state.braked = False
                self._state.brake_reason = ""
                self._state.consecutive_losses = 0
                self._state.pending_regime = ""
                self._state.pending_regime_streak = 0
                self._state.idle_closed_candles = 0
                msg = reason or "Auto (Solo Paper) ACTIVADO — simulación 100% virtual con temporalidad fija."
            else:
                self._paper.delegated_to_autopilot = False
                self._state.enabled = False
                msg = reason or "Auto (Solo Paper) DESACTIVADO."
            consec = self._state.consecutive_losses
            braked = self._state.braked
        self._publish(
            AutoPilotStateChanged(
                enabled=enabled,
                braked=braked,
                reason=msg,
                consecutive_losses=consec,
            )
        )
        self._on_note(msg)

        # Si el usuario acaba de activar Auto sobre una estrategia ya marcada en ROJO ('no_recomendado')
        # y sin operación abierta, alinear al instante al Playbook recomendado en lugar de esperar N velas.
        if enabled:
            with self._lock:
                cur_sym = self._last_active_symbol
                last_ctx = self._last_ctx.get(cur_sym) if cur_sym else None
                cfg = self._cfg
                has_open = cur_sym in self._paper.open_positions if cur_sym else False
                mkt = self._paper.market
            if (
                last_ctx is not None
                and cfg.allow_playbook_switch
                and not has_open
                and last_ctx.recommendation_status == "no_recomendado"
            ):
                validated_ids = self._validated_groups_for(last_ctx.symbol, last_ctx.timeframe)
                chosen = select_playbook_for_regime(
                    new_regime=last_ctx.regime,
                    market=mkt,
                    timeframe=last_ctx.timeframe,
                    groups_metadata=self._groups_metadata,
                    validated_group_ids=validated_ids,
                )
                if chosen is not None and chosen[0] != last_ctx.group_id:
                    new_gid, new_name = chosen
                    init_reason = (
                        f"alineado al activar Auto (la estrategia previa no era recomendada "
                        f"en {last_ctx.regime.upper()}, temporalidad {last_ctx.timeframe} fija)."
                    )
                    if self._on_switch_group is not None:
                        self._on_switch_group(new_gid)
                    self._publish(
                        AutoPilotGroupSwitched(
                            symbol=last_ctx.symbol.upper(),
                            timeframe=last_ctx.timeframe,
                            previous_group_id=last_ctx.group_id,
                            new_group_id=new_gid,
                            new_group_name=new_name,
                            reason=init_reason,
                        )
                    )
                    self._on_note(f"AUTO CAMBIO · {new_name} — {init_reason}")

    def _trigger_brake(self, reason: str) -> None:
        with self._lock:
            self._state.enabled = False
            self._state.braked = True
            self._state.brake_reason = reason
            self._paper.delegated_to_autopilot = False
            consec = self._state.consecutive_losses
        self._publish(
            AutoPilotStateChanged(
                enabled=False,
                braked=True,
                reason=reason,
                consecutive_losses=consec,
            )
        )
        self._on_note(f"⚠ {reason}")

    def notify_asset_rotated(
        self,
        *,
        previous_symbol: str,
        new_symbol: str,
        timeframe: str,
        reason: str,
        previous_score: float = 0.0,
        new_score: float = 0.0,
    ) -> None:
        """Registra y publica un cambio automático de activo confirmado por el escáner."""
        with self._lock:
            self._state.idle_symbol = new_symbol.upper()
            self._state.idle_closed_candles = 0
            self._state.pending_regime = ""
            self._state.pending_regime_streak = 0
            self._state.sync_playbook_on_symbol = new_symbol.upper()
        if self._futures_context is not None:
            self._futures_context.track_symbol(new_symbol.upper())
        self._publish(
            AutoPilotAssetSwitched(
                previous_symbol=previous_symbol.upper(),
                new_symbol=new_symbol.upper(),
                timeframe=timeframe,
                reason=reason,
                previous_score=previous_score,
                new_score=new_score,
            )
        )
        self._on_note(f"AUTO PAR · {previous_symbol.upper()} → {new_symbol.upper()} — {reason}")

    def _validated_groups_for(self, symbol: str, timeframe: str) -> frozenset[str]:
        insights = self._repo.list_learned_insights(
            symbol=symbol.upper(),
            timeframe=timeframe,
            verdict="VALIDADO",
        )
        return frozenset(i.strategy_group_id for i in insights)

    def handle(self, event: object) -> None:
        """Procesa eventos del bus en el hilo de datos (solo 4/4 cerrados, cierres Paper y Drift)."""
        if isinstance(event, DriftStatusUpdated):
            key = (event.symbol.upper(), event.timeframe)
            drift = event.drift
            if isinstance(drift, DriftStatus):
                with self._lock:
                    self._last_drift[key] = drift
                    is_on = self._state.enabled
                    consec = self._state.consecutive_losses
                    cfg = self._cfg
                if is_on:
                    should_brake, reason = evaluate_safety_brake(
                        consecutive_losses=consec,
                        drift=drift,
                        config=cfg,
                    )
                    if should_brake:
                        self._trigger_brake(reason)
            return

        if isinstance(event, PaperTradeClosed):
            with self._lock:
                if not self._state.enabled:
                    return
                r_val = event.trade.r_multiple if event.trade.r_multiple is not None else 0.0
                if r_val > 0.0:
                    self._state.consecutive_losses = 0
                else:
                    self._state.consecutive_losses += 1
                    cd_n = max(0, int(self._cfg.sl_cooldown_candles))
                    if cd_n > 0:
                        self._state.sl_cooldown_by_symbol[event.trade.symbol.upper()] = cd_n
                consec = self._state.consecutive_losses
                cfg = self._cfg
                drift = self._last_drift.get(
                    (event.trade.symbol.upper(), event.trade.timeframe)
                )
            should_brake, reason = evaluate_safety_brake(
                consecutive_losses=consec,
                drift=drift,
                config=cfg,
            )
            if should_brake:
                autopsies = self._repo.list_trade_autopsies(
                    symbol=event.trade.symbol,
                    timeframe=event.trade.timeframe,
                    limit=3,
                )
                causes = ", ".join(a.cause_code for a in autopsies) if autopsies else "sin autopsia"
                self._trigger_brake(f"{reason} Últimas causas: {causes}.")
            return

        if isinstance(event, StrategyContextUpdated):
            sym = event.symbol.upper()
            self._last_ctx[sym] = event
            self._last_active_symbol = sym

            # Al aterrizar en un par nuevo vía AUTO PAR, alinear DE INMEDIATO al Playbook óptimo
            # del régimen actual de ese par (en vez de esperar N velas con la estrategia vieja del par anterior).
            with self._lock:
                should_sync_landing = (
                    self._state.enabled
                    and self._cfg.allow_playbook_switch
                    and self._state.sync_playbook_on_symbol == sym
                    and sym not in self._paper.open_positions
                )
                landing_market = self._paper.market
                landing_req = max(1, self._cfg.hysteresis_candles)
            if should_sync_landing and (event.regime or "").strip().lower() not in ("", "unknown"):
                validated_landing = self._validated_groups_for(sym, event.timeframe)
                with self._lock:
                    self._state.sync_playbook_on_symbol = ""
                    self._state.pending_regime = ""
                    self._state.pending_regime_streak = 0
                chosen = select_playbook_for_regime(
                    new_regime=event.regime,
                    market=landing_market,
                    timeframe=event.timeframe,
                    groups_metadata=self._groups_metadata,
                    validated_group_ids=validated_landing,
                )
                if chosen is not None and chosen[0] != event.group_id:
                    new_gid, new_name = chosen
                    landing_reason = (
                        f"alineado al instante al aterrizar en {sym} "
                        f"(régimen {event.regime.upper()}, temporalidad {event.timeframe} fija)."
                    )
                    if self._on_switch_group is not None:
                        self._on_switch_group(new_gid)
                    self._publish(
                        AutoPilotSwitchProgress(
                            symbol=sym,
                            timeframe=event.timeframe,
                            target_group_id="",
                            target_group_name="",
                            regime=event.regime,
                            streak=0,
                            required_candles=landing_req,
                            blocked_by_open_position=False,
                        )
                    )
                    self._publish(
                        AutoPilotGroupSwitched(
                            symbol=sym,
                            timeframe=event.timeframe,
                            previous_group_id=event.group_id,
                            new_group_id=new_gid,
                            new_group_name=new_name,
                            reason=landing_reason,
                        )
                    )
                    self._on_note(f"AUTO CAMBIO · {new_name} — {landing_reason}")
                    return

            if not event.is_candle_closed:
                return
            validated_ids = self._validated_groups_for(sym, event.timeframe)
            with self._lock:
                if sym in self._state.sl_cooldown_by_symbol:
                    rem_cd = self._state.sl_cooldown_by_symbol[sym] - 1
                    if rem_cd <= 0:
                        self._state.sl_cooldown_by_symbol.pop(sym, None)
                    else:
                        self._state.sl_cooldown_by_symbol[sym] = rem_cd
                if not self._state.enabled:
                    return
                cfg = self._cfg
                has_open = sym in self._paper.open_positions
                market = self._paper.market
                new_gid, switch_reason = evaluate_playbook_switch(
                    state=self._state,
                    current_group_id=event.group_id,
                    new_regime=event.regime,
                    market=market,
                    timeframe=event.timeframe,
                    has_open_position=has_open,
                    config=cfg,
                    groups_metadata=self._groups_metadata,
                    validated_group_ids=validated_ids,
                )
                streak_now = self._state.pending_regime_streak
                req_now = max(1, cfg.hysteresis_candles)
                allow_sw = cfg.allow_playbook_switch
                open_syms = frozenset(self._paper.open_positions.keys())
                trigger_asset_scan = False
                if cfg.allow_asset_rotation and len(open_syms) < max(1, cfg.max_open_positions):
                    # Si el par actual ya tiene operación abierta (vigilada en 2º plano) o está VOLATILE,
                    # avanzamos más rápido hacia otro par libre sin desperdiciar tiempo de espera.
                    step = 2 if (has_open or (event.regime or "").lower() == "volatile") else 1
                    if self._state.idle_symbol != sym:
                        self._state.idle_symbol = sym
                        self._state.idle_closed_candles = step
                    else:
                        self._state.idle_closed_candles += step
                    if self._state.idle_closed_candles >= max(2, cfg.asset_idle_candles):
                        self._state.idle_closed_candles = 0
                        trigger_asset_scan = True
                else:
                    self._state.idle_symbol = sym
                    self._state.idle_closed_candles = 0
            if new_gid is not None:
                meta_by_id = {g.id: g for g in self._groups_metadata}
                new_name = meta_by_id[new_gid].name if new_gid in meta_by_id else new_gid
                if self._on_switch_group is not None:
                    self._on_switch_group(new_gid)
                self._publish(
                    AutoPilotSwitchProgress(
                        symbol=sym,
                        timeframe=event.timeframe,
                        target_group_id="",
                        target_group_name="",
                        regime=event.regime,
                        streak=0,
                        required_candles=req_now,
                        blocked_by_open_position=False,
                    )
                )
                self._publish(
                    AutoPilotGroupSwitched(
                        symbol=sym,
                        timeframe=event.timeframe,
                        previous_group_id=event.group_id,
                        new_group_id=new_gid,
                        new_group_name=new_name,
                        reason=switch_reason,
                    )
                )
                self._on_note(f"AUTO CAMBIO · {new_name} — {switch_reason}")
            elif allow_sw:
                candidate = select_playbook_for_regime(
                    new_regime=event.regime,
                    market=market,
                    timeframe=event.timeframe,
                    groups_metadata=self._groups_metadata,
                    validated_group_ids=validated_ids,
                )
                if candidate is not None and candidate[0] != event.group_id:
                    self._publish(
                        AutoPilotSwitchProgress(
                            symbol=sym,
                            timeframe=event.timeframe,
                            target_group_id=candidate[0],
                            target_group_name=candidate[1],
                            regime=event.regime,
                            streak=0 if has_open else min(streak_now, req_now),
                            required_candles=req_now,
                            blocked_by_open_position=has_open,
                        )
                    )
                else:
                    self._publish(
                        AutoPilotSwitchProgress(
                            symbol=sym,
                            timeframe=event.timeframe,
                            target_group_id="",
                            target_group_name="",
                            regime=event.regime,
                            streak=0,
                            required_candles=req_now,
                            blocked_by_open_position=False,
                        )
                    )
            if trigger_asset_scan and self._on_request_asset_scan is not None:
                self._on_request_asset_scan(sym, event.timeframe, market, open_syms)
            return

        if isinstance(event, SignalConfirmed):
            with self._lock:
                if not self._state.enabled:
                    return
                cfg = self._cfg
                consec = self._state.consecutive_losses
            sig = event.signal
            sym = sig.symbol.upper()
            if sig.side is None or sym in self._paper.open_positions:
                return

            ctx = self._last_ctx.get(sym)
            gid = ctx.group_id if ctx is not None else "impulso_rapido"
            score: SignalScore | None = self._learning.last_score_for(sym, sig.timeframe)
            if score is None:
                score = self._learning.score_confirmed_signal(sig, ctx)
            drift = self._last_drift.get((sym, sig.timeframe)) or self._learning.drift_status_for(
                sym, sig.timeframe
            )

            # Calcular SL/TP estructurales + fricción neta + obstáculos + exactitud de tick_size
            ind = sig.indicators
            atr = float(ind.get("atr", 0.0))
            atr_pct = (atr / sig.price) * 100.0 if (sig.price > 0.0 and atr > 0.0) else 0.0
            hist_hint = self._journal.historical_risk_hint_for(
                symbol=sym,
                timeframe=sig.timeframe,
                strategy_group_id=gid,
            )
            rec = recommend_trade_levels(
                side=sig.side,
                entry_price=sig.price,
                atr=atr,
                atr_pct=atr_pct,
                regime=ctx.regime if ctx is not None else "unknown",
                mtf_trend=ctx.mtf_direction if ctx is not None else "neutral",
                relative_volume=float(ind.get("volume_ratio", 1.0)),
                has_real_volume=(self._paper.market is MarketType.CRYPTO),
                strategy_group_id=gid,
                timeframe=sig.timeframe,
                historical_hint=hist_hint,
            )
            sl_chosen = rec.sl_price
            tp_chosen = rec.tp_price
            level_note = ""
            if atr > 0.0:
                broker_rules = getattr(self._paper, "broker_rules", None)
                spec_tick = 0.0
                if hasattr(self._paper, "spec_for"):
                    try:
                        spec_tick = float(self._paper.spec_for(sym, self._paper.market, sig.price).tick_size)
                    except Exception:
                        spec_tick = 0.0
                eff_fee = (
                    float(getattr(broker_rules, "fee_bps_per_side", cfg.fee_bps_per_side))
                    if self._paper.market is MarketType.CRYPTO
                    else 0.0
                )
                eff_spread = float(getattr(broker_rules, "spread_bps", cfg.spread_bps))
                eff_min_sl = float(getattr(broker_rules, "min_sl_pct", 0.15))
                piv_sl = ind.get("last_pivot_low") if sig.side is Side.BUY else ind.get("last_pivot_high")
                piv_obs = ind.get("last_pivot_high") if sig.side is Side.BUY else ind.get("last_pivot_low")
                c_ext = ind.get("candle_low") if sig.side is Side.BUY else ind.get("candle_high")
                bb_ext = ind.get("bb_lower") if sig.side is Side.BUY else ind.get("bb_upper")
                bb_mid_v = ind.get("bb_mid")
                struct = compute_structural_sl_tp(
                    side=sig.side,
                    entry_price=sig.price,
                    atr=atr,
                    strategy_group_id=gid,
                    regime=ctx.regime if ctx is not None else "unknown",
                    structural_sl_anchor=float(piv_sl) if piv_sl else None,
                    candle_extreme=float(c_ext) if c_ext else None,
                    bb_mid=float(bb_mid_v) if bb_mid_v else None,
                    bb_extreme=float(bb_ext) if bb_ext else None,
                    obstacle_price=float(piv_obs) if piv_obs else None,
                    min_sl_pct=eff_min_sl,
                    fee_bps_per_side=eff_fee,
                    spread_bps=eff_spread,
                    tick_size=spec_tick,
                    target_net_rr=rec.rr_reward if hist_hint is not None else None,
                    fallback_sl_atr_mult=rec.sl_atr_mult,
                    enforce_obstacle_rejection=True,
                )
                if not struct.accepted:
                    skip_msg = struct.note or f"AUTO NIVELES · Entrada rechazada en {sym}"
                    ts_dt = datetime.fromtimestamp(sig.timestamp_ms / 1000.0, tz=UTC)
                    self._shadow.record_rejected(
                        symbol=sym,
                        timeframe=sig.timeframe,
                        strategy_group_id=gid,
                        side=sig.side,
                        entry_price=sig.price,
                        stop_loss=rec.sl_price,
                        take_profit=rec.tp_price,
                        probability_tp=score.probability_tp,
                        rejection_reason=skip_msg,
                        regime=ctx.regime if ctx is not None else "",
                        session=classify_market_session(ts_dt),
                        mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
                        opened_at=ts_dt,
                    )
                    self._publish(
                        AutoPilotSignalSkipped(
                            symbol=sym,
                            timeframe=sig.timeframe,
                            reason=skip_msg,
                            open_count=len(self._paper.open_positions),
                            max_open=max(1, int(cfg.max_open_positions)),
                            category="levels",
                        )
                    )
                    self._on_note(skip_msg)
                    return
                sl_chosen = struct.stop_loss
                tp_chosen = struct.take_profit
                level_note = f" · {struct.note}"

            open_map = self._paper.open_positions
            open_total = len(open_map)
            same_side_total = sum(
                1
                for t_op in open_map.values()
                if t_op.market is self._paper.market and t_op.side is sig.side
            )
            with self._lock:
                cd_rem = self._state.sl_cooldown_by_symbol.get(sym, 0)
            enriched_ind = dict(sig.indicators)
            funding_bps = float(enriched_ind.get("funding_rate_bps", 0.0))
            if (
                cfg.futures_context_enabled
                and self._paper.market is MarketType.CRYPTO
                and self._futures_context is not None
            ):
                fut_snap = self._futures_context.get_cached_context(sym)
                if fut_snap is not None:
                    if fut_snap.funding_rate is not None:
                        funding_bps = fut_snap.funding_rate_bps
                        enriched_ind["funding_rate_bps"] = round(funding_bps, 4)
                    if fut_snap.oi_change_pct is not None:
                        enriched_ind["oi_change_pct"] = round(float(fut_snap.oi_change_pct), 4)
                    if fut_snap.taker_buy_ratio is not None:
                        enriched_ind["taker_imbalance"] = round(fut_snap.taker_imbalance_for(sig.side), 4)

            decision = evaluate_autopilot_entry(
                score=score,
                stop_loss=sl_chosen,
                take_profit=tp_chosen,
                config=cfg,
                drift=drift,
                consecutive_losses=consec,
                open_positions_count=open_total,
                entry_price=sig.price,
                market=self._paper.market,
                same_side_open_count=same_side_total,
                side_label=sig.side.value.upper(),
                sl_cooldown_remaining=cd_rem,
                symbol=sym,
                timeframe=sig.timeframe,
                regime=ctx.regime if ctx is not None else "",
                mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
                funding_rate_bps=funding_bps,
            )
            if decision.action == "BRAKED":
                self._trigger_brake(decision.reason)
                return

            if decision.allow_entry and decision.action == "EXECUTE_PAPER":
                # Consultar aviso de alta confianza del Auxiliar Chartista (O(1), nunca bloquea 4/4)
                chartist_align: ChartistAlignment = "NEUTRAL"
                adv_note = ""
                adv_provider = self._chartist_advisory_provider
                if adv_provider is not None:
                    adv = adv_provider(sym, sig.timeframe)
                    if adv is not None and adv.high_confidence:
                        adv_dir = "COMPRA" if adv.direction is Side.BUY else "VENTA"
                        if adv.direction is sig.side:
                            chartist_align = "SUPPORT"
                            adv_note = (
                                f" · Confluencia Auxiliar Chartista ({adv.pattern_name} "
                                f"{adv_dir} {adv.probability_tp * 100:.0f}%)"
                            )
                            self._publish(
                                ChartistNotice(
                                    symbol=sym,
                                    timeframe=sig.timeframe,
                                    pattern_id=adv.pattern_id,
                                    kind="advisory",
                                    message=(
                                        f"[Auxiliar Chartista] Confirma {adv_dir} del sistema principal: "
                                        f"{adv.pattern_name} ({adv.probability_tp * 100:.0f}%, "
                                        f"E[R] {adv.net_expectancy_r:+.2f}R)."
                                    ),
                                    side=sig.side,
                                )
                            )
                        else:
                            chartist_align = "CONTRADICT"
                            adv_note = (
                                f" · ⚠ Auxiliar Chartista advierte {adv_dir} ({adv.pattern_name} "
                                f"{adv.probability_tp * 100:.0f}%)"
                            )
                            self._publish(
                                ChartistNotice(
                                    symbol=sym,
                                    timeframe=sig.timeframe,
                                    pattern_id=adv.pattern_id,
                                    kind="advisory",
                                    message=(
                                        f"[Auxiliar Chartista] ⚠ Advierte señal contraria ({adv_dir} "
                                        f"{adv.pattern_name} {adv.probability_tp * 100:.0f}%) frente a "
                                        f"entrada {sig.side.value.upper()} del sistema; riesgo cauteloso 0.75×."
                                    ),
                                    side=adv.direction,
                                )
                            )

                # Mejora 3: Riesgo Dinámico por Convicción + Control de Drawdown + Techo vivo 4.0%
                eff_fee_d = cfg.fee_bps_per_side if self._paper.market is MarketType.CRYPTO else 0.0
                _fp_d, fr_d = compute_friction_r(
                    sig.price,
                    decision.stop_loss,
                    fee_bps_per_side=eff_fee_d,
                    spread_bps=cfg.spread_bps,
                )
                dyn = compute_dynamic_risk_pct(
                    base_risk_pct=self._paper.base_risk_pct,
                    is_warmup=(score.source == "warmup"),
                    is_drift=(drift is not None and drift.state == "DRIFT_DETECTED"),
                    probability_tp=score.probability_tp,
                    expected_r_net=(score.expected_r - fr_d),
                    mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
                    chartist_alignment=chartist_align,
                    taker_imbalance=float(enriched_ind.get("taker_imbalance", 0.0)),
                    oi_change_pct=float(enriched_ind.get("oi_change_pct", 0.0)),
                    consecutive_losses=consec,
                    open_live_risk_pct=self._paper.open_live_risk_pct,
                    config=DynamicRiskConfig(
                        enabled=cfg.dynamic_risk_enabled,
                        min_risk_pct=cfg.min_dynamic_risk_pct,
                        max_risk_pct=cfg.max_dynamic_risk_pct,
                        max_total_open_risk_pct=cfg.max_total_open_risk_pct,
                    ),
                )
                if not dyn.accepted:
                    skip_msg = f"AUTO RIESGO · {dyn.reject_reason}"
                    ts_dt = datetime.fromtimestamp(sig.timestamp_ms / 1000.0, tz=UTC)
                    self._shadow.record_rejected(
                        symbol=sym,
                        timeframe=sig.timeframe,
                        strategy_group_id=gid,
                        side=sig.side,
                        entry_price=sig.price,
                        stop_loss=decision.stop_loss,
                        take_profit=decision.take_profit,
                        probability_tp=score.probability_tp,
                        rejection_reason=skip_msg,
                        regime=ctx.regime if ctx is not None else "",
                        session=classify_market_session(ts_dt),
                        mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
                        opened_at=ts_dt,
                        indicators_snapshot=enriched_ind,
                    )
                    self._publish(
                        AutoPilotSignalSkipped(
                            symbol=sym,
                            timeframe=sig.timeframe,
                            reason=skip_msg,
                            open_count=open_total,
                            max_open=max(1, int(cfg.max_open_positions)),
                            category="risk_cap",
                        )
                    )
                    self._on_note(skip_msg)
                    return

                eff_risk_mult = dyn.multiplier
                sizing_note = dyn.summary
                enriched_ind["effective_risk_pct"] = dyn.effective_risk_pct
                enriched_ind["risk_multiplier"] = eff_risk_mult

                opened = self._paper.open_autopilot_trade(
                    symbol=sym,
                    timeframe=sig.timeframe,
                    side=sig.side,
                    entry_price=sig.price,
                    stop_loss=decision.stop_loss,
                    take_profit=decision.take_profit,
                    risk_multiplier=eff_risk_mult,
                    indicators_snapshot=enriched_ind,
                    strategy_group_id=gid,
                    regime=ctx.regime if ctx is not None else "",
                    mtf_trend=ctx.mtf_direction if ctx is not None else "",
                    mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
                    sizing_reason=sizing_note,
                )
                if opened is None:
                    # Regla de broker rechazó la orden -> alerta clara + Modo Sombra (no perder estadística)
                    broker_reason = self._paper.last_rejection_reason or "BROKER: orden rechazada"
                    skip_msg = f"AUTO BROKER · Orden rechazada ({sym}): {broker_reason}"
                    ts_dt = datetime.fromtimestamp(sig.timestamp_ms / 1000.0, tz=UTC)
                    self._shadow.record_rejected(
                        symbol=sym,
                        timeframe=sig.timeframe,
                        strategy_group_id=gid,
                        side=sig.side,
                        entry_price=sig.price,
                        stop_loss=decision.stop_loss,
                        take_profit=decision.take_profit,
                        probability_tp=score.probability_tp,
                        rejection_reason=skip_msg,
                        regime=ctx.regime if ctx is not None else "",
                        session=classify_market_session(ts_dt),
                        mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
                        opened_at=ts_dt,
                    )
                    self._publish(
                        AutoPilotSignalSkipped(
                            symbol=sym,
                            timeframe=sig.timeframe,
                            reason=skip_msg,
                            open_count=open_total,
                            max_open=max(1, int(cfg.max_open_positions)),
                            category="broker",
                        )
                    )
                    self._on_note(skip_msg)
                    return

                with self._lock:
                    self._state.idle_symbol = sym
                    self._state.idle_closed_candles = 0
                self._on_note(
                    f"Auto (Paper) abrió {sig.side.value.upper()} {sym}: {decision.reason} · {sizing_note}{level_note}{adv_note}"
                )
                # La operación recién abierta queda vigilada en 2º plano (OpenPositionsPricePoller):
                # si todavía queda cupo global libre, buscar de inmediato otro par libre operable.
                open_after = frozenset(self._paper.open_positions.keys())
                if (
                    cfg.allow_asset_rotation
                    and self._on_request_asset_scan is not None
                    and len(open_after) < max(1, cfg.max_open_positions)
                ):
                    self._on_request_asset_scan(sym, sig.timeframe, self._paper.market, open_after)
                return

            # Rechazada (por cupo, fricción, correlación, cooldown o probabilidad) -> Modo Sombra
            cat = decision.skip_category or "score"
            if cat == "cap":
                skip_msg = f"Auto omitió señal en {sym}: {decision.reason}"
            elif cat == "friction":
                skip_msg = f"AUTO FRICCIÓN · {decision.reason}"
            elif cat == "correlation":
                skip_msg = f"AUTO CORRELACIÓN · {decision.reason}"
            elif cat == "cooldown":
                skip_msg = f"AUTO COOLDOWN · {decision.reason}"
            elif cat == "mtf":
                skip_msg = f"AUTO MTF · {decision.reason}"
            elif cat == "futures":
                skip_msg = f"AUTO FUTUROS · {decision.reason}"
            else:
                skip_msg = f"Modo Sombra ({sym} {sig.timeframe}): {decision.reason}"
            ts_dt = datetime.fromtimestamp(sig.timestamp_ms / 1000.0, tz=UTC)
            self._shadow.record_rejected(
                symbol=sym,
                timeframe=sig.timeframe,
                strategy_group_id=gid,
                side=sig.side,
                entry_price=sig.price,
                stop_loss=decision.stop_loss,
                take_profit=decision.take_profit,
                probability_tp=score.probability_tp,
                rejection_reason=skip_msg,
                regime=ctx.regime if ctx is not None else "",
                session=classify_market_session(ts_dt),
                mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
                opened_at=ts_dt,
                indicators_snapshot=enriched_ind,
            )
            if cat in ("cap", "friction", "correlation", "cooldown", "mtf", "futures"):
                self._publish(
                    AutoPilotSignalSkipped(
                        symbol=sym,
                        timeframe=sig.timeframe,
                        reason=skip_msg,
                        open_count=open_total,
                        max_open=max(1, int(cfg.max_open_positions)),
                        category=cat,
                    )
                )
            self._on_note(skip_msg)
            # Si el bloqueo fue por cooldown tras SL y queda cupo libre, rotar a otro par libre
            if (
                cat == "cooldown"
                and cfg.allow_asset_rotation
                and self._on_request_asset_scan is not None
                and open_total < max(1, int(cfg.max_open_positions))
            ):
                self._on_request_asset_scan(
                    sym,
                    sig.timeframe,
                    self._paper.market,
                    frozenset(open_map.keys()),
                )

    def propose_external_order(
        self,
        *,
        symbol: str,
        timeframe: str,
        pattern_id: str,
        side: Side,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        score: SignalScore,
        timestamp_ms: int,
        regime: str = "",
        mtf_trend: str = "",
        mtf_aligned: bool | None = None,
        indicators_snapshot: dict[str, float] | None = None,
    ) -> tuple[bool, str]:
        """Puerta única de ejecución para módulos auxiliares (ej. Auxiliar Chartista VALIDADO_ACTIVO).

        Aplica TODOS los candados del Bloque 1: Auto activo/no frenado, máx 1 operación por símbolo,
        cupo global, cooldown tras SL, correlación mismo lado, Anti-Fricción y reglas reales de broker.
        """
        sym = symbol.upper()
        with self._lock:
            if not self._state.enabled:
                return False, "Auto (Solo Paper) apagado o frenado"
            if self._state.braked:
                return False, f"Auto FRENADO: {self._state.brake_reason}"
            cfg = self._cfg
            consec = self._state.consecutive_losses
            cd_rem = self._state.sl_cooldown_by_symbol.get(sym, 0)
            drift = self._last_drift.get((sym, timeframe))

        open_map = self._paper.open_positions
        if sym in open_map:
            return False, f"ya existe operación abierta en {sym} (máx. 1 por símbolo)"

        open_total = len(open_map)
        same_side_total = sum(
            1
            for t_op in open_map.values()
            if t_op.market is self._paper.market and t_op.side is side
        )

        ext_ind = dict(indicators_snapshot or {})
        ext_funding_bps = float(ext_ind.get("funding_rate_bps", 0.0))
        if (
            cfg.futures_context_enabled
            and self._paper.market is MarketType.CRYPTO
            and self._futures_context is not None
        ):
            fut_ext = self._futures_context.get_cached_context(sym)
            if fut_ext is not None:
                if fut_ext.funding_rate is not None:
                    ext_funding_bps = fut_ext.funding_rate_bps
                    ext_ind["funding_rate_bps"] = round(ext_funding_bps, 4)
                if fut_ext.oi_change_pct is not None:
                    ext_ind["oi_change_pct"] = round(float(fut_ext.oi_change_pct), 4)
                if fut_ext.taker_buy_ratio is not None:
                    ext_ind["taker_imbalance"] = round(fut_ext.taker_imbalance_for(side), 4)

        decision = evaluate_autopilot_entry(
            score=score,
            stop_loss=stop_loss,
            take_profit=take_profit,
            config=cfg,
            drift=drift,
            consecutive_losses=consec,
            open_positions_count=open_total,
            entry_price=entry_price,
            market=self._paper.market,
            same_side_open_count=same_side_total,
            side_label=side.value.upper(),
            sl_cooldown_remaining=cd_rem,
            symbol=sym,
            timeframe=timeframe,
            regime=regime,
            mtf_aligned=mtf_aligned,
            funding_rate_bps=ext_funding_bps,
        )
        if decision.action == "BRAKED":
            self._trigger_brake(decision.reason)
            return False, decision.reason

        if not (decision.allow_entry and decision.action == "EXECUTE_PAPER"):
            return False, decision.reason

        eff_fee_e = cfg.fee_bps_per_side if self._paper.market is MarketType.CRYPTO else 0.0
        _fp_e, fr_e = compute_friction_r(
            entry_price,
            decision.stop_loss,
            fee_bps_per_side=eff_fee_e,
            spread_bps=cfg.spread_bps,
        )
        dyn_ext = compute_dynamic_risk_pct(
            base_risk_pct=self._paper.base_risk_pct,
            is_warmup=(score.source == "warmup"),
            is_drift=(drift is not None and drift.state == "DRIFT_DETECTED"),
            probability_tp=score.probability_tp,
            expected_r_net=(score.expected_r - fr_e),
            mtf_aligned=mtf_aligned,
            chartist_alignment="SUPPORT",
            taker_imbalance=float(ext_ind.get("taker_imbalance", 0.0)),
            oi_change_pct=float(ext_ind.get("oi_change_pct", 0.0)),
            consecutive_losses=consec,
            open_live_risk_pct=self._paper.open_live_risk_pct,
            config=DynamicRiskConfig(
                enabled=cfg.dynamic_risk_enabled,
                min_risk_pct=cfg.min_dynamic_risk_pct,
                max_risk_pct=cfg.max_dynamic_risk_pct,
                max_total_open_risk_pct=cfg.max_total_open_risk_pct,
            ),
        )
        if not dyn_ext.accepted:
            return False, f"AUTO RIESGO · {dyn_ext.reject_reason}"

        ext_ind["effective_risk_pct"] = dyn_ext.effective_risk_pct
        ext_ind["risk_multiplier"] = dyn_ext.multiplier

        opened = self._paper.open_autopilot_trade(
            symbol=sym,
            timeframe=timeframe,
            side=side,
            entry_price=entry_price,
            stop_loss=decision.stop_loss,
            take_profit=decision.take_profit,
            risk_multiplier=dyn_ext.multiplier,
            indicators_snapshot=ext_ind,
            strategy_group_id=pattern_id,
            regime=regime,
            mtf_trend=mtf_trend,
            mtf_aligned=mtf_aligned,
            sizing_reason=dyn_ext.summary,
        )
        if opened is None:
            return False, self._paper.last_rejection_reason or "BROKER: orden rechazada"

        with self._lock:
            self._state.idle_symbol = sym
            self._state.idle_closed_candles = 0
        self._on_note(
            f"[Auxiliar Chartista] Auto (Paper) abrió {side.value.upper()} {sym} ({pattern_id})."
        )
        return True, "Ejecutada en Paper"
