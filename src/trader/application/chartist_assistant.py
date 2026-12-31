"""Orquestador del Auxiliar Chartista: Cuarentena Sombra, paridad de broker y ascenso/descenso."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from trader.application.autopilot_service import AutoPilotService
from trader.application.learning_service import LearningService
from trader.application.paper_trader import PaperTrader
from trader.application.shadow_tracker import ShadowTracker
from trader.domain.analysis.chartist import (
    CHARTIST_PATTERN_IDS,
    CHARTIST_PATTERN_NAMES,
    ChartistDetectorEngine,
    ChartistSignal,
    is_chartist_pattern,
)
from trader.domain.events import (
    CandleUpdated,
    ChartistNotice,
    ChartistThoughtUpdated,
    DriftStatusUpdated,
    PaperTradeClosed,
    ShadowTradeResolved,
    StrategyContextUpdated,
)
from trader.domain.journal.context import classify_market_session
from trader.domain.learning.chartist_lifecycle import (
    ChartistAdvisory,
    ChartistLifecycleConfig,
    ChartistLifecycleState,
    ChartistPatternStatus,
    DirectionalPatternEdge,
    evaluate_chartist_advisory,
    evaluate_chartist_lifecycle,
    evaluate_directional_edge,
)
from trader.domain.learning.models import DriftStatus, SignalFeatures
from trader.domain.learning.overlap import collapse_shadow_trades
from trader.domain.models import MarketType, Side
from trader.ports.storage import StorageRepository


class ChartistAssistantService:
    """Módulo auxiliar independiente que reconoce patrones al cierre de vela (0 µs intravela).

    Reglas:
    - Jamás bloquea, vota ni modifica los Playbooks 4/4 del sistema principal.
    - Cuarentena obligatoria (`SHADOW_ONLY`) hasta demostrar ventaja estadística neta real.
    - Toda señal valida niveles 1:1 con `PaperTrader.validate_order()` (reglas reales de broker).
    - Solo propone órdenes al ejecutor central (`AutoPilotService.propose_external_order`) cuando
      el patrón está en `VALIDADO_ACTIVO` y `allow_execution=True`.
    """

    def __init__(
        self,
        *,
        paper_trader: PaperTrader,
        autopilot: AutoPilotService,
        learning: LearningService,
        shadow_tracker: ShadowTracker,
        repo: StorageRepository,
        publish: Callable[[object], None] | None = None,
        enabled: bool = True,
        allow_execution: bool = False,
        lifecycle_config: ChartistLifecycleConfig | None = None,
    ) -> None:
        self._paper = paper_trader
        self._autopilot = autopilot
        self._learning = learning
        self._shadow = shadow_tracker
        self._repo = repo
        self._publish = publish or (lambda _evt: None)
        self._lifecycle_cfg = lifecycle_config or ChartistLifecycleConfig()

        self._lock = threading.RLock()
        self.enabled: bool = bool(enabled)
        self.allow_execution: bool = bool(allow_execution)
        self._detectors: dict[tuple[str, str], ChartistDetectorEngine] = {}
        self._states: dict[tuple[MarketType, str, str], ChartistLifecycleState] = {}
        self._statuses: dict[tuple[MarketType, str, str], ChartistPatternStatus] = {}
        self._last_ctx: dict[str, StrategyContextUpdated] = {}
        self._pattern_drift: dict[tuple[MarketType, str, str], str] = {}
        self._closed_candles_seen: dict[tuple[str, str], int] = {}
        self._active_pair: tuple[str, str, MarketType] | None = None
        self._last_active_pair: tuple[str, str, MarketType] | None = None
        self._active_advisories: dict[tuple[str, str], ChartistAdvisory] = {}

    def set_active_pair(self, symbol: str, timeframe: str, market: MarketType) -> None:
        """Sincroniza de inmediato al Auxiliar con el par/temporalidad activo del sistema (manual o AUTO PAR).

        Descarta cualquier vela o historial rezagado de criptos/pares anteriores que el sistema ya dejó.
        """
        sym = symbol.upper()
        with self._lock:
            self._active_pair = (sym, timeframe, market)
            self._last_active_pair = (sym, timeframe, market)
            # Limpiar avisos viejos de otros pares para evitar fugas tras cambio de activo
            for k in [k for k in self._active_advisories if k != (sym, timeframe)]:
                self._active_advisories.pop(k, None)
        self.publish_thought(
            sym,
            timeframe,
            market,
            thought=f"Siguiendo a {sym} {timeframe} · sincronizando velas con el sistema...",
            last_kind="idle",
            refresh_lifecycle=True,
        )

    def _is_active_pair(self, symbol: str, timeframe: str) -> bool:
        with self._lock:
            if self._active_pair is None:
                return True
            return self._active_pair[0] == symbol.upper() and self._active_pair[1] == timeframe

    def update_settings(
        self,
        *,
        enabled: bool,
        allow_execution: bool,
        min_probability: float | None = None,
    ) -> None:
        with self._lock:
            self.enabled = bool(enabled)
            self.allow_execution = bool(allow_execution)
            if min_probability is not None:
                self._lifecycle_cfg = ChartistLifecycleConfig(
                    min_samples_promote=self._lifecycle_cfg.min_samples_promote,
                    min_net_expectancy_r=self._lifecycle_cfg.min_net_expectancy_r,
                    min_probability_tp=max(0.35, min(0.85, float(min_probability))),
                    rolling_demote_window=self._lifecycle_cfg.rolling_demote_window,
                    min_recent_for_demote=self._lifecycle_cfg.min_recent_for_demote,
                )
            active = self._last_active_pair
        if active is not None:
            self.publish_thought(active[0], active[1], active[2])

    def _validated_names_for(self, market: MarketType, timeframe: str) -> tuple[str, ...]:
        names: list[str] = []
        for pid in CHARTIST_PATTERN_IDS:
            st = self.pattern_state(market, timeframe, pid)
            if st == "VALIDADO_ACTIVO":
                names.append(CHARTIST_PATTERN_NAMES.get(pid, pid))
        return tuple(names)

    def _count_chartist_shadows(self, market: MarketType, timeframe: str) -> int:
        shadows = self._repo.list_shadow_trades(timeframe=timeframe, resolved_only=False, limit=500)
        count = 0
        for sh in shadows:
            if not is_chartist_pattern(sh.strategy_group_id):
                continue
            sh_sym = sh.symbol.upper()
            is_crypto = sh_sym.endswith(("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")) and len(sh_sym) > 4
            sh_mkt = MarketType.CRYPTO if is_crypto else MarketType.FOREX
            if sh_mkt is market:
                count += 1
        return count

    def publish_thought(
        self,
        symbol: str,
        timeframe: str,
        market: MarketType,
        *,
        thought: str | None = None,
        last_kind: str = "idle",
        refresh_lifecycle: bool = False,
    ) -> None:
        """Publica el pensamiento actual del Auxiliar para la tarjeta izquierda (0 µs intravela)."""
        sym = symbol.upper()
        if refresh_lifecycle:
            for pid in CHARTIST_PATTERN_IDS:
                self.evaluate_pattern_lifecycle(market, timeframe, pid, symbol_for_notice=sym)
        with self._lock:
            self._last_active_pair = (sym, timeframe, market)
            en = self.enabled
            allow_ex = self.allow_execution
            seen = self._closed_candles_seen.get((sym, timeframe), 0)
        validated = self._validated_names_for(market, timeframe)
        sh_count = self._count_chartist_shadows(market, timeframe)
        if not en:
            badge = "OFF"
            txt = "Desactivado en Configuración."
            kind_eff = "idle"
        else:
            badge = "AVISO" if last_kind == "advisory" else ("PAPER" if allow_ex else "SOMBRA")
            kind_eff = last_kind
            if thought:
                txt = thought
            elif seen == 0:
                txt = f"Escuchando {sym} {timeframe} · esperando cierre de vela para evaluar {len(CHARTIST_PATTERN_IDS)} patrones."
            else:
                txt = f"Vela #{seen} cerrada ({sym} {timeframe}): sin patrón claro; esperando próximo cierre."
        self._publish(
            ChartistThoughtUpdated(
                symbol=sym,
                timeframe=timeframe,
                enabled=en,
                allow_execution=allow_ex,
                status_badge=badge,
                validated_patterns=validated,
                thought=txt,
                last_kind=kind_eff,
                candles_seen=seen,
                shadow_count=sh_count,
            )
        )

    def pattern_state(
        self,
        market: MarketType,
        timeframe: str,
        pattern_id: str,
    ) -> ChartistLifecycleState:
        with self._lock:
            return self._states.get((market, timeframe, pattern_id), "SHADOW_ONLY")

    def pattern_status(
        self,
        market: MarketType,
        timeframe: str,
        pattern_id: str,
    ) -> ChartistPatternStatus | None:
        with self._lock:
            return self._statuses.get((market, timeframe, pattern_id))

    def get_active_advisory(
        self,
        symbol: str,
        timeframe: str,
        *,
        max_age_candles: int = 2,
    ) -> ChartistAdvisory | None:
        """Devuelve en O(1) el aviso chartista de alta confianza vigente para (symbol, timeframe)."""
        key = (symbol.upper(), timeframe)
        with self._lock:
            if not self.enabled:
                return None
            adv = self._active_advisories.get(key)
            if adv is None or not adv.high_confidence:
                return None
            cur_seq = self._closed_candles_seen.get(key, 0)
            age = cur_seq - adv.candle_seq
            if age < 0 or age > max(0, int(max_age_candles)):
                return None
            return adv

    @staticmethod
    def _compute_market_alignment(
        sig: ChartistSignal,
        ctx: StrategyContextUpdated | None,
    ) -> bool | None:
        """Determina si la dirección del patrón (COMPRA/VENTA) va a favor del sesgo del mercado."""
        if ctx is not None and ctx.mtf_direction:
            mtf_l = ctx.mtf_direction.strip().lower()
            if mtf_l in ("alcista", "bullish", "up", "buy"):
                return sig.direction is Side.BUY
            if mtf_l in ("bajista", "bearish", "down", "sell"):
                return sig.direction is Side.SELL
        return sig.mtf_aligned

    def _collect_directional_edge(
        self,
        market: MarketType,
        timeframe: str,
        pattern_id: str,
        side: Side,
    ) -> DirectionalPatternEdge:
        """Evalúa el historial neto separado para COMPRA vs VENTA de este patrón."""
        shadows = collapse_shadow_trades(
            self._repo.list_shadow_trades(
                timeframe=timeframe,
                resolved_only=True,
                limit=250,
            ),
            by_pattern=True,
        )
        side_rs: list[float] = []
        for sh in shadows:
            if sh.strategy_group_id != pattern_id or sh.r_multiple is None or sh.side is not side:
                continue
            sh_sym = sh.symbol.upper()
            is_crypto = sh_sym.endswith(("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")) and len(sh_sym) > 4
            sh_mkt = MarketType.CRYPTO if is_crypto else MarketType.FOREX
            if sh_mkt is market:
                side_rs.append(float(sh.r_multiple))

        today = datetime.now(tz=UTC).date()
        recent_trades = self._repo.list_trades_range(today - timedelta(days=90), today)
        for t in recent_trades:
            if (
                t.closed_at is not None
                and t.r_multiple is not None
                and t.market is market
                and t.timeframe == timeframe
                and t.strategy_group_id == pattern_id
                and t.side is side
                and t.origin not in ("gym", "self_study", "backtest")
            ):
                side_rs.append(float(t.r_multiple))

        with self._lock:
            cfg = self._lifecycle_cfg
        return evaluate_directional_edge(
            side=side,
            side_net_rs=tuple(side_rs),
            config=cfg,
        )

    def set_pattern_drift_state(
        self,
        market: MarketType,
        timeframe: str,
        pattern_id: str,
        drift_state: str,
    ) -> None:
        """Permite inyectar o actualizar el estado de Drift de un patrón y re-evaluar descenso."""
        with self._lock:
            self._pattern_drift[(market, timeframe, pattern_id)] = drift_state.upper()
        self.evaluate_pattern_lifecycle(market, timeframe, pattern_id)

    def _detector_for(self, symbol: str, timeframe: str) -> ChartistDetectorEngine:
        key = (symbol.upper(), timeframe)
        with self._lock:
            det = self._detectors.get(key)
            if det is None:
                det = ChartistDetectorEngine()
                self._detectors[key] = det
            return det

    def warmup_history(self, symbol: str, timeframe: str, candles: list[object]) -> int:
        """Pre-calienta el detector causal con las velas cerradas históricas (sin disparar alertas viejas).

        Evita que el Auxiliar quede ciego las primeras 14 velas esperando calcular ATR(14) y SwingDetector.
        """
        from trader.domain.models import Candle

        closed = sorted(
            (c for c in candles if isinstance(c, Candle) and c.is_closed),
            key=lambda c: c.open_time_ms,
        )
        if not closed:
            return 0
        sym = symbol.upper()
        if not self._is_active_pair(sym, timeframe):
            return 0
        key = (sym, timeframe)
        det = ChartistDetectorEngine()
        last_sigs: list[ChartistSignal] = []
        for idx, c in enumerate(closed):
            sigs = det.on_closed_candle(c)
            if idx == len(closed) - 1:
                last_sigs = sigs
        with self._lock:
            self._detectors[key] = det
            self._closed_candles_seen[key] = len(closed)

        market = closed[-1].market
        if last_sigs:
            s0 = last_sigs[-1]
            p_name = CHARTIST_PATTERN_NAMES.get(s0.pattern_id, s0.pattern_id)
            dir_txt = "COMPRA" if s0.direction.value == "buy" else "VENTA"
            self.publish_thought(
                sym,
                timeframe,
                market,
                thought=f"Listo ({len(closed)}v) · Último cierre: {p_name} ({dir_txt}).",
                last_kind="shadow",
                refresh_lifecycle=True,
            )
        else:
            self.publish_thought(
                sym,
                timeframe,
                market,
                thought=f"Listo ({len(closed)}v calibradas) · Sin patrón en último cierre; vigilando próxima vela.",
                last_kind="idle",
                refresh_lifecycle=True,
            )
        return len(closed)

    def _collect_pattern_stats(
        self,
        market: MarketType,
        timeframe: str,
        pattern_id: str,
    ) -> tuple[int, float, float, tuple[float, ...], str]:
        """Reúne evidencia neta real del patrón (Auto-Estudio + Shadow + Paper) en (market, timeframe)."""
        # 1) Cierres netos en ShadowTracker de este patrón en esta temporalidad
        shadows = collapse_shadow_trades(
            self._repo.list_shadow_trades(
                timeframe=timeframe,
                resolved_only=True,
                limit=250,
            ),
            by_pattern=True,
        )
        pattern_shadow_rs: list[float] = []
        for sh in shadows:
            if sh.strategy_group_id != pattern_id or sh.r_multiple is None:
                continue
            sh_sym = sh.symbol.upper()
            is_crypto = sh_sym.endswith(("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")) and len(sh_sym) > 4
            sh_mkt = MarketType.CRYPTO if is_crypto else MarketType.FOREX
            if sh_mkt is market:
                pattern_shadow_rs.append(float(sh.r_multiple))

        # 2) Cierres netos en Paper de este patrón (últimos 90 días)
        today = datetime.now(tz=UTC).date()
        recent_trades = self._repo.list_trades_range(today - timedelta(days=90), today)
        pattern_paper_rs: list[float] = [
            float(t.r_multiple)
            for t in recent_trades
            if t.closed_at is not None
            and t.r_multiple is not None
            and t.market is market
            and t.timeframe == timeframe
            and t.strategy_group_id == pattern_id
            and t.origin not in ("gym", "self_study", "backtest")
        ]

        live_rs = [*pattern_shadow_rs, *pattern_paper_rs]
        live_n = len(live_rs)
        live_wins = sum(1 for r in live_rs if r > 0.0)
        live_mean_r = (sum(live_rs) / live_n) if live_n > 0 else 0.0

        # 3) Fichas de Auto-Estudio (learned_insights) para este patrón en esta temporalidad
        insights = self._repo.list_learned_insights(
            timeframe=timeframe,
            strategy_group_id=pattern_id,
        )
        study_n = 0
        study_r_sum = 0.0
        study_w_sum = 0.0
        for ins in insights:
            if ins.session != "ALL" or ins.regime != "ALL":
                continue
            is_crypto = ins.symbol.upper().endswith(("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH"))
            ins_mkt = MarketType.CRYPTO if is_crypto else MarketType.FOREX
            if ins_mkt is not market:
                continue
            if ins.verdict == "VALIDADO" and ins.oos_trades > 0:
                n_eff = int(ins.study_trades) + int(ins.oos_trades)
                study_n += n_eff
                study_r_sum += float(ins.expectancy_r_oos) * n_eff
                study_w_sum += (float(ins.win_rate_oos) / 100.0) * n_eff

        total_n = live_n + study_n
        if total_n > 0:
            net_exp_r = ((live_mean_r * live_n) + study_r_sum) / total_n
            prob_tp = (live_wins + study_w_sum) / total_n
        else:
            net_exp_r = 0.0
            prob_tp = 0.50

        with self._lock:
            drift_st = self._pattern_drift.get((market, timeframe, pattern_id), "HEALTHY" if total_n >= 20 else "WARMUP")
        return total_n, net_exp_r, prob_tp, tuple(live_rs), drift_st

    def evaluate_pattern_lifecycle(
        self,
        market: MarketType,
        timeframe: str,
        pattern_id: str,
        *,
        symbol_for_notice: str = "",
    ) -> ChartistPatternStatus:
        """Recalcula el estado (SHADOW_ONLY / VALIDADO_ACTIVO) y emite alerta si ascendió o descendió."""
        key = (market, timeframe, pattern_id)
        with self._lock:
            prev_state = self._states.get(key, "SHADOW_ONLY")
            cfg = self._lifecycle_cfg

        total_n, net_exp_r, prob_tp, recent_rs, drift_st = self._collect_pattern_stats(
            market,
            timeframe,
            pattern_id,
        )
        status = evaluate_chartist_lifecycle(
            market=market,
            timeframe=timeframe,
            pattern_id=pattern_id,
            previous_state=prev_state,
            sample_size=total_n,
            net_expectancy_r=net_exp_r,
            probability_tp=prob_tp,
            drift_state=drift_st,
            recent_net_rs=recent_rs,
            config=cfg,
        )
        with self._lock:
            self._states[key] = status.state
            self._statuses[key] = status

        if status.changed_from is not None:
            kind = "promoted" if status.state == "VALIDADO_ACTIVO" else "demoted"
            self._publish(
                ChartistNotice(
                    symbol=symbol_for_notice or market.value.upper(),
                    timeframe=timeframe,
                    pattern_id=pattern_id,
                    kind=kind,
                    message=status.reason,
                )
            )
        return status

    def _process_signal(self, sig: ChartistSignal) -> tuple[str, str]:
        sym = sig.symbol.upper()
        p_name = CHARTIST_PATTERN_NAMES.get(sig.pattern_id, sig.pattern_id)
        dir_txt = "COMPRA" if sig.direction.value == "buy" else "VENTA"
        # 1) Paridad 1:1 con reglas reales del broker desde las simulaciones
        broker_res = self._paper.validate_order(
            market=sig.market,
            symbol=sym,
            side=sig.direction,
            entry_price=sig.entry_price,
            stop_loss=sig.stop_loss,
            take_profit=sig.take_profit,
        )
        if not broker_res.accepted or broker_res.order is None:
            msg = f"[Auxiliar Chartista] {sig.pattern_id} bloqueado ({broker_res.reason})"
            self._publish(
                ChartistNotice(
                    symbol=sym,
                    timeframe=sig.timeframe,
                    pattern_id=sig.pattern_id,
                    kind="blocked",
                    message=msg,
                )
            )
            return "blocked", f"{p_name} ({dir_txt}) bloqueado: {broker_res.reason}"

        so = broker_res.order
        ts_dt = datetime.fromtimestamp(sig.timestamp_ms / 1000.0, tz=UTC)
        session = classify_market_session(ts_dt)
        risk_dist = abs(so.entry - so.sl)
        rr_ratio = (abs(so.tp - so.entry) / risk_dist) if risk_dist > 1e-12 else 2.0
        atr_pct = (sig.atr / so.entry * 100.0) if so.entry > 0.0 else 0.0

        features = SignalFeatures(
            symbol=sym,
            timeframe=sig.timeframe,
            market=sig.market,
            strategy_group_id=sig.pattern_id,
            side=sig.direction,
            entry_price=so.entry,
            stop_loss=so.sl,
            take_profit=so.tp,
            regime=sig.regime,
            adx=20.0,
            atr=sig.atr,
            atr_pct=atr_pct,
            mtf_aligned=sig.mtf_aligned,
            session=session,
            relative_volume=sig.relative_volume,
            has_real_volume=(sig.market is MarketType.CRYPTO),
            rr_ratio=rr_ratio,
        )
        score = self._learning.score_features(features)
        status = self.evaluate_pattern_lifecycle(
            sig.market,
            sig.timeframe,
            sig.pattern_id,
            symbol_for_notice=sym,
        )
        ctx = self._last_ctx.get(sym)
        market_aligned = self._compute_market_alignment(sig, ctx)
        side_edge = self._collect_directional_edge(
            sig.market,
            sig.timeframe,
            sig.pattern_id,
            sig.direction,
        )
        with self._lock:
            candle_seq = self._closed_candles_seen.get((sym, sig.timeframe), 0)
            cfg = self._lifecycle_cfg
        advisory = evaluate_chartist_advisory(
            symbol=sym,
            timeframe=sig.timeframe,
            pattern_id=sig.pattern_id,
            pattern_name=p_name,
            direction=sig.direction,
            status=status,
            side_edge=side_edge,
            score_probability_tp=score.probability_tp,
            score_expected_r=score.expected_r,
            market_aligned=market_aligned,
            candle_seq=candle_seq,
            regime=sig.regime,
            config=cfg,
        )

        # Si el porcentaje chartista es alto -> registrar aviso activo y avisar claramente al sistema
        if advisory.high_confidence:
            adv_key = (sym, sig.timeframe)
            with self._lock:
                prev_adv = self._active_advisories.get(adv_key)
                if (
                    prev_adv is None
                    or prev_adv.candle_seq != candle_seq
                    or advisory.probability_tp >= prev_adv.probability_tp
                ):
                    self._active_advisories[adv_key] = advisory
            self._publish(
                ChartistNotice(
                    symbol=sym,
                    timeframe=sig.timeframe,
                    pattern_id=sig.pattern_id,
                    kind="advisory",
                    message=f"[Auxiliar Chartista] {advisory.summary}",
                    side=sig.direction,
                )
            )

        # 2) Si está VALIDADO_ACTIVO y el usuario habilitó ejecución -> proponer SizedOrder al ejecutor central
        if status.state == "VALIDADO_ACTIVO" and self.allow_execution:
            if not side_edge.edge_ok:
                # Este patrón es rentable globalmente, pero NO en esta dirección (COMPRA vs VENTA)
                self._shadow.record_rejected(
                    symbol=sym,
                    timeframe=sig.timeframe,
                    strategy_group_id=sig.pattern_id,
                    side=sig.direction,
                    entry_price=so.entry,
                    stop_loss=so.sl,
                    take_profit=so.tp,
                    probability_tp=score.probability_tp,
                    rejection_reason=f"[Auxiliar Chartista] {side_edge.reason}",
                    regime=sig.regime,
                    session=session,
                    mtf_aligned=market_aligned,
                    opened_at=ts_dt,
                )
                self._publish(
                    ChartistNotice(
                        symbol=sym,
                        timeframe=sig.timeframe,
                        pattern_id=sig.pattern_id,
                        kind="blocked",
                        message=f"[Auxiliar Chartista] {sig.pattern_id} ({dir_txt}) omitido: {side_edge.reason}",
                        side=sig.direction,
                    )
                )
                return "blocked", f"{p_name} ({dir_txt}) → Sombra ({side_edge.reason})"

            executed, exec_reason = self._autopilot.propose_external_order(
                symbol=sym,
                timeframe=sig.timeframe,
                pattern_id=sig.pattern_id,
                side=sig.direction,
                entry_price=so.entry,
                stop_loss=so.sl,
                take_profit=so.tp,
                score=score,
                timestamp_ms=sig.timestamp_ms,
                regime=sig.regime,
                mtf_trend=ctx.mtf_direction if ctx is not None else "",
                mtf_aligned=market_aligned,
                indicators_snapshot={"atr": sig.atr, "volume_ratio": sig.relative_volume},
            )
            if executed:
                self._publish(
                    ChartistNotice(
                        symbol=sym,
                        timeframe=sig.timeframe,
                        pattern_id=sig.pattern_id,
                        kind="executed",
                        message=(
                            f"[Auxiliar Chartista] {sig.pattern_id} ({dir_txt}) "
                            f"ejecutado en Paper · qty={so.qty:g}, margen=${so.required_margin_usd:.2f}."
                        ),
                        side=sig.direction,
                    )
                )
                return "executed", f"{p_name} ({dir_txt}) → Ejecutada en Paper (margen ${so.required_margin_usd:.2f})."

            # Bloqueado por algún candado del ejecutor central -> enviar a Sombra y avisar
            self._shadow.record_rejected(
                symbol=sym,
                timeframe=sig.timeframe,
                strategy_group_id=sig.pattern_id,
                side=sig.direction,
                entry_price=so.entry,
                stop_loss=so.sl,
                take_profit=so.tp,
                probability_tp=score.probability_tp,
                rejection_reason=f"[Auxiliar Chartista] {exec_reason}",
                regime=sig.regime,
                session=session,
                mtf_aligned=market_aligned,
                opened_at=ts_dt,
            )
            self._publish(
                ChartistNotice(
                    symbol=sym,
                    timeframe=sig.timeframe,
                    pattern_id=sig.pattern_id,
                    kind="blocked",
                    message=f"[Auxiliar Chartista] {sig.pattern_id} enviado a Sombra: {exec_reason}",
                    side=sig.direction,
                )
            )
            return "blocked", f"{p_name} ({dir_txt}) → Sombra ({exec_reason})."

        # 3) Cuarentena obligatoria (SHADOW_ONLY) o ejecución apagada -> solo ShadowTracker (0 margen, 0 cupo)
        self._shadow.record_rejected(
            symbol=sym,
            timeframe=sig.timeframe,
            strategy_group_id=sig.pattern_id,
            side=sig.direction,
            entry_price=so.entry,
            stop_loss=so.sl,
            take_profit=so.tp,
            probability_tp=score.probability_tp,
            rejection_reason=f"[Auxiliar Chartista] {status.state}: {sig.reason}",
            regime=sig.regime,
            session=session,
            mtf_aligned=market_aligned,
            opened_at=ts_dt,
        )
        if advisory.high_confidence:
            return (
                "advisory",
                f"AVISO {dir_txt} ({advisory.probability_tp * 100:.0f}%): {p_name} · {advisory.net_expectancy_r:+.2f}R",
            )
        self._publish(
            ChartistNotice(
                symbol=sym,
                timeframe=sig.timeframe,
                pattern_id=sig.pattern_id,
                kind="shadow",
                message=(
                    f"[Auxiliar Chartista] {sig.pattern_id} {dir_txt} en Sombra "
                    f"({status.state}) · {sig.reason}"
                ),
                side=sig.direction,
            )
        )
        mkt_note = (
            "a favor"
            if market_aligned is True
            else ("contra MTF" if market_aligned is False else "neutral")
        )
        return "shadow", f"{p_name} ({dir_txt} · {mkt_note}) → Sombra ({advisory.probability_tp * 100:.0f}%)."

    def handle(self, event: object) -> None:
        """Escucha eventos del EventBus con 0 µs en ticks intravela (solo velas cerradas)."""
        if isinstance(event, StrategyContextUpdated):
            self._last_ctx[event.symbol.upper()] = event
            return

        if isinstance(event, DriftStatusUpdated):
            drift = event.drift
            if isinstance(drift, DriftStatus) and drift.state == "DRIFT_DETECTED":
                sym = event.symbol.upper()
                mkt = (
                    MarketType.CRYPTO
                    if sym.endswith(("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")) and len(sym) > 4
                    else MarketType.FOREX
                )
                for pid in CHARTIST_PATTERN_IDS:
                    if self.pattern_state(mkt, event.timeframe, pid) == "VALIDADO_ACTIVO":
                        self.set_pattern_drift_state(mkt, event.timeframe, pid, "DRIFT_DETECTED")
            return

        if isinstance(event, ShadowTradeResolved):
            sh = event.shadow_trade
            gid = str(getattr(sh, "strategy_group_id", ""))
            if is_chartist_pattern(gid):
                sym = str(getattr(sh, "symbol", "")).upper()
                tf = str(getattr(sh, "timeframe", ""))
                mkt = (
                    MarketType.CRYPTO
                    if sym.endswith(("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")) and len(sym) > 4
                    else MarketType.FOREX
                )
                self.evaluate_pattern_lifecycle(mkt, tf, gid, symbol_for_notice=sym)
            return

        if isinstance(event, PaperTradeClosed):
            tr = event.trade
            if is_chartist_pattern(tr.strategy_group_id):
                self.evaluate_pattern_lifecycle(
                    tr.market,
                    tr.timeframe,
                    tr.strategy_group_id,
                    symbol_for_notice=tr.symbol,
                )
            return

        if isinstance(event, CandleUpdated):
            c = event.candle
            # 0 µs en ticks intravela: solo evaluar estrictamente al cierre oficial de vela
            if not c.is_closed or not self.enabled:
                return
            # Blindaje de sincronía: descartar velas rezagadas de pares/TF que el sistema ya dejó
            if not self._is_active_pair(c.symbol, c.timeframe):
                return
            key = (c.symbol.upper(), c.timeframe)
            with self._lock:
                self._closed_candles_seen[key] = self._closed_candles_seen.get(key, 0) + 1
            ctx = self._last_ctx.get(c.symbol.upper())
            regime = ctx.regime if ctx is not None else "unknown"
            mtf_aligned = ctx.mtf_aligned if ctx is not None else None
            det = self._detector_for(c.symbol, c.timeframe)
            signals = det.on_closed_candle(c, regime=regime, mtf_aligned=mtf_aligned)
            if signals:
                prio = {"shadow": 1, "blocked": 2, "advisory": 3, "executed": 4}
                best_k, best_txt, best_p = "shadow", "", 0
                for sig in signals:
                    k, txt = self._process_signal(sig)
                    p_val = prio.get(k, 0)
                    if p_val >= best_p:
                        best_k, best_txt, best_p = k, txt, p_val
                self.publish_thought(c.symbol, c.timeframe, c.market, thought=best_txt, last_kind=best_k)
            else:
                self.publish_thought(c.symbol, c.timeframe, c.market, last_kind="idle")
