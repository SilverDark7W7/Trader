"""Caso de uso: Membrana Adaptativa (puntuación 4/4, autopsia, drift, propuestas y recalibración)."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import replace as _dc_replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from trader.domain.events import (
    DriftStatusUpdated,
    ShadowTradeResolved,
    SignalConfirmed,
    SignalScoredEvent,
    StrategyContextUpdated,
    TradeAutopsyRecorded,
    TradeClosed,
    TuningProposalCreated,
)
from trader.domain.journal.context import classify_market_session, normalize_origin
from trader.domain.learning.autopsy import diagnose_trade
from trader.domain.learning.chartist_lifecycle import ChartistAdvisory
from trader.domain.learning.drift import evaluate_drift
from trader.domain.learning.models import (
    BayesianBucket,
    DriftStatus,
    ModelWeights,
    ScoreReason,
    SignalFeatures,
    SignalScore,
    TradeAutopsy,
    TrainingOutcome,
    TuningProposal,
)
from trader.domain.learning.overlap import (
    collapse_shadow_trades,
    intervals_overlap,
    shadow_qualifies_for_market_pool,
)
from trader.domain.learning.proposals import generate_tuning_proposals
from trader.domain.models import MarketType, Side, SignalSnapshot, TradeRecord
from trader.ports.futures import FuturesContextPort
from trader.ports.scorer import SignalScorer
from trader.ports.storage import StorageRepository


class TrainerHandleProtocol(Protocol):
    @property
    def is_running(self) -> bool: ...
    def poll(self) -> list[tuple[str, Any]]: ...
    def cancel(self) -> None: ...


class TrainerRunnerProtocol(Protocol):
    def start(
        self,
        *,
        db_path: Path,
        symbol: str,
        timeframe: str,
        min_total_samples: int = 20,
        market: MarketType | None = None,
    ) -> TrainerHandleProtocol: ...

    def run_sync(
        self,
        *,
        db_path: Path,
        symbol: str,
        timeframe: str,
        min_total_samples: int = 20,
        timeout_s: float = 30.0,
        market: MarketType | None = None,
    ) -> TrainingOutcome: ...


class LearningService:
    """Orquesta la Membrana Adaptativa en CPU sin acoplar SQLite ni librerías ML externas."""

    def __init__(
        self,
        *,
        repo: StorageRepository,
        scorer: SignalScorer,
        db_path: Path,
        trainer: TrainerRunnerProtocol | None = None,
        publish: Callable[[object], None] | None = None,
        recalibrate_every_n_trades: int = 25,
        market: MarketType = MarketType.CRYPTO,
        futures_context: FuturesContextPort | None = None,
    ) -> None:
        self._repo = repo
        self._scorer = scorer
        self._db_path = db_path
        self._trainer = trainer
        self._publish = publish or (lambda _evt: None)
        self._recalibrate_every = max(5, int(recalibrate_every_n_trades))
        self.market = market
        self._futures_context = futures_context

        self._lock = threading.RLock()
        self._last_ctx: dict[str, StrategyContextUpdated] = {}
        self._last_scores: dict[tuple[str, str], SignalScore] = {}
        self._last_drift: dict[tuple[str, str], DriftStatus] = {}
        self._closed_since_recal: dict[tuple[str, str], int] = {}
        self._active_train_handle: TrainerHandleProtocol | None = None
        self._chartist_advisory_provider: Callable[[str, str], ChartistAdvisory | None] | None = None

    def set_chartist_advisory_provider(
        self,
        provider: Callable[[str, str], ChartistAdvisory | None] | None,
    ) -> None:
        self._chartist_advisory_provider = provider

    def set_recalibrate_interval(self, n_trades: int) -> None:
        self._recalibrate_every = max(5, int(n_trades))

    def load_pair_state(self, symbol: str, timeframe: str) -> ModelWeights | None:
        """Carga pesos calibrados, stats Bayesianos (par + pool del mercado) e insights."""
        sym = symbol.upper()
        pool_sym = f"__POOL_{self.market.value.upper()}__"
        weights = self._repo.load_scorer_weights(sym, timeframe) or self._repo.load_scorer_weights(
            pool_sym, timeframe
        )
        self._scorer.reload_weights(weights)
        if hasattr(self._scorer, "seed_from_insights"):
            insights = self._repo.list_learned_insights(
                symbol=sym, timeframe=timeframe, verdict="VALIDADO"
            )
            self._scorer.seed_from_insights(insights)  # type: ignore[attr-defined]
        if hasattr(self._scorer, "load_buckets"):
            pool_buckets = self._repo.list_bayesian_buckets(symbol=pool_sym, timeframe=timeframe)
            pair_buckets = self._repo.list_bayesian_buckets(symbol=sym, timeframe=timeframe)
            self._scorer.load_buckets([*pool_buckets, *pair_buckets])  # type: ignore[attr-defined]
        self.refresh_drift(sym, timeframe)
        return weights

    def last_score_for(self, symbol: str, timeframe: str) -> SignalScore | None:
        with self._lock:
            return self._last_scores.get((symbol.upper(), timeframe))

    def drift_status_for(self, symbol: str, timeframe: str) -> DriftStatus:
        key = (symbol.upper(), timeframe)
        with self._lock:
            existing = self._last_drift.get(key)
        if existing is not None:
            return existing
        return self.refresh_drift(key[0], key[1])

    def score_features(self, features: SignalFeatures) -> SignalScore:
        """Puntúa un vector de características arbitrario (usado por Auxiliar Chartista sin pisar el Playbook principal)."""
        return self._scorer.score(features)

    def build_features_from_signal(
        self,
        signal: SignalSnapshot,
        ctx: StrategyContextUpdated | None = None,
    ) -> SignalFeatures:
        ind = signal.indicators
        entry = float(signal.price)
        atr = float(ind.get("atr", 0.0))
        sl = float(ind.get("stop_suggest", entry * (0.995 if signal.side is Side.BUY else 1.005)))
        tp = float(ind.get("target_suggest", entry * (1.01 if signal.side is Side.BUY else 0.99)))
        risk = abs(entry - sl)
        rr = (abs(tp - entry) / risk) if risk > 1e-9 else 2.0
        atr_pct = float(ind.get("atr_pct", (atr / entry) * 100.0 if entry > 0 else 0.0))
        ts_dt = datetime.fromtimestamp(signal.timestamp_ms / 1000.0, tz=UTC)
        sig_side = signal.side or Side.BUY
        funding_bps = float(ind.get("funding_rate_bps", 0.0))
        oi_chg = float(ind.get("oi_change_pct", 0.0))
        taker_imb = float(ind.get("taker_imbalance", 0.0))
        if self.market is MarketType.CRYPTO and self._futures_context is not None:
            fut = self._futures_context.get_cached_context(signal.symbol)
            if fut is not None:
                if fut.funding_rate is not None:
                    funding_bps = fut.funding_rate_bps
                if fut.oi_change_pct is not None:
                    oi_chg = float(fut.oi_change_pct)
                if fut.taker_buy_ratio is not None:
                    taker_imb = fut.taker_imbalance_for(sig_side)

        return SignalFeatures(
            symbol=signal.symbol.upper(),
            timeframe=signal.timeframe,
            market=self.market,
            strategy_group_id=ctx.group_id if ctx is not None else "impulso_rapido",
            side=sig_side,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            regime=ctx.regime if ctx is not None else "unknown",
            adx=float(ind.get("adx", 20.0)),
            atr=atr,
            atr_pct=atr_pct,
            mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
            session=classify_market_session(ts_dt),
            relative_volume=float(ind.get("volume_ratio", ind.get("range_atr_ratio", 1.0))),
            has_real_volume=(self.market is MarketType.CRYPTO),
            rr_ratio=rr,
            historical_win_rate=0.50,
            funding_rate_bps=round(funding_bps, 4),
            oi_change_pct=round(oi_chg, 4),
            taker_imbalance=round(taker_imb, 4),
            ema_extension_atr=float(ind.get("ema_extension_atr", 0.0)),
            wick_rejection_ratio=float(ind.get("wick_rejection_ratio", 0.0)),
            sr_clearance_atr=float(ind.get("sr_clearance_atr", 0.0)),
        )

    def score_confirmed_signal(
        self,
        signal: SignalSnapshot,
        ctx: StrategyContextUpdated | None = None,
    ) -> SignalScore:
        """Evalúa una señal 4/4 cerrada y publica SignalScoredEvent (nunca en ticks intravela)."""
        sym = signal.symbol.upper()
        use_ctx = ctx or self._last_ctx.get(sym)
        features = self.build_features_from_signal(signal, use_ctx)
        score = self._scorer.score(features)

        # Confluencia del Auxiliar Chartista (solo cuando tiene porcentaje alto comprobado)
        adv_provider = self._chartist_advisory_provider
        if adv_provider is not None and signal.side is not None:
            adv = adv_provider(sym, signal.timeframe)
            if adv is not None and adv.high_confidence:
                adv_dir = "COMPRA" if adv.direction is Side.BUY else "VENTA"
                pct = adv.probability_tp * 100.0
                if adv.direction is signal.side:
                    ch_reason = ScoreReason(
                        label=f"Auxiliar Chartista apoya {adv_dir}: {adv.pattern_name} ({pct:.0f}%)",
                        impact_pct=round(max(2.0, (adv.probability_tp - 0.50) * 25.0), 1),
                        direction="+",
                    )
                else:
                    ch_reason = ScoreReason(
                        label=f"Auxiliar Chartista advierte giro {adv_dir}: {adv.pattern_name} ({pct:.0f}%)",
                        impact_pct=-round(max(2.0, (adv.probability_tp - 0.50) * 25.0), 1),
                        direction="-",
                    )
                merged_reasons = (ch_reason, *score.reasons[:2])
                score = _dc_replace(score, reasons=merged_reasons)

        with self._lock:
            self._last_scores[(sym, signal.timeframe)] = score
        self._publish(
            SignalScoredEvent(
                symbol=sym,
                timeframe=signal.timeframe,
                strategy_group_id=features.strategy_group_id,
                side=(signal.side.value if signal.side is not None else "buy"),
                score=score,
            )
        )
        return score

    def process_closed_trade(self, trade: TradeRecord) -> TradeAutopsy:
        """Ejecuta autopsia, actualiza Bayesiano O(1), evalúa Drift y genera propuestas."""
        sym = trade.symbol.upper()
        tf = trade.timeframe
        origin_norm = normalize_origin(trade.origin)

        # Expectativa histórica de la sesión si existe en buckets
        sess_exp, sess_n = self._session_stats(sym, tf, trade.session)
        autopsy = diagnose_trade(
            trade,
            session_expectancy_r=sess_exp,
            session_samples=sess_n,
        )
        self._repo.save_trade_autopsy(autopsy)
        self._publish(TradeAutopsyRecorded(autopsy=autopsy))

        # No contaminar pesos/stats del motor en vivo con prácticas de Gimnasio ni outliers manuales (|R| > 10)
        if (
            origin_norm != "gym"
            and trade.r_multiple is not None
            and abs(float(trade.r_multiple)) <= 10.0
        ):
            if hasattr(self._scorer, "update_bayesian_observation"):
                gid_used = trade.strategy_group_id or "impulso_rapido"
                reg_used = trade.regime or "unknown"
                sess_used = trade.session or "FUERA_SESION"
                bucket: BayesianBucket = self._scorer.update_bayesian_observation(  # type: ignore[attr-defined]
                    symbol=sym,
                    timeframe=tf,
                    strategy_group_id=gid_used,
                    regime=reg_used,
                    mtf_aligned=trade.mtf_aligned,
                    session=sess_used,
                    r_multiple=float(trade.r_multiple),
                    market=trade.market,
                )
                self._repo.save_bayesian_bucket(bucket)
                if hasattr(self._scorer, "get_market_pool_bucket"):
                    pool_bucket = self._scorer.get_market_pool_bucket(  # type: ignore[attr-defined]
                        market=trade.market,
                        timeframe=tf,
                        strategy_group_id=gid_used,
                        regime=reg_used,
                        mtf_aligned=trade.mtf_aligned,
                        session=sess_used,
                    )
                    if pool_bucket is not None:
                        self._repo.save_bayesian_bucket(pool_bucket)

            self.refresh_drift(sym, tf)
            self._refresh_proposals(sym, tf, trade.strategy_group_id)

            with self._lock:
                cnt = self._closed_since_recal.get((sym, tf), 0) + 1
                self._closed_since_recal[(sym, tf)] = cnt
                should_recal = cnt >= self._recalibrate_every
                if should_recal:
                    self._closed_since_recal[(sym, tf)] = 0
            if should_recal and self._trainer is not None:
                self.start_recalibration_background(sym, tf)

        return autopsy

    def _session_stats(self, symbol: str, timeframe: str, session: str) -> tuple[float | None, int]:
        if not session:
            return None, 0
        buckets = [
            b
            for b in self._repo.list_bayesian_buckets(symbol=symbol, timeframe=timeframe)
            if b.session.upper() == session.upper()
        ]
        if not buckets:
            return None, 0
        total_n = int(round(sum(b.total for b in buckets)))
        if total_n <= 0:
            return None, 0
        tot_r = sum(b.total_r for b in buckets)
        return tot_r / max(1, total_n), total_n

    def refresh_drift(self, symbol: str, timeframe: str) -> DriftStatus:
        """Compara expectativa rodante adaptativa vs. base incluyendo Modo Sombra."""
        sym = symbol.upper()
        closed = self._repo.list_closed_trades_for_stats(
            symbol=sym,
            timeframe=timeframe,
            origins=("paper", "paper_signal", "paper_manual", "manual", "signal", "hotkey"),
        )
        adaptive_rs = [float(t.r_multiple) for t in closed if t.r_multiple is not None]
        shadows = self._repo.list_shadow_trades(
            symbol=sym,
            timeframe=timeframe,
            resolved_only=True,
            limit=100,
        )
        collapsed_shadows = collapse_shadow_trades(shadows, by_pattern=False)
        shadow_rs = [
            float(s.r_multiple)
            for s in collapsed_shadows
            if s.r_multiple is not None and abs(float(s.r_multiple)) <= 10.0
        ]
        drift = evaluate_drift(adaptive_rs, shadow_rs)
        with self._lock:
            self._last_drift[(sym, timeframe)] = drift
        if hasattr(self._scorer, "set_drift_flag"):
            self._scorer.set_drift_flag(drift.state == "DRIFT_DETECTED")  # type: ignore[attr-defined]
        self._publish(DriftStatusUpdated(symbol=sym, timeframe=timeframe, drift=drift))
        return drift

    def _refresh_proposals(self, symbol: str, timeframe: str, strategy_group_id: str) -> list[TuningProposal]:
        autopsies = self._repo.list_trade_autopsies(symbol=symbol, timeframe=timeframe, limit=120)
        new_props = generate_tuning_proposals(
            autopsies,
            symbol=symbol,
            timeframe=timeframe,
            strategy_group_id=strategy_group_id,
        )
        for prop in new_props:
            self._repo.save_tuning_proposal(prop)
            self._publish(TuningProposalCreated(proposal=prop))
        return new_props

    def handle(self, event: object) -> None:
        """Escucha eventos del EventBus (CERO trabajo en ticks intravela)."""
        if isinstance(event, StrategyContextUpdated):
            self._last_ctx[event.symbol.upper()] = event
            return
        if isinstance(event, SignalConfirmed):
            self.score_confirmed_signal(event.signal)
            return
        if isinstance(event, TradeClosed):
            self.process_closed_trade(event.trade)
            return
        if isinstance(event, ShadowTradeResolved):
            sh = event.shadow_trade
            if hasattr(sh, "symbol") and hasattr(sh, "timeframe"):
                gid = str(getattr(sh, "strategy_group_id", ""))
                r_val = getattr(sh, "r_multiple", None)
                if (
                    gid.startswith("chartist_")
                    and r_val is not None
                    and abs(float(r_val)) <= 10.0
                    and hasattr(self._scorer, "update_bayesian_observation")
                ):
                    sym_u = str(sh.symbol).upper()
                    tf_s = str(sh.timeframe)
                    is_crypto = sym_u.endswith(("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")) and len(sym_u) > 4
                    mkt = MarketType.CRYPTO if is_crypto else MarketType.FOREX
                    reg_s = str(getattr(sh, "regime", "") or "unknown")
                    mtf_a = getattr(sh, "mtf_aligned", None)
                    sess_s = str(getattr(sh, "session", "") or "FUERA_SESION")
                    sh_id = str(getattr(sh, "shadow_id", ""))
                    sh_side = getattr(sh, "side", None)
                    sh_open = getattr(sh, "opened_at", None)
                    sh_res = getattr(sh, "resolved_at", None)

                    same_pattern_overlap = False
                    physical_overlap = False
                    if sh_open is not None and sh_side is not None:
                        prior_shadows = self._repo.list_shadow_trades(
                            symbol=sym_u,
                            timeframe=tf_s,
                            resolved_only=True,
                            limit=200,
                        )
                        for prev in prior_shadows:
                            if prev.shadow_id == sh_id or prev.side is not sh_side:
                                continue
                            if intervals_overlap(sh_open, sh_res, prev.opened_at, prev.resolved_at):
                                # Si otra sombra anterior ya cubre este evento físico, evitar inflar el pool
                                if (prev.opened_at, prev.shadow_id) < (sh_open, sh_id):
                                    physical_overlap = True
                                    if prev.strategy_group_id == gid:
                                        same_pattern_overlap = True
                        if not physical_overlap:
                            prior_trades = self._repo.list_closed_trades_for_stats(
                                symbol=sym_u,
                                timeframe=tf_s,
                                origins=("paper", "paper_signal", "paper_manual", "manual", "signal", "hotkey"),
                            )
                            for tr in prior_trades:
                                if tr.side is sh_side and intervals_overlap(
                                    sh_open, sh_res, tr.opened_at, tr.closed_at
                                ):
                                    physical_overlap = True
                                    break

                    if not same_pattern_overlap:
                        pool_eligible = (not physical_overlap) and shadow_qualifies_for_market_pool(
                            getattr(sh, "rejection_reason", "")
                        )
                        b_pair: BayesianBucket = self._scorer.update_bayesian_observation(  # type: ignore[attr-defined]
                            symbol=sym_u,
                            timeframe=tf_s,
                            strategy_group_id=gid,
                            regime=reg_s,
                            mtf_aligned=mtf_a,
                            session=sess_s,
                            r_multiple=float(r_val),
                            market=mkt,
                            update_market_pool=pool_eligible,
                        )
                        self._repo.save_bayesian_bucket(b_pair)
                        if pool_eligible and hasattr(self._scorer, "get_market_pool_bucket"):
                            b_pool = self._scorer.get_market_pool_bucket(  # type: ignore[attr-defined]
                                market=mkt,
                                timeframe=tf_s,
                                strategy_group_id=gid,
                                regime=reg_s,
                                mtf_aligned=mtf_a,
                                session=sess_s,
                            )
                            if b_pool is not None:
                                self._repo.save_bayesian_bucket(b_pool)
                self.refresh_drift(str(sh.symbol), str(sh.timeframe))

    # --- Recalibración Walk-Forward en subproceso spawn ---

    def start_recalibration_background(
        self,
        symbol: str,
        timeframe: str,
        *,
        min_total_samples: int = 20,
    ) -> TrainerHandleProtocol | None:
        if self._trainer is None:
            return None
        with self._lock:
            if self._active_train_handle is not None and self._active_train_handle.is_running:
                return self._active_train_handle
            handle = self._trainer.start(
                db_path=self._db_path,
                symbol=symbol.upper(),
                timeframe=timeframe,
                min_total_samples=min_total_samples,
                market=self.market,
            )
            self._active_train_handle = handle
            return handle

    def run_recalibration_sync(
        self,
        symbol: str,
        timeframe: str,
        *,
        min_total_samples: int = 20,
    ) -> TrainingOutcome:
        if self._trainer is None:
            raise RuntimeError("TrainerRunner no configurado.")
        outcome = self._trainer.run_sync(
            db_path=self._db_path,
            symbol=symbol.upper(),
            timeframe=timeframe,
            min_total_samples=min_total_samples,
            market=self.market,
        )
        self.apply_training_outcome(outcome)
        return outcome

    def apply_training_outcome(self, outcome: TrainingOutcome) -> None:
        """Persiste vía SqliteWriter y recarga en memoria los pesos solo si fueron aceptados en OOS."""
        if outcome.accepted and outcome.weights is not None:
            self._repo.save_scorer_weights(outcome.weights)
            self._scorer.reload_weights(outcome.weights)
            self.refresh_drift(outcome.symbol, outcome.timeframe)

    # --- Propuestas supervisadas y consultas de solo lectura para UI ---

    def approve_proposal(self, proposal_id: str) -> TuningProposal | None:
        proposals = self._repo.list_tuning_proposals()
        target = next((p for p in proposals if p.proposal_id == proposal_id), None)
        if target is None:
            return None
        self._repo.update_tuning_proposal_status(proposal_id, "APPROVED")
        return target

    def dismiss_proposal(self, proposal_id: str) -> None:
        self._repo.update_tuning_proposal_status(proposal_id, "DISMISSED")

    def list_proposals(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        status: str | None = "PENDING",
    ) -> list[TuningProposal]:
        return self._repo.list_tuning_proposals(symbol=symbol, timeframe=timeframe, status=status)

    def autopsy_breakdown(
        self,
        symbol: str,
        timeframe: str,
        *,
        limit: int = 100,
    ) -> list[tuple[str, int, float]]:
        """Devuelve [(cause_code, count, pct), ...] ordenado por frecuencia para la UI."""
        rows = self._repo.list_trade_autopsies(symbol=symbol, timeframe=timeframe, limit=limit)
        if not rows:
            return []
        counts = Counter(a.cause_code for a in rows)
        total = len(rows)
        return [
            (code, cnt, round((cnt / total) * 100.0, 1))
            for code, cnt in counts.most_common()
        ]

    def reset_learning_for_pair(self, symbol: str, timeframe: str) -> int:
        """Reinicia pesos, contadores Bayesianos y propuestas pendientes sin tocar el Diario."""
        sym = symbol.upper()
        deleted = self._repo.reset_learning_for_pair(sym, timeframe)
        if hasattr(self._scorer, "clear_pair"):
            self._scorer.clear_pair(sym, timeframe)  # type: ignore[attr-defined]
        with self._lock:
            self._last_scores.pop((sym, timeframe), None)
            self._last_drift.pop((sym, timeframe), None)
            self._closed_since_recal.pop((sym, timeframe), None)
        self.refresh_drift(sym, timeframe)
        return deleted
