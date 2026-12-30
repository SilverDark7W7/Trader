"""Evaluador Walk-Forward puro (Estudio 70% + Examen a Ciegas OOS 30%) con suavizado Bayesiano."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from trader.domain.analysis.chartist import CHARTIST_PATTERN_IDS
from trader.domain.backtest.models import BacktestConfig, BacktestResult, SimulatedTrade
from trader.domain.backtest.simulator import run_group_backtest
from trader.domain.engine.rules import EngineParams
from trader.domain.journal.context import LearnedInsight, percentile
from trader.domain.models import Candle, MarketType
from trader.domain.strategies.playbooks import CORE_GROUP_IDS

ALL_STUDY_GROUP_IDS: tuple[str, ...] = (*CORE_GROUP_IDS, *CHARTIST_PATTERN_IDS)


class StudyVerdict(StrEnum):
    VALIDADO = "VALIDADO"
    SOBREAJUSTADO = "SOBREAJUSTADO"
    MUESTRA_INSUFICIENTE = "MUESTRA_INSUFICIENTE"


@dataclass(frozen=True, slots=True)
class StudyVariant:
    sl_atr_mult: float
    rr_reward: float


DEFAULT_STUDY_VARIANTS: tuple[StudyVariant, ...] = (
    StudyVariant(1.2, 1.5),
    StudyVariant(1.5, 2.0),
    StudyVariant(1.8, 2.5),
)


@dataclass(frozen=True, slots=True)
class SegmentSummary:
    session: str
    regime: str
    trades: int
    win_rate: float
    expectancy_r: float
    bayesian_r: float
    mae_p75_atr: float
    mfe_p65_atr: float


@dataclass(frozen=True, slots=True)
class GroupStudyResult:
    symbol: str
    timeframe: str
    strategy_group_id: str
    verdict: StudyVerdict
    sl_atr_mult: float
    rr_reward: float
    study_trades: int
    study_win_rate: float
    study_pf: float
    study_expectancy_r: float
    study_max_dd: float
    oos_trades: int
    oos_win_rate: float
    oos_pf: float
    oos_expectancy_r: float
    oos_max_dd: float
    bayesian_win_rate: float
    bayesian_r: float
    mae_p75_atr: float
    mfe_p65_atr: float
    recommended_sl_atr: float
    recommended_rr: float
    segments: tuple[SegmentSummary, ...]
    summary: str


@dataclass(frozen=True, slots=True)
class WalkForwardReport:
    symbol: str
    timeframe: str
    market: MarketType
    total_candles: int
    study_candles: int
    oos_candles: int
    results: tuple[GroupStudyResult, ...]
    insights: tuple[LearnedInsight, ...]
    best_validated: GroupStudyResult | None


def bayesian_shrink_expectancy(
    mean_r: float,
    sample_count: int,
    *,
    prior_r: float = 0.0,
    prior_weight: float = 10.0,
) -> float:
    """Suavizado Bayesiano hacia expectativa neutra (0R) para evitar falsas certezas."""
    n = max(0, int(sample_count))
    if n == 0:
        return prior_r
    return ((mean_r * n) + (prior_r * prior_weight)) / (n + prior_weight)


def bayesian_shrink_win_rate(
    wins: int,
    total: int,
    *,
    prior_alpha: float = 5.0,
    prior_beta: float = 5.0,
) -> float:
    """Suavizado Beta-Binomial del Win Rate en porcentaje [0..100]."""
    n = max(0, int(total))
    w = max(0, min(n, int(wins)))
    return ((w + prior_alpha) / (n + prior_alpha + prior_beta)) * 100.0


def _mae_mfe_recommendations(trades: Sequence[SimulatedTrade]) -> tuple[float, float, float, float]:
    winners = [t for t in trades if t.net_pnl > 0.0 and t.mae_atr > 0.0]
    pool = winners if winners else list(trades)
    mae_p75 = percentile([t.mae_atr for t in pool], 75.0)
    mfe_p65 = percentile([t.mfe_atr for t in pool], 65.0)
    rec_sl = round(max(0.75, min(2.5, (mae_p75 if mae_p75 > 0.05 else 1.2) * 1.10)), 2)
    raw_rr = (mfe_p65 / rec_sl) if (rec_sl > 0.0 and mfe_p65 > 0.0) else 1.5
    rec_rr = round(max(1.0, min(3.5, raw_rr)), 2)
    return mae_p75, mfe_p65, rec_sl, rec_rr


def _segment_trades(trades: Sequence[SimulatedTrade]) -> tuple[SegmentSummary, ...]:
    buckets: dict[tuple[str, str], list[SimulatedTrade]] = defaultdict(list)
    for t in trades:
        sess = t.session or "FUERA_SESION"
        reg = t.regime or "unknown"
        buckets[(sess, reg)].append(t)

    out: list[SegmentSummary] = []
    for (sess, reg), items in buckets.items():
        n = len(items)
        if n < 3:
            continue
        wins = sum(1 for t in items if t.net_pnl > 0.0)
        wr = (wins / n) * 100.0
        exp_r = sum(t.r_multiple for t in items) / n
        bayes_r = bayesian_shrink_expectancy(exp_r, n, prior_weight=8.0)
        mae_p75, mfe_p65, _, _ = _mae_mfe_recommendations(items)
        out.append(
            SegmentSummary(
                session=sess,
                regime=reg,
                trades=n,
                win_rate=wr,
                expectancy_r=exp_r,
                bayesian_r=bayes_r,
                mae_p75_atr=mae_p75,
                mfe_p65_atr=mfe_p65,
            )
        )
    out.sort(key=lambda s: (s.bayesian_r, s.trades), reverse=True)
    return tuple(out)


class WalkForwardEvaluator:
    """Evalúa Playbooks compatibles en 70% Estudio -> 30% Examen a Ciegas (cero look-ahead)."""

    def evaluate(
        self,
        candles: Sequence[Candle],
        *,
        market: MarketType | None = None,
        group_ids: Sequence[str] = CORE_GROUP_IDS,
        engine_params: EngineParams | None = None,
        backtest_config: BacktestConfig | None = None,
        variants: Sequence[StudyVariant] = DEFAULT_STUDY_VARIANTS,
        study_ratio: float = 0.70,
        min_study_trades: int = 25,
        min_oos_trades: int = 8,
        broker_profile: str = "crypto_futures",
        on_progress: Callable[[int, str], None] | None = None,
    ) -> WalkForwardReport:
        closed = sorted(
            (c for c in candles if c.is_closed),
            key=lambda c: c.open_time_ms,
        )
        params = engine_params or EngineParams()
        cfg = backtest_config or BacktestConfig()

        if not closed:
            return WalkForwardReport(
                symbol="",
                timeframe="",
                market=market or MarketType.CRYPTO,
                total_candles=0,
                study_candles=0,
                oos_candles=0,
                results=(),
                insights=(),
                best_validated=None,
            )

        symbol = closed[0].symbol.upper()
        timeframe = closed[0].timeframe
        resolved_market = market or closed[0].market

        # Respetar incompatibilidad dura de volumen real (VWAP solo en Cripto)
        eligible_groups = [
            gid
            for gid in group_ids
            if not (gid == "flujo_intradia_vwap" and resolved_market is MarketType.FOREX)
        ]

        ratio = max(0.50, min(0.85, float(study_ratio)))
        split_idx = int(len(closed) * ratio)
        warmup = min(cfg.warmup_candles, max(50, split_idx // 3))
        if split_idx <= warmup or (len(closed) - split_idx) < 20:
            return WalkForwardReport(
                symbol=symbol,
                timeframe=timeframe,
                market=resolved_market,
                total_candles=len(closed),
                study_candles=split_idx,
                oos_candles=max(0, len(closed) - split_idx),
                results=(),
                insights=(),
                best_validated=None,
            )

        study_slice = closed[:split_idx]
        # OOS usa estrictamente velas previas [split_idx - warmup : split_idx] SOLO como warmup causal;
        # las velas evaluadas son exactamente closed[split_idx:] -> 0% look-ahead bias
        oos_start = max(0, split_idx - warmup)
        oos_slice = closed[oos_start:]
        oos_warmup = split_idx - oos_start

        study_cfg = BacktestConfig(
            initial_capital=cfg.initial_capital,
            risk_per_trade_pct=cfg.risk_per_trade_pct,
            commission_bps=cfg.commission_bps,
            spread_bps=cfg.spread_bps,
            max_hold_candles=cfg.max_hold_candles,
            close_on_opposite_signal=cfg.close_on_opposite_signal,
            warmup_candles=warmup,
        )
        oos_cfg = BacktestConfig(
            initial_capital=cfg.initial_capital,
            risk_per_trade_pct=cfg.risk_per_trade_pct,
            commission_bps=cfg.commission_bps,
            spread_bps=cfg.spread_bps,
            max_hold_candles=cfg.max_hold_candles,
            close_on_opposite_signal=cfg.close_on_opposite_signal,
            warmup_candles=oos_warmup,
        )

        total_steps = max(1, len(eligible_groups) * (len(variants) + 1))
        done_steps = 0
        now_utc = datetime.now(tz=UTC)
        results: list[GroupStudyResult] = []
        insights: list[LearnedInsight] = []

        for gid in eligible_groups:
            # 1) Fase de Estudio (70%): elegir mejor variante por expectativa Bayesiana
            best_var = variants[0]
            best_study_res: BacktestResult | None = None
            best_study_score = float("-inf")

            for var in variants:
                res = run_group_backtest(
                    study_slice,
                    gid,
                    engine_params=params,
                    config=study_cfg,
                    override_sl_atr_mult=var.sl_atr_mult,
                    override_rr_reward=var.rr_reward,
                    broker_profile=broker_profile,
                )
                score = bayesian_shrink_expectancy(
                    res.metrics.expectancy_r,
                    res.metrics.total_trades,
                )
                if best_study_res is None or score > best_study_score:
                    best_study_score = score
                    best_study_res = res
                    best_var = var
                done_steps += 1
                if on_progress is not None:
                    pct = int((done_steps / total_steps) * 100)
                    on_progress(pct, f"Estudiando {gid} ({var.sl_atr_mult:g}×ATR / 1:{var.rr_reward:g})...")

            assert best_study_res is not None

            # 2) Fase de Examen a Ciegas OOS (30%): evaluar SOLO la variante elegida en Estudio
            oos_res = run_group_backtest(
                oos_slice,
                gid,
                engine_params=params,
                config=oos_cfg,
                override_sl_atr_mult=best_var.sl_atr_mult,
                override_rr_reward=best_var.rr_reward,
                broker_profile=broker_profile,
            )
            done_steps += 1
            if on_progress is not None:
                pct = int((done_steps / total_steps) * 100)
                on_progress(pct, f"Examen a ciegas OOS para {gid}...")

            st_m = best_study_res.metrics
            oos_m = oos_res.metrics
            oos_pf = 9.99 if oos_m.profit_factor == float("inf") else oos_m.profit_factor
            st_pf = 9.99 if st_m.profit_factor == float("inf") else st_m.profit_factor
            bayes_r = bayesian_shrink_expectancy(oos_m.expectancy_r, oos_m.total_trades)
            bayes_wr = bayesian_shrink_win_rate(oos_m.wins, oos_m.total_trades)

            all_trades = (*best_study_res.trades, *oos_res.trades)
            mae_p75, mfe_p65, rec_sl, rec_rr = _mae_mfe_recommendations(all_trades)
            segments = _segment_trades(all_trades)

            if st_m.total_trades < min_study_trades or oos_m.total_trades < min_oos_trades:
                verdict = StudyVerdict.MUESTRA_INSUFICIENTE
                summary = (
                    f"Muestra insuficiente ({st_m.total_trades} en estudio / {oos_m.total_trades} OOS; "
                    f"mínimo {min_study_trades}/{min_oos_trades})."
                )
            elif oos_m.expectancy_r > 0.0 and oos_pf > 1.05 and bayes_r > 0.0:
                verdict = StudyVerdict.VALIDADO
                best_seg = f" · Destaca en {segments[0].session}/{segments[0].regime}" if segments else ""
                summary = (
                    f"Validado en examen a ciegas: {oos_m.expectancy_r:+.2f}R "
                    f"(Bayes {bayes_r:+.2f}R, PF {oos_pf:.2f}, {oos_m.total_trades} trades OOS){best_seg}."
                )
            else:
                verdict = StudyVerdict.SOBREAJUSTADO
                if st_m.expectancy_r > 0.0:
                    summary = (
                        f"Sobreajustado/Descartado: ganó en estudio ({st_m.expectancy_r:+.2f}R) "
                        f"pero cayó en examen a ciegas ({oos_m.expectancy_r:+.2f}R, PF {oos_pf:.2f})."
                    )
                else:
                    summary = (
                        f"Descartado: expectativa negativa tanto en estudio ({st_m.expectancy_r:+.2f}R) "
                        f"como en examen a ciegas ({oos_m.expectancy_r:+.2f}R)."
                    )

            g_res = GroupStudyResult(
                symbol=symbol,
                timeframe=timeframe,
                strategy_group_id=gid,
                verdict=verdict,
                sl_atr_mult=best_var.sl_atr_mult,
                rr_reward=best_var.rr_reward,
                study_trades=st_m.total_trades,
                study_win_rate=st_m.win_rate_pct,
                study_pf=st_pf,
                study_expectancy_r=st_m.expectancy_r,
                study_max_dd=st_m.max_drawdown_pct,
                oos_trades=oos_m.total_trades,
                oos_win_rate=oos_m.win_rate_pct,
                oos_pf=oos_pf,
                oos_expectancy_r=oos_m.expectancy_r,
                oos_max_dd=oos_m.max_drawdown_pct,
                bayesian_win_rate=bayes_wr,
                bayesian_r=bayes_r,
                mae_p75_atr=mae_p75,
                mfe_p65_atr=mfe_p65,
                recommended_sl_atr=rec_sl,
                recommended_rr=rec_rr,
                segments=segments,
                summary=summary,
            )
            results.append(g_res)

            # Ficha global (session="ALL", regime="ALL")
            insights.append(
                LearnedInsight(
                    symbol=symbol,
                    timeframe=timeframe,
                    strategy_group_id=gid,
                    session="ALL",
                    regime="ALL",
                    verdict=verdict.value,
                    study_trades=st_m.total_trades,
                    oos_trades=oos_m.total_trades,
                    win_rate_oos=oos_m.win_rate_pct,
                    profit_factor_oos=oos_pf,
                    expectancy_r_oos=oos_m.expectancy_r,
                    bayesian_r=bayes_r,
                    max_dd_oos=oos_m.max_drawdown_pct,
                    mae_p75_atr=mae_p75,
                    mfe_p65_atr=mfe_p65,
                    recommended_sl_atr=rec_sl,
                    recommended_rr=rec_rr,
                    updated_at=now_utc,
                    summary=summary,
                )
            )
            # Fichas por segmento (sesión + régimen) para estrategias validadas
            if verdict is StudyVerdict.VALIDADO:
                for seg in segments[:4]:
                    insights.append(
                        LearnedInsight(
                            symbol=symbol,
                            timeframe=timeframe,
                            strategy_group_id=gid,
                            session=seg.session,
                            regime=seg.regime,
                            verdict=verdict.value,
                            study_trades=seg.trades,
                            oos_trades=oos_m.total_trades,
                            win_rate_oos=seg.win_rate,
                            profit_factor_oos=oos_pf,
                            expectancy_r_oos=seg.expectancy_r,
                            bayesian_r=seg.bayesian_r,
                            max_dd_oos=oos_m.max_drawdown_pct,
                            mae_p75_atr=seg.mae_p75_atr,
                            mfe_p65_atr=seg.mfe_p65_atr,
                            recommended_sl_atr=rec_sl,
                            recommended_rr=rec_rr,
                            updated_at=now_utc,
                            summary=f"{seg.session}/{seg.regime}: {seg.bayesian_r:+.2f}R ({seg.trades} trades)",
                        )
                    )

        verdict_rank = {
            StudyVerdict.VALIDADO: 2,
            StudyVerdict.MUESTRA_INSUFICIENTE: 1,
            StudyVerdict.SOBREAJUSTADO: 0,
        }
        results.sort(key=lambda r: (verdict_rank[r.verdict], r.bayesian_r), reverse=True)
        validated = [r for r in results if r.verdict is StudyVerdict.VALIDADO]
        best_val = validated[0] if validated else None

        if on_progress is not None:
            on_progress(100, "Auto-Estudio completado.")

        return WalkForwardReport(
            symbol=symbol,
            timeframe=timeframe,
            market=resolved_market,
            total_candles=len(closed),
            study_candles=len(study_slice),
            oos_candles=len(closed) - split_idx,
            results=tuple(results),
            insights=tuple(insights),
            best_validated=best_val,
        )
