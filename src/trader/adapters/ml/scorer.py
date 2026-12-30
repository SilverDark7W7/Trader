"""Motor híbrido Bayesiano O(1) + Regresión Logística L2 en Python puro (< 100 µs/inferencia)."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from datetime import UTC, datetime

from trader.domain.journal.context import LearnedInsight
from trader.domain.learning.models import (
    BayesianBucket,
    ModelWeights,
    ScoreDirection,
    ScoreReason,
    SignalFeatures,
    SignalScore,
)

FEATURE_NAMES: tuple[str, ...] = (
    "adx",
    "atr_pct",
    "mtf_aligned",
    "is_trending",
    "is_ranging",
    "is_squeeze",
    "is_ny_or_london",
    "relative_volume",
    "rr_ratio",
    "historical_win_rate",
)


def _sigmoid(z: float) -> float:
    clamped = max(-20.0, min(20.0, float(z)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _logit(p: float) -> float:
    clamped = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(clamped / (1.0 - clamped))


def _mtf_key(mtf_aligned: bool | None) -> str:
    if mtf_aligned is True:
        return "true"
    if mtf_aligned is False:
        return "false"
    return "unknown"


def extract_feature_vector(features: SignalFeatures) -> tuple[float, ...]:
    """Convierte SignalFeatures en un vector numérico determinístico de 10 dimensiones."""
    reg = (features.regime or "").strip().lower()
    sess = (features.session or "").strip().upper()
    mtf_val = 1.0 if features.mtf_aligned is True else (-1.0 if features.mtf_aligned is False else 0.0)
    return (
        max(0.0, min(100.0, float(features.adx))),
        max(0.0, min(10.0, float(features.atr_pct))),
        mtf_val,
        1.0 if reg == "trending" else 0.0,
        1.0 if reg == "ranging" else 0.0,
        1.0 if reg == "squeeze" else 0.0,
        1.0 if sess in ("LONDRES", "NY") else 0.0,
        max(0.0, min(6.0, float(features.relative_volume))),
        max(0.25, min(6.0, float(features.rr_ratio))),
        max(0.05, min(0.95, float(features.historical_win_rate))),
    )


def _human_feature_label(name: str, features: SignalFeatures, positive: bool) -> str:
    reg = (features.regime or "desconocido").upper()
    sess = (features.session or "N/D").upper()
    if name == "mtf_aligned":
        if features.mtf_aligned is True:
            return "A favor de la temporalidad superior (MTF)"
        if features.mtf_aligned is False:
            return "En contra de la temporalidad superior (MTF)"
        return "MTF neutral"
    if name == "adx":
        return (
            f"Fuerza direccional saludable (ADX {features.adx:.1f})"
            if positive
            else f"Fuerza ADX poco favorable ({features.adx:.1f})"
        )
    if name == "atr_pct":
        return (
            f"Volatilidad ATR adecuada ({features.atr_pct:.2f}%)"
            if positive
            else f"Volatilidad ATR exigente ({features.atr_pct:.2f}%)"
        )
    if name in ("is_trending", "is_ranging", "is_squeeze"):
        return (
            f"Régimen {reg} favorable para este Playbook"
            if positive
            else f"Régimen {reg} con historial débil"
        )
    if name == "is_ny_or_london":
        return (
            f"Sesión {sess} con buena liquidez histórica"
            if positive
            else f"Sesión {sess} de menor rendimiento"
        )
    if name == "relative_volume":
        src = "Volumen real" if features.has_real_volume else "Expansión ATR"
        return (
            f"{src} sólido ({features.relative_volume:.2f}×)"
            if positive
            else f"{src} moderado ({features.relative_volume:.2f}×)"
        )
    if name == "rr_ratio":
        return (
            f"Relación R:R equilibrada (1:{features.rr_ratio:.1f})"
            if positive
            else f"Objetivo exigente (1:{features.rr_ratio:.1f})"
        )
    if name == "historical_win_rate":
        return (
            f"Historial Bayesiano favorable ({features.historical_win_rate * 100:.0f}%)"
            if positive
            else f"Historial Bayesiano débil ({features.historical_win_rate * 100:.0f}%)"
        )
    return name


class BayesianLogisticScorer:
    """SignalScorer en Python puro: Velocidad Rápida (Bayesiano O(1)) + Profunda (Logística L2)."""

    def __init__(
        self,
        *,
        min_samples_calibrated: int = 15,
        weights: ModelWeights | None = None,
        buckets: Sequence[BayesianBucket] = (),
        insights: Sequence[LearnedInsight] = (),
    ) -> None:
        self._lock = threading.RLock()
        self._min_samples = max(5, int(min_samples_calibrated))
        self._weights: ModelWeights | None = weights
        self._drift_active: bool = False
        # Clave exacta: (symbol, timeframe, strategy_group_id, regime, mtf_aligned, session)
        self._buckets: dict[tuple[str, str, str, str, str, str], BayesianBucket] = {}
        # Clave amplia por grupo: (symbol, timeframe, strategy_group_id)
        self._group_totals: dict[tuple[str, str, str], tuple[float, float, float]] = {}
        if insights:
            self.seed_from_insights(insights)
        if buckets:
            self.load_buckets(buckets)

    def set_drift_flag(self, is_drift: bool) -> None:
        with self._lock:
            self._drift_active = bool(is_drift)

    def reload_weights(self, weights: ModelWeights | None) -> None:
        with self._lock:
            self._weights = weights

    @property
    def current_weights(self) -> ModelWeights | None:
        with self._lock:
            return self._weights

    def clear_pair(self, symbol: str, timeframe: str) -> None:
        """Limpia en memoria pesos y contadores Bayesianos del par/TF sin tocar el Diario."""
        sym = symbol.upper()
        with self._lock:
            if self._weights is not None and (
                self._weights.symbol.upper() == sym and self._weights.timeframe == timeframe
            ):
                self._weights = None
            for k in [k for k in self._buckets if k[0] == sym and k[1] == timeframe]:
                self._buckets.pop(k, None)
            for k in [k for k in self._group_totals if k[0] == sym and k[1] == timeframe]:
                self._group_totals.pop(k, None)

    def load_buckets(self, buckets: Sequence[BayesianBucket]) -> None:
        with self._lock:
            for b in buckets:
                key = (
                    b.symbol.upper(),
                    b.timeframe,
                    b.strategy_group_id,
                    b.regime.lower(),
                    b.mtf_aligned.lower(),
                    b.session.upper(),
                )
                self._buckets[key] = b
                gkey = (b.symbol.upper(), b.timeframe, b.strategy_group_id)
                pw, pl, pr = self._group_totals.get(gkey, (0.0, 0.0, 0.0))
                self._group_totals[gkey] = (pw + b.wins, pl + b.losses, pr + b.total_r)

    def seed_from_insights(self, insights: Sequence[LearnedInsight]) -> None:
        """Siembra priors suavizados desde fichas VALIDADO del Auto-Estudio (sale de WARMUP si hay evidencia)."""
        now = datetime.now(tz=UTC)
        with self._lock:
            for ins in insights:
                if ins.verdict != "VALIDADO":
                    continue
                total_offline = int(ins.study_trades) + int(ins.oos_trades)
                # Con evidencia offline sólida (>=20 totales y >=8 OOS) sembrar lo suficiente para salir de WARMUP
                # manteniendo un techo moderado (20) para que los cierres reales en vivo dominen progresivamente.
                if total_offline >= 20 and ins.oos_trades >= 8:
                    pseudo_n = min(20.0, max(float(self._min_samples), float(ins.oos_trades)))
                else:
                    pseudo_n = min(10.0, max(2.0, float(ins.oos_trades) * 0.5))
                wr = max(0.05, min(0.95, float(ins.win_rate_oos) / 100.0))
                wins = pseudo_n * wr
                losses = pseudo_n * (1.0 - wr)
                tot_r = pseudo_n * float(ins.expectancy_r_oos)
                gkey = (ins.symbol.upper(), ins.timeframe, ins.strategy_group_id)
                prev_g = self._group_totals.get(gkey)
                if prev_g is None or (prev_g[0] + prev_g[1]) < pseudo_n:
                    self._group_totals[gkey] = (wins, losses, tot_r)
                if ins.session != "ALL" or ins.regime != "ALL":
                    key = (
                        ins.symbol.upper(),
                        ins.timeframe,
                        ins.strategy_group_id,
                        (ins.regime or "all").lower(),
                        "unknown",
                        (ins.session or "ALL").upper(),
                    )
                    self._buckets.setdefault(
                        key,
                        BayesianBucket(
                            symbol=ins.symbol.upper(),
                            timeframe=ins.timeframe,
                            strategy_group_id=ins.strategy_group_id,
                            regime=(ins.regime or "all").lower(),
                            mtf_aligned="unknown",
                            session=(ins.session or "ALL").upper(),
                            wins=wins,
                            losses=losses,
                            total_r=tot_r,
                            updated_at=now,
                        ),
                    )

    def update_bayesian_observation(
        self,
        *,
        symbol: str,
        timeframe: str,
        strategy_group_id: str,
        regime: str,
        mtf_aligned: bool | None,
        session: str,
        r_multiple: float,
        now: datetime | None = None,
    ) -> BayesianBucket:
        """Actualización incremental O(1) al cierre de cada operación."""
        ts = now or datetime.now(tz=UTC)
        sym = symbol.upper()
        reg = (regime or "unknown").lower()
        mtf_k = _mtf_key(mtf_aligned)
        sess = (session or "FUERA_SESION").upper()
        won = 1.0 if r_multiple > 0.0 else 0.0
        lost = 0.0 if r_multiple > 0.0 else 1.0

        key = (sym, timeframe, strategy_group_id, reg, mtf_k, sess)
        gkey = (sym, timeframe, strategy_group_id)
        with self._lock:
            prev = self._buckets.get(key)
            updated = BayesianBucket(
                symbol=sym,
                timeframe=timeframe,
                strategy_group_id=strategy_group_id,
                regime=reg,
                mtf_aligned=mtf_k,
                session=sess,
                wins=(prev.wins if prev is not None else 0.0) + won,
                losses=(prev.losses if prev is not None else 0.0) + lost,
                total_r=(prev.total_r if prev is not None else 0.0) + float(r_multiple),
                updated_at=ts,
            )
            self._buckets[key] = updated
            pw, pl, pr = self._group_totals.get(gkey, (0.0, 0.0, 0.0))
            self._group_totals[gkey] = (pw + won, pl + lost, pr + float(r_multiple))
            return updated

    def _lookup_bayesian(self, features: SignalFeatures) -> tuple[float, float, int]:
        """Devuelve (prob_bayes, avg_r_bayes, sample_size) con jerarquía exacta -> grupo -> prior."""
        sym = features.symbol.upper()
        tf = features.timeframe
        gid = features.strategy_group_id
        reg = (features.regime or "unknown").lower()
        mtf_k = _mtf_key(features.mtf_aligned)
        sess = (features.session or "FUERA_SESION").upper()

        with self._lock:
            exact = self._buckets.get((sym, tf, gid, reg, mtf_k, sess))
            gtot = self._group_totals.get((sym, tf, gid))

        # Prior jerárquico: primero el grupo general, luego el contexto exacto
        if gtot is not None:
            gw, gl, gr = gtot
            group_n = gw + gl
            group_p = (gw + 4.0) / (group_n + 8.0)
            group_r = gr / (group_n + 6.0)
        else:
            group_n = 0.0
            group_p = max(0.15, min(0.85, float(features.historical_win_rate)))
            group_r = 0.0

        if exact is not None and exact.total > 0.0:
            # Suavizado jerárquico hacia el promedio del grupo
            prior_strength = 6.0
            p = (exact.wins + prior_strength * group_p) / (exact.total + prior_strength)
            avg_r = (exact.total_r + prior_strength * group_r) / (exact.total + prior_strength)
            return p, avg_r, int(round(max(group_n, exact.total)))

        return group_p, group_r, int(round(group_n))

    def score(self, features: SignalFeatures) -> SignalScore:
        """Evalúa una señal 4/4 cerrada en < 100 µs con Top 3 razones explicables (+/-)."""
        bayes_p, _bayes_r, sample_n = self._lookup_bayesian(features)
        rr = max(0.25, float(features.rr_ratio))

        with self._lock:
            weights = self._weights
            drift_flag = self._drift_active

        has_matching_weights = (
            weights is not None
            and weights.symbol.upper() == features.symbol.upper()
            and weights.timeframe == features.timeframe
            and len(weights.weights) == len(FEATURE_NAMES)
        )

        # Enriquecer historical_win_rate con la estimación Bayesiana actual
        enriched = SignalFeatures(
            symbol=features.symbol,
            timeframe=features.timeframe,
            market=features.market,
            strategy_group_id=features.strategy_group_id,
            side=features.side,
            entry_price=features.entry_price,
            stop_loss=features.stop_loss,
            take_profit=features.take_profit,
            regime=features.regime,
            adx=features.adx,
            atr=features.atr,
            atr_pct=features.atr_pct,
            mtf_aligned=features.mtf_aligned,
            session=features.session,
            relative_volume=features.relative_volume,
            has_real_volume=features.has_real_volume,
            rr_ratio=rr,
            historical_win_rate=bayes_p,
        )

        total_samples = max(
            sample_n,
            (weights.train_samples + weights.oos_samples) if has_matching_weights and weights is not None else 0,
        )

        # Fallback limpio en Warmup: no bloquea entradas y explica claramente recopilación de datos
        if total_samples < self._min_samples and not has_matching_weights:
            base_reasons = self._heuristic_reasons(enriched, bayes_p)
            exp_r = bayes_p * rr - (1.0 - bayes_p) * 1.0
            return SignalScore(
                probability_tp=round(bayes_p, 4),
                expected_r=round(exp_r, 3),
                confidence="Drift" if drift_flag else "Warmup",
                reasons=base_reasons[:3],
                suggested_action="WARMUP",
                risk_multiplier=0.75,
                source="warmup",
                sample_size=total_samples,
            )

        reasons: list[ScoreReason] = []
        if has_matching_weights and weights is not None:
            vec = extract_feature_vector(enriched)
            base_logit = weights.bias
            z = base_logit
            contribs: list[tuple[float, str]] = []
            for idx, name in enumerate(FEATURE_NAMES):
                std = weights.stds[idx] if weights.stds[idx] > 1e-9 else 1.0
                x_norm = (vec[idx] - weights.means[idx]) / std
                c_logit = weights.weights[idx] * x_norm
                z += c_logit
                contribs.append((c_logit, name))

            prob_logistic = _sigmoid(z)
            # Combinación híbrida: 65% logística calibrada + 35% Bayesiano O(1) reciente
            prob_tp = max(0.05, min(0.95, 0.65 * prob_logistic + 0.35 * bayes_p))
            source = "hybrid_logistic"

            # Traducir cada contribución en log-odds a impacto porcentual aproximado alrededor de prob_tp
            slope = prob_tp * (1.0 - prob_tp)
            contribs.sort(key=lambda item: abs(item[0]), reverse=True)
            for c_logit, name in contribs[:3]:
                impact_pct = round(c_logit * slope * 100.0, 1)
                if abs(impact_pct) < 0.2:
                    continue
                direction: ScoreDirection = "+" if impact_pct > 0 else "-"
                reasons.append(
                    ScoreReason(
                        label=_human_feature_label(name, enriched, impact_pct > 0),
                        impact_pct=impact_pct,
                        direction=direction,
                    )
                )
        else:
            # Solo capa Bayesiana rápida (ya con >= min_samples) + ajustes contextuales leves
            z = _logit(bayes_p)
            c_mtf = 0.22 if enriched.mtf_aligned is True else (-0.26 if enriched.mtf_aligned is False else 0.0)
            c_reg = -0.20 if (enriched.regime.lower() == "ranging" and enriched.strategy_group_id != "cazador_rangos") else 0.08
            c_vol = 0.14 if enriched.relative_volume >= 1.5 else (-0.10 if enriched.relative_volume < 1.0 else 0.0)
            prob_tp = max(0.05, min(0.95, _sigmoid(z + c_mtf + c_reg + c_vol)))
            source = "bayesian"
            slope = prob_tp * (1.0 - prob_tp)
            items = [
                ((bayes_p - 0.50) * 100.0, "historical_win_rate"),
                (c_mtf * slope * 100.0, "mtf_aligned"),
                (c_reg * slope * 100.0, "is_trending"),
                (c_vol * slope * 100.0, "relative_volume"),
            ]
            items.sort(key=lambda it: abs(it[0]), reverse=True)
            for impact_pct, name in items[:3]:
                if abs(impact_pct) < 0.5:
                    continue
                direction = "+" if impact_pct > 0 else "-"
                reasons.append(
                    ScoreReason(
                        label=_human_feature_label(name, enriched, impact_pct > 0),
                        impact_pct=round(impact_pct, 1),
                        direction=direction,
                    )
                )

        if not reasons:
            reasons = list(self._heuristic_reasons(enriched, prob_tp))

        expected_r = prob_tp * rr - (1.0 - prob_tp) * 1.0
        if drift_flag:
            confidence = "Drift"
        else:
            confidence = "Calibrado"

        if expected_r >= 0.35 and prob_tp >= 0.60 and not drift_flag:
            action = "OPERAR"
            risk_mult = 1.25
        elif expected_r > 0.0 and prob_tp >= 0.52:
            action = "OPERAR"
            risk_mult = 1.0
        elif expected_r > -0.10 and prob_tp >= 0.44:
            action = "CAUTELA"
            risk_mult = 0.5
        else:
            action = "SALTAR"
            risk_mult = 0.5

        return SignalScore(
            probability_tp=round(prob_tp, 4),
            expected_r=round(expected_r, 3),
            confidence=confidence,
            reasons=tuple(reasons[:3]),
            suggested_action=action,
            risk_multiplier=risk_mult,
            source=source,
            sample_size=total_samples,
        )

    @staticmethod
    def _heuristic_reasons(features: SignalFeatures, prob: float) -> tuple[ScoreReason, ...]:
        out: list[ScoreReason] = []
        if features.mtf_aligned is True:
            out.append(ScoreReason("A favor de la temporalidad superior (MTF)", 6.0, "+"))
        elif features.mtf_aligned is False:
            out.append(ScoreReason("En contra de la temporalidad superior (MTF)", -8.0, "-"))
        reg = (features.regime or "").lower()
        if reg == "ranging" and features.strategy_group_id != "cazador_rangos":
            out.append(ScoreReason("Régimen RANGO reduce probabilidad tendencial", -6.0, "-"))
        elif reg == "trending":
            out.append(ScoreReason("Régimen TENDENCIA respalda la señal", 5.0, "+"))
        out.append(
            ScoreReason(
                f"Calibrando muestra inicial (prior {prob * 100:.0f}%)",
                0.0,
                "neutral",
            )
        )
        return tuple(out[:3])
