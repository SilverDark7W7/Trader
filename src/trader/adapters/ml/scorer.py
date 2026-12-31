"""Motor híbrido Bayesiano O(1) + Regresión Logística L2 en Python puro (< 100 µs/inferencia)."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from datetime import UTC, datetime

from trader.domain.journal.context import LearnedInsight
from trader.domain.learning.gbdt import GBDT_MODEL_TYPE, GBDTDepth2Model
from trader.domain.learning.models import (
    BayesianBucket,
    ModelWeights,
    ScoreDirection,
    ScoreReason,
    SignalFeatures,
    SignalScore,
)

from trader.domain.models import MarketType

POOL_SYMBOL_PREFIX = "__POOL_"


def market_pool_symbol(market: MarketType | str) -> str:
    """Clave sintética de pool por mercado (ej. '__POOL_CRYPTO__' / '__POOL_FOREX__')."""
    val = market.value if isinstance(market, MarketType) else str(market)
    return f"{POOL_SYMBOL_PREFIX}{val.strip().upper()}__"


def _infer_market_label(market: MarketType | str) -> str:
    val = market.value if isinstance(market, MarketType) else str(market)
    return "Cripto" if val.strip().lower() == "crypto" else "Forex"


def _infer_market_from_symbol(symbol: str) -> str:
    sym = symbol.upper()
    if sym.startswith(POOL_SYMBOL_PREFIX) and sym.endswith("__"):
        return sym[len(POOL_SYMBOL_PREFIX) : -2].lower()
    if any(sym.endswith(suf) and len(sym) > len(suf) for suf in ("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")):
        return "crypto"
    return "forex"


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
    # Percepción Avanzada: Futuros de Cripto (Mejora 1) + Acción del Precio (Mejora 2)
    "funding_rate_bps",
    "oi_change_pct",
    "taker_imbalance",
    "ema_extension_atr",
    "wick_rejection_ratio",
    "sr_clearance_atr",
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
    """Convierte SignalFeatures en un vector numérico determinístico de 16 dimensiones."""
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
        max(-50.0, min(50.0, float(features.funding_rate_bps))),
        max(-25.0, min(25.0, float(features.oi_change_pct))),
        max(-1.0, min(1.0, float(features.taker_imbalance))),
        max(-8.0, min(8.0, float(features.ema_extension_atr))),
        max(0.0, min(1.0, float(features.wick_rejection_ratio))),
        max(0.0, min(5.0, float(features.sr_clearance_atr))),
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
    if name == "funding_rate_bps":
        return (
            f"Funding saludable ({features.funding_rate_bps:+.1f} bps)"
            if positive
            else f"Alerta: Funding muy crowded contra entrada ({features.funding_rate_bps:+.1f} bps)"
        )
    if name == "oi_change_pct":
        return (
            f"OI subiendo {features.oi_change_pct:+.1f}% con impulso"
            if positive
            else f"Open Interest sin respaldo ({features.oi_change_pct:+.1f}%)"
        )
    if name == "taker_imbalance":
        side_txt = features.side.value.upper()
        return (
            f"Flujo Taker apoya {side_txt} ({features.taker_imbalance:+.2f})"
            if positive
            else f"Flujo Taker en contra de {side_txt} ({features.taker_imbalance:+.2f})"
        )
    if name == "ema_extension_atr":
        return (
            f"Entrada cerca de media ({features.ema_extension_atr:+.2f}× ATR)"
            if positive
            else f"Precio estirado respecto a EMA ({features.ema_extension_atr:+.2f}× ATR)"
        )
    if name == "wick_rejection_ratio":
        return (
            f"Cierre limpio sin mecha de rechazo ({features.wick_rejection_ratio:.2f})"
            if positive
            else f"Mecha de rechazo en contra ({features.wick_rejection_ratio:.2f})"
        )
    if name == "sr_clearance_atr":
        return (
            f"Camino estructural despejado ({features.sr_clearance_atr:.1f}× ATR)"
            if positive
            else f"Obstáculo estructural cercano ({features.sr_clearance_atr:.1f}× ATR)"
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
        self._shrinkage_k = 15.0
        self._weights: ModelWeights | None = weights
        self._gbdt_model: GBDTDepth2Model | None = None
        self._drift_active: bool = False
        # Nivel 2 (par específico): (symbol, timeframe, strategy_group_id, regime, mtf_aligned, session)
        self._buckets: dict[tuple[str, str, str, str, str, str], BayesianBucket] = {}
        self._group_totals: dict[tuple[str, str, str], tuple[float, float, float]] = {}
        # Nivel 1 (pool compartido por mercado + temporalidad estricta — nunca mezcla 1m con 15m ni Cripto con Forex)
        self._market_buckets: dict[tuple[str, str, str, str, str, str], BayesianBucket] = {}
        self._market_group_totals: dict[tuple[str, str, str], tuple[float, float, float]] = {}
        self._market_tf_totals: dict[tuple[str, str], tuple[float, float, float]] = {}
        if weights is not None:
            self.reload_weights(weights)
        if insights:
            self.seed_from_insights(insights)
        if buckets:
            self.load_buckets(buckets)

    def set_drift_flag(self, is_drift: bool) -> None:
        with self._lock:
            self._drift_active = bool(is_drift)

    def reload_weights(self, weights: ModelWeights | None) -> None:
        gbdt: GBDTDepth2Model | None = None
        if (
            weights is not None
            and weights.model_type == GBDT_MODEL_TYPE
            and isinstance(weights.model_payload, dict)
        ):
            try:
                gbdt = GBDTDepth2Model.from_dict(weights.model_payload)
            except Exception:
                gbdt = None
        with self._lock:
            self._weights = weights
            self._gbdt_model = gbdt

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
                sym_u = b.symbol.upper()
                key = (
                    sym_u,
                    b.timeframe,
                    b.strategy_group_id,
                    b.regime.lower(),
                    b.mtf_aligned.lower(),
                    b.session.upper(),
                )
                if sym_u.startswith(POOL_SYMBOL_PREFIX):
                    mkt_val = _infer_market_from_symbol(sym_u)
                    mkey = (
                        mkt_val,
                        b.timeframe,
                        b.strategy_group_id,
                        b.regime.lower(),
                        b.mtf_aligned.lower(),
                        b.session.upper(),
                    )
                    prev_m = self._market_buckets.get(mkey)
                    if prev_m is not None:
                        dw = b.wins - prev_m.wins
                        dl = b.losses - prev_m.losses
                        dr = b.total_r - prev_m.total_r
                    else:
                        dw, dl, dr = b.wins, b.losses, b.total_r
                    self._market_buckets[mkey] = b
                    mgkey = (mkt_val, b.timeframe, b.strategy_group_id)
                    pw, pl, pr = self._market_group_totals.get(mgkey, (0.0, 0.0, 0.0))
                    self._market_group_totals[mgkey] = (pw + dw, pl + dl, pr + dr)
                    mtkey = (mkt_val, b.timeframe)
                    tw, tl, tr = self._market_tf_totals.get(mtkey, (0.0, 0.0, 0.0))
                    self._market_tf_totals[mtkey] = (tw + dw, tl + dl, tr + dr)
                else:
                    prev_b = self._buckets.get(key)
                    if prev_b is not None:
                        dw = b.wins - prev_b.wins
                        dl = b.losses - prev_b.losses
                        dr = b.total_r - prev_b.total_r
                    else:
                        dw, dl, dr = b.wins, b.losses, b.total_r
                    self._buckets[key] = b
                    gkey = (sym_u, b.timeframe, b.strategy_group_id)
                    pw, pl, pr = self._group_totals.get(gkey, (0.0, 0.0, 0.0))
                    self._group_totals[gkey] = (pw + dw, pl + dl, pr + dr)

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
        market: MarketType | None = None,
        now: datetime | None = None,
        update_market_pool: bool = True,
    ) -> BayesianBucket:
        """Actualización incremental O(1) en 2 niveles: par específico + pool compartido (market, timeframe)."""
        ts = now or datetime.now(tz=UTC)
        sym = symbol.upper()
        reg = (regime or "unknown").lower()
        mtf_k = _mtf_key(mtf_aligned)
        sess = (session or "FUERA_SESION").upper()
        won = 1.0 if r_multiple > 0.0 else 0.0
        lost = 0.0 if r_multiple > 0.0 else 1.0
        mkt_val = market.value if market is not None else _infer_market_from_symbol(sym)

        key = (sym, timeframe, strategy_group_id, reg, mtf_k, sess)
        gkey = (sym, timeframe, strategy_group_id)
        mkey = (mkt_val, timeframe, strategy_group_id, reg, mtf_k, sess)
        mgkey = (mkt_val, timeframe, strategy_group_id)
        mtkey = (mkt_val, timeframe)
        pool_sym = market_pool_symbol(mkt_val)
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

            if update_market_pool:
                prev_m = self._market_buckets.get(mkey)
                updated_m = BayesianBucket(
                    symbol=pool_sym,
                    timeframe=timeframe,
                    strategy_group_id=strategy_group_id,
                    regime=reg,
                    mtf_aligned=mtf_k,
                    session=sess,
                    wins=(prev_m.wins if prev_m is not None else 0.0) + won,
                    losses=(prev_m.losses if prev_m is not None else 0.0) + lost,
                    total_r=(prev_m.total_r if prev_m is not None else 0.0) + float(r_multiple),
                    updated_at=ts,
                )
                self._market_buckets[mkey] = updated_m
                mpw, mpl, mpr = self._market_group_totals.get(mgkey, (0.0, 0.0, 0.0))
                self._market_group_totals[mgkey] = (mpw + won, mpl + lost, mpr + float(r_multiple))
                mtw, mtl, mtr = self._market_tf_totals.get(mtkey, (0.0, 0.0, 0.0))
                self._market_tf_totals[mtkey] = (mtw + won, mtl + lost, mtr + float(r_multiple))
            return updated

    def get_market_pool_bucket(
        self,
        *,
        market: MarketType | str,
        timeframe: str,
        strategy_group_id: str,
        regime: str,
        mtf_aligned: bool | None,
        session: str,
    ) -> BayesianBucket | None:
        mkt_val = market.value if isinstance(market, MarketType) else str(market).lower()
        mkey = (
            mkt_val,
            timeframe,
            strategy_group_id,
            (regime or "unknown").lower(),
            _mtf_key(mtf_aligned),
            (session or "FUERA_SESION").upper(),
        )
        with self._lock:
            return self._market_buckets.get(mkey)

    def _lookup_bayesian(self, features: SignalFeatures) -> tuple[float, float, int, str]:
        """Devuelve (prob_bayes, avg_r_bayes, effective_samples, calibration_origin) con shrinkage jerárquico."""
        sym = features.symbol.upper()
        tf = features.timeframe
        gid = features.strategy_group_id
        reg = (features.regime or "unknown").lower()
        mtf_k = _mtf_key(features.mtf_aligned)
        sess = (features.session or "FUERA_SESION").upper()
        mkt_val = features.market.value
        mkt_lbl = _infer_market_label(features.market)

        with self._lock:
            exact = self._buckets.get((sym, tf, gid, reg, mtf_k, sess))
            gtot = self._group_totals.get((sym, tf, gid))
            m_exact = self._market_buckets.get((mkt_val, tf, gid, reg, mtf_k, sess))
            m_gtot = self._market_group_totals.get((mkt_val, tf, gid))
            m_tftot = self._market_tf_totals.get((mkt_val, tf))

        # Nivel 1: Pool compartido del mercado + temporalidad (estrictamente aislado)
        mkt_n = 0.0
        mkt_p = max(0.15, min(0.85, float(features.historical_win_rate)))
        mkt_r = 0.0
        if m_tftot is not None:
            tw, tl, tr = m_tftot
            mkt_n = tw + tl
            if mkt_n > 0.0:
                mkt_p = (tw + 4.0) / (mkt_n + 8.0)
                mkt_r = tr / (mkt_n + 6.0)
        if m_gtot is not None:
            mgw, mgl, mgr = m_gtot
            mg_n = mgw + mgl
            if mg_n > 0.0:
                mkt_n = max(mkt_n, mg_n)
                mkt_p = (mgw + 4.0 * mkt_p) / (mg_n + 4.0)
                mkt_r = (mgr + 4.0 * mkt_r) / (mg_n + 4.0)
        if m_exact is not None and m_exact.total > 0.0:
            prior_s = 6.0
            mkt_p = (m_exact.wins + prior_s * mkt_p) / (m_exact.total + prior_s)
            mkt_r = (m_exact.total_r + prior_s * mkt_r) / (m_exact.total + prior_s)
            mkt_n = max(mkt_n, m_exact.total)

        # Nivel 2: Par específico
        sym_n = 0.0
        sym_p = mkt_p
        sym_r = mkt_r
        if gtot is not None:
            gw, gl, gr = gtot
            sym_n = gw + gl
            if sym_n > 0.0:
                sym_p = (gw + 4.0 * mkt_p) / (sym_n + 4.0)
                sym_r = (gr + 4.0 * mkt_r) / (sym_n + 4.0)
        if exact is not None and exact.total > 0.0:
            prior_s = 6.0
            sym_p = (exact.wins + prior_s * sym_p) / (exact.total + prior_s)
            sym_r = (exact.total_r + prior_s * sym_r) / (exact.total + prior_s)
            sym_n = max(sym_n, exact.total)

        # Mezcla Empirical Bayes (shrinkage): w_sym = n_sym / (n_sym + k)
        if mkt_n > 0.0:
            w_sym = sym_n / (sym_n + self._shrinkage_k)
            p_final = w_sym * sym_p + (1.0 - w_sym) * mkt_p
            r_final = w_sym * sym_r + (1.0 - w_sym) * mkt_r
        else:
            p_final = sym_p
            r_final = sym_r

        n_sym_int = int(round(sym_n))
        n_mkt_int = int(round(mkt_n))
        eff_n = max(n_sym_int, n_mkt_int)
        if n_sym_int >= self._min_samples:
            origin = f"par: {n_sym_int}"
        elif n_mkt_int >= self._min_samples:
            origin = f"pool {mkt_lbl} {tf}: {n_mkt_int}"
        else:
            origin = ""
        return p_final, r_final, eff_n, origin

    def score(self, features: SignalFeatures) -> SignalScore:
        """Evalúa una señal 4/4 cerrada en < 100 µs con Top 3 razones explicables (+/-)."""
        bayes_p, _bayes_r, sample_n, cal_origin = self._lookup_bayesian(features)
        rr = max(0.25, float(features.rr_ratio))

        with self._lock:
            weights = self._weights
            gbdt_model = self._gbdt_model
            drift_flag = self._drift_active

        pool_sym = market_pool_symbol(features.market)
        has_matching_gbdt = (
            weights is not None
            and gbdt_model is not None
            and weights.model_type == GBDT_MODEL_TYPE
            and weights.symbol.upper() in (features.symbol.upper(), pool_sym)
            and weights.timeframe == features.timeframe
        )
        has_matching_weights = has_matching_gbdt or (
            weights is not None
            and weights.symbol.upper() in (features.symbol.upper(), pool_sym)
            and weights.timeframe == features.timeframe
            and 1 <= len(weights.weights) <= len(FEATURE_NAMES)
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
            funding_rate_bps=features.funding_rate_bps,
            oi_change_pct=features.oi_change_pct,
            taker_imbalance=features.taker_imbalance,
            ema_extension_atr=features.ema_extension_atr,
            wick_rejection_ratio=features.wick_rejection_ratio,
            sr_clearance_atr=features.sr_clearance_atr,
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
        if has_matching_gbdt and gbdt_model is not None and weights is not None:
            vec = extract_feature_vector(enriched)
            prob_gbdt = gbdt_model.predict_proba(vec)
            prob_tp = max(0.05, min(0.95, 0.65 * prob_gbdt + 0.35 * bayes_p))
            source = "hybrid_gbdt"
            cal_origin = f"GBDT v{weights.version}" + (f" · {cal_origin}" if cal_origin else "")

            slope = prob_tp * (1.0 - prob_tp)
            saabas = gbdt_model.explain_prediction(vec)
            contribs_g = sorted(saabas.items(), key=lambda kv: abs(kv[1]), reverse=True)
            for name, c_logit in contribs_g[:3]:
                impact_pct = round(c_logit * slope * 100.0, 1)
                if abs(impact_pct) < 0.2:
                    continue
                direction_g: ScoreDirection = "+" if impact_pct > 0 else "-"
                reasons.append(
                    ScoreReason(
                        label=_human_feature_label(name, enriched, impact_pct > 0),
                        impact_pct=impact_pct,
                        direction=direction_g,
                    )
                )
        elif has_matching_weights and weights is not None:
            vec = extract_feature_vector(enriched)
            base_logit = weights.bias
            z = base_logit
            contribs: list[tuple[float, str]] = []
            # Compatibilidad retroactiva: si los pesos guardados tienen menos dimensiones, completar con 0.0
            n_w = len(weights.weights)
            for idx, name in enumerate(FEATURE_NAMES):
                if idx >= n_w:
                    continue
                std = weights.stds[idx] if idx < len(weights.stds) and weights.stds[idx] > 1e-9 else 1.0
                mean_v = weights.means[idx] if idx < len(weights.means) else 0.0
                x_norm = (vec[idx] - mean_v) / std
                c_logit = weights.weights[idx] * x_norm
                z += c_logit
                contribs.append((c_logit, name))

            prob_logistic = _sigmoid(z)
            # Combinación híbrida: 65% logística calibrada + 35% Bayesiano O(1) reciente
            prob_tp = max(0.05, min(0.95, 0.65 * prob_logistic + 0.35 * bayes_p))
            source = "hybrid_logistic"
            cal_origin = f"Logística v{weights.version}" + (f" · {cal_origin}" if cal_origin else "")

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
            calibration_origin=cal_origin,
        )

    @staticmethod
    def _heuristic_reasons(features: SignalFeatures, prob: float) -> tuple[ScoreReason, ...]:
        out: list[ScoreReason] = []
        side_txt = features.side.value.upper()
        # Razones explicables de Futuros de Cripto cuando hay señal clara
        crowding_bps = (
            features.funding_rate_bps
            if features.side.value == "buy"
            else -features.funding_rate_bps
        )
        if crowding_bps >= 5.0:
            out.append(
                ScoreReason(
                    f"Alerta: Funding muy crowded contra entrada ({features.funding_rate_bps:+.1f} bps)",
                    -7.0,
                    "-",
                )
            )
        if abs(features.taker_imbalance) >= 0.15:
            if features.taker_imbalance > 0:
                out.append(
                    ScoreReason(
                        f"Flujo Taker apoya {side_txt} ({features.taker_imbalance:+.2f})",
                        5.0,
                        "+",
                    )
                )
            else:
                out.append(
                    ScoreReason(
                        f"Flujo Taker en contra de {side_txt} ({features.taker_imbalance:+.2f})",
                        -5.0,
                        "-",
                    )
                )
        if features.oi_change_pct >= 1.0:
            out.append(
                ScoreReason(
                    f"OI subiendo {features.oi_change_pct:+.1f}% con impulso",
                    4.0,
                    "+",
                )
            )
        if features.wick_rejection_ratio >= 0.45:
            out.append(
                ScoreReason(
                    f"Mecha de rechazo en contra ({features.wick_rejection_ratio:.2f})",
                    -5.0,
                    "-",
                )
            )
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
