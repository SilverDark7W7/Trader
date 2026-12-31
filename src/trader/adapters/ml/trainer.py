"""Entrenador Walk-Forward de Regresión Logística L2 en Python puro y subproceso spawn aislado."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import sqlite3
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson

from trader.adapters.ml.scorer import FEATURE_NAMES, extract_feature_vector
from trader.domain.learning.gbdt import GBDT_MODEL_TYPE, GBDTDepth2Model
from trader.domain.learning.models import (
    ModelWeights,
    SignalFeatures,
    TrainingOutcome,
    TrainingSample,
)
from trader.domain.learning.overlap import collapse_overlapping_events
from trader.domain.learning.time_decay import compute_time_decay_weight
from trader.domain.models import MarketType, Side


def _lower_process_priority() -> None:
    try:
        if os.name == "posix":
            os.nice(10)
        elif sys.platform == "win32":  # pragma: no cover - solo Windows
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)
    except Exception:
        pass


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _fit_logistic_l2(
    xs: list[list[float]],
    ys: list[int],
    *,
    sample_weights: Sequence[float] | None = None,
    l2_lambda: float = 0.25,
    lr: float = 0.12,
    epochs: int = 240,
) -> tuple[list[float], float]:
    """Entrena regresión logística regularizada L2 con pérdida ponderada (Time-Decay) en CPU."""
    n = len(xs)
    d = len(xs[0]) if n else 0
    weights = [0.0] * d
    ws = (
        [max(0.01, float(w)) for w in sample_weights]
        if sample_weights is not None and len(sample_weights) == n
        else [1.0] * n
    )
    sum_w = sum(ws) or 1.0
    pos_w = sum(w for w, y in zip(ws, ys, strict=True) if int(y) > 0)
    pos_rate = (pos_w + 1.0) / (sum_w + 2.0)
    bias = math.log(pos_rate / (1.0 - pos_rate))

    inv_w = 1.0 / sum_w
    for epoch in range(epochs):
        step_lr = lr / (1.0 + 0.005 * epoch)
        grad_w = [0.0] * d
        grad_b = 0.0
        for row, y, w in zip(xs, ys, ws, strict=True):
            z = bias
            for j in range(d):
                z += weights[j] * row[j]
            err = w * (_sigmoid(z) - float(y))
            grad_b += err
            for j in range(d):
                grad_w[j] += err * row[j]
        bias -= step_lr * (grad_b * inv_w)
        for j in range(d):
            weights[j] -= step_lr * (grad_w[j] * inv_w + l2_lambda * weights[j] * inv_w)
    return weights, bias


def _normalize_split(
    raw_train: Sequence[Sequence[float]],
    raw_val: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[list[float]], list[float], list[float]]:
    d = len(FEATURE_NAMES)
    means: list[float] = []
    stds: list[float] = []
    n_t = max(1, len(raw_train))
    for j in range(d):
        col = [r[j] for r in raw_train]
        m = sum(col) / n_t
        var = sum((v - m) ** 2 for v in col) / n_t
        sd = math.sqrt(var) if var > 1e-12 else 1.0
        means.append(m)
        stds.append(sd)
    x_tr = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in raw_train]
    x_va = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in raw_val]
    return x_tr, x_va, means, stds


def _evaluate_preds(
    probs: Sequence[float],
    samples: Sequence[TrainingSample],
    *,
    prob_threshold: float = 0.50,
) -> tuple[float, float]:
    """Calcula (Brier Score, Expectativa en R) sobre predicciones OOS."""
    if not samples:
        return 1.0, 0.0
    brier_sum = 0.0
    selected_rs: list[float] = []
    all_rs: list[float] = []
    for p, s in zip(probs, samples, strict=True):
        brier_sum += (float(p) - float(s.won_tp)) ** 2
        all_rs.append(float(s.r_multiple))
        if p >= prob_threshold:
            selected_rs.append(float(s.r_multiple))
    brier = brier_sum / len(samples)
    exp_r = (sum(selected_rs) / len(selected_rs)) if selected_rs else (sum(all_rs) / len(all_rs))
    return brier, exp_r


def build_purged_expanding_folds(
    ordered: Sequence[TrainingSample],
    *,
    min_oos_samples: int = 20,
    train_ratio: float = 0.70,
) -> list[tuple[list[TrainingSample], list[TrainingSample]]]:
    """Construye 1..5 ventanas expansivas cronológicas con purga temporal (0 fuga futura).

    Excluye de cada `train_fold` cualquier muestra cuyo `resolved_at_iso` sea posterior al
    `opened_at` (`timestamp_iso`) de la primera muestra de `val_fold`.
    """
    n = len(ordered)
    req_oos = max(5, int(min_oos_samples))
    if n < req_oos + 10:
        return []

    def _purge(tr: Sequence[TrainingSample], va: Sequence[TrainingSample]) -> list[TrainingSample]:
        if not va:
            return list(tr)
        val_start = _parse_iso_utc(va[0].timestamp_iso)
        purged: list[TrainingSample] = []
        for s in tr:
            if s.resolved_at_iso:
                res_dt = _parse_iso_utc(s.resolved_at_iso)
                if res_dt > val_start:
                    continue
            purged.append(s)
        return purged

    # Elegir número de ventanas según tamaño limpio disponible
    if n >= 160:
        n_folds = 5
    elif n >= 80:
        n_folds = 4
    elif n >= 40:
        n_folds = 3
    else:
        n_folds = 1

    if n_folds == 1:
        split_idx = max(12, min(n - req_oos, int(round(n * train_ratio))))
        tr = _purge(ordered[:split_idx], ordered[split_idx:])
        va = list(ordered[split_idx:])
        return [(tr, va)] if (len(tr) >= 10 and len(va) >= req_oos) else []

    init_train = max(12, min(n - req_oos, int(round(n * 0.40))))
    oos_pool = n - init_train
    if oos_pool < req_oos:
        init_train = max(12, n - req_oos)
        oos_pool = n - init_train

    folds: list[tuple[list[TrainingSample], list[TrainingSample]]] = []
    base_sz = oos_pool // n_folds
    rem = oos_pool % n_folds
    cursor = init_train
    for f_i in range(n_folds):
        sz = base_sz + (1 if f_i < rem else 0)
        if sz <= 0:
            continue
        va = list(ordered[cursor : cursor + sz])
        tr = _purge(ordered[:cursor], va)
        cursor += sz
        if len(tr) >= 10 and len(va) >= 3:
            folds.append((tr, va))
    return folds


def _time_decay_weights_for(
    samples: Sequence[TrainingSample],
    ref_dt: datetime,
    *,
    enabled: bool,
    half_life_days: float,
    min_weight: float,
) -> list[float]:
    if not enabled:
        return [1.0] * len(samples)
    return [
        compute_time_decay_weight(
            _parse_iso_utc(s.timestamp_iso),
            ref_dt,
            half_life_days=half_life_days,
            min_weight=min_weight,
        )
        for s in samples
    ]


def train_walk_forward_logistic(
    samples: Sequence[TrainingSample],
    *,
    symbol: str,
    timeframe: str,
    previous_weights: ModelWeights | None = None,
    min_total_samples: int = 20,
    min_oos_samples: int = 20,
    train_ratio: float = 0.70,
    time_decay_enabled: bool = True,
    half_life_days: float = 45.0,
    min_sample_weight: float = 0.15,
    gbdt_min_samples: int = 200,
    now: datetime | None = None,
) -> TrainingOutcome:
    """Entrenamiento Walk-Forward Multi-Ventana purgado + Torneo Campeón (Logística L2) vs Retador (GBDT d=2).

    Candado estricto de calidad OOS:
    1. `total_oos_samples >= min_oos_samples` (default 20),
    2. `brier_oos < 0.25` y `brier_oos <= brier_baseline`,
    3. `expected_r_oos > 0.0` neto tras comisiones,
    4. Estabilidad multi-ventana: con >= 3 folds, al menos 60% con `expected_r_fold > 0.0`.
    5. Retador `GBDT_D2` solo compite con `n >= gbdt_min_samples` (default 200) y solo gana si
       supera claramente a `LOGISTIC_L2` (principio de parsimonia).
    """
    sym = symbol.upper()
    ts = now or datetime.now(tz=UTC)
    filtered_samples = [s for s in samples if abs(float(s.r_multiple)) <= 10.0]
    if any(s.resolved_at_iso for s in filtered_samples):
        filtered_samples = collapse_overlapping_events(
            filtered_samples,
            key_fn=lambda s: (s.features.symbol.upper(), s.features.timeframe, s.features.side.value),
            opened_at_fn=lambda s: _parse_iso_utc(s.timestamp_iso),
            resolved_at_fn=lambda s: _parse_iso_utc(s.resolved_at_iso) if s.resolved_at_iso else None,
            priority_fn=lambda s: 1 if s.is_shadow else 0,
            id_fn=lambda s: s.sample_id or s.timestamp_iso,
        )
    ordered = sorted(filtered_samples, key=lambda s: s.timestamp_iso)
    req_oos = max(5, int(min_oos_samples))
    req_total = max(int(min_total_samples), req_oos + 12)
    if len(ordered) < req_total:
        return TrainingOutcome(
            symbol=sym,
            timeframe=timeframe,
            accepted=False,
            reason=(
                f"Muestra insuficiente para recalibrar ({len(ordered)}/{req_total} "
                f"eventos físicos cerrados en {sym} {timeframe}; mín. {req_oos} OOS)."
            ),
            weights=previous_weights,
            previous_brier_oos=previous_weights.brier_oos if previous_weights else None,
            previous_expectancy_r_oos=previous_weights.expectancy_r_oos if previous_weights else None,
            winner_kind="BAYESIAN_ONLY",
            folds_evaluated=0,
        )

    folds = build_purged_expanding_folds(
        ordered,
        min_oos_samples=req_oos,
        train_ratio=train_ratio,
    )
    total_oos = sum(len(va) for _, va in folds)
    if not folds or total_oos < req_oos:
        return TrainingOutcome(
            symbol=sym,
            timeframe=timeframe,
            accepted=False,
            reason=f"Muy pocas observaciones fuera de muestra tras purga temporal (OOS {total_oos}/{req_oos}).",
            weights=previous_weights,
            previous_brier_oos=previous_weights.brier_oos if previous_weights else None,
            previous_expectancy_r_oos=previous_weights.expectancy_r_oos if previous_weights else None,
            winner_kind="BAYESIAN_ONLY",
            folds_evaluated=len(folds),
        )

    d = len(FEATURE_NAMES)
    n_folds = len(folds)

    # --- 1) Evaluación multi-ventana purgada de Regresión Logística L2 (y baseline constante) ---
    log_oos_probs: list[float] = []
    base_oos_probs: list[float] = []
    all_oos_samples: list[TrainingSample] = []
    log_pos_folds = 0

    gbdt_eligible = len(ordered) >= max(40, int(gbdt_min_samples))
    gbdt_oos_probs: list[float] = []
    gbdt_pos_folds = 0

    for tr_fold, va_fold in folds:
        val_start = _parse_iso_utc(va_fold[0].timestamp_iso)
        w_tr = _time_decay_weights_for(
            tr_fold,
            val_start,
            enabled=time_decay_enabled,
            half_life_days=half_life_days,
            min_weight=min_sample_weight,
        )
        raw_tr = [extract_feature_vector(s.features) for s in tr_fold]
        raw_va = [extract_feature_vector(s.features) for s in va_fold]
        y_tr = [int(s.won_tp) for s in tr_fold]

        x_tr, x_va, _, _ = _normalize_split(raw_tr, raw_va)
        w_l, b_l = _fit_logistic_l2(x_tr, y_tr, sample_weights=w_tr)
        fold_probs_l = [
            _sigmoid(b_l + sum(w_l[j] * row[j] for j in range(d)))
            for row in x_va
        ]
        _, fold_er_l = _evaluate_preds(fold_probs_l, va_fold)
        if fold_er_l > 0.0:
            log_pos_folds += 1
        log_oos_probs.extend(fold_probs_l)

        sum_wt = sum(w_tr) or 1.0
        p_base = sum(w * y for w, y in zip(w_tr, y_tr, strict=True)) / sum_wt
        base_oos_probs.extend([p_base] * len(va_fold))
        all_oos_samples.extend(va_fold)

        if gbdt_eligible:
            gbdt_fold = GBDTDepth2Model.fit(
                raw_tr,
                y_tr,
                feature_names=FEATURE_NAMES,
                sample_weights=w_tr,
                n_estimators=20,
                learning_rate=0.08,
                min_samples_leaf=8,
                l2_leaf_reg=5.0,
            )
            fold_probs_g = [gbdt_fold.predict_proba(row) for row in raw_va]
            _, fold_er_g = _evaluate_preds(fold_probs_g, va_fold)
            if fold_er_g > 0.0:
                gbdt_pos_folds += 1
            gbdt_oos_probs.extend(fold_probs_g)

    brier_baseline, _ = _evaluate_preds(base_oos_probs, all_oos_samples)
    log_brier, log_exp_r = _evaluate_preds(log_oos_probs, all_oos_samples)
    log_stab = (log_pos_folds / n_folds) if n_folds > 0 else 0.0
    log_pass = (
        log_brier < 0.25
        and log_brier <= brier_baseline + 1e-9
        and log_exp_r > 0.0
        and (n_folds < 3 or log_stab >= 0.60 - 1e-9)
    )

    cand_metrics: dict[str, dict[str, float]] = {
        "LOGISTIC_L2": {
            "brier_oos": round(log_brier, 4),
            "brier_baseline": round(brier_baseline, 4),
            "expectancy_r_oos": round(log_exp_r, 4),
            "fold_stability": round(log_stab, 4),
        }
    }

    gbdt_pass = False
    gbdt_brier = 1.0
    gbdt_exp_r = 0.0
    gbdt_stab = 0.0
    if gbdt_eligible and len(gbdt_oos_probs) == len(all_oos_samples):
        gbdt_brier, gbdt_exp_r = _evaluate_preds(gbdt_oos_probs, all_oos_samples)
        gbdt_stab = (gbdt_pos_folds / n_folds) if n_folds > 0 else 0.0
        gbdt_pass = (
            gbdt_brier < 0.25
            and gbdt_brier <= brier_baseline + 1e-9
            and gbdt_exp_r > 0.0
            and (n_folds < 3 or gbdt_stab >= 0.60 - 1e-9)
        )
        cand_metrics["GBDT_D2"] = {
            "brier_oos": round(gbdt_brier, 4),
            "brier_baseline": round(brier_baseline, 4),
            "expectancy_r_oos": round(gbdt_exp_r, 4),
            "fold_stability": round(gbdt_stab, 4),
        }

    # --- 2) Torneo Campeón vs. Retador (parsimonia: GBDT solo gana si supera claramente a Logística) ---
    winner_kind = "BAYESIAN_ONLY"
    win_brier = log_brier
    win_exp_r = log_exp_r
    if gbdt_pass and (
        (not log_pass)
        or (gbdt_brier <= log_brier - 0.005)
        or (gbdt_exp_r > log_exp_r and gbdt_brier <= log_brier + 1e-9)
    ):
        winner_kind = "GBDT_D2"
        win_brier = gbdt_brier
        win_exp_r = gbdt_exp_r
    elif log_pass:
        winner_kind = "LOGISTIC_L2"
        win_brier = log_brier
        win_exp_r = log_exp_r

    if winner_kind == "BAYESIAN_ONLY":
        stab_txt = f" · estabilidad {log_pos_folds}/{n_folds} folds" if n_folds >= 3 else ""
        return TrainingOutcome(
            symbol=sym,
            timeframe=timeframe,
            accepted=False,
            reason=(
                f"Pesos descartados por candado OOS ({total_oos} ops · {n_folds} folds): "
                f"Brier {log_brier:.4f} (base {brier_baseline:.4f}, máx < 0.25) · "
                f"E[R] {log_exp_r:+.2f}R{stab_txt}."
            ),
            weights=previous_weights,
            previous_brier_oos=previous_weights.brier_oos if previous_weights else None,
            previous_expectancy_r_oos=previous_weights.expectancy_r_oos if previous_weights else None,
            winner_kind="BAYESIAN_ONLY",
            folds_evaluated=n_folds,
            candidate_metrics=cand_metrics,
        )

    # --- 3) Comparación OOS frente a modelo previo (si existía) ---
    prev_brier: float | None = None
    prev_exp_r: float | None = None
    if previous_weights is not None:
        raw_oos_all = [extract_feature_vector(s.features) for s in all_oos_samples]
        prev_probs: list[float] | None = None
        if previous_weights.model_type == GBDT_MODEL_TYPE and isinstance(previous_weights.model_payload, dict):
            try:
                prev_gbdt = GBDTDepth2Model.from_dict(previous_weights.model_payload)
                prev_probs = [prev_gbdt.predict_proba(r) for r in raw_oos_all]
            except Exception:
                prev_probs = None
        elif 1 <= len(previous_weights.weights) <= d:
            n_prev = len(previous_weights.weights)
            padded_w = list(previous_weights.weights) + [0.0] * (d - n_prev)
            padded_m = list(previous_weights.means) + [0.0] * (d - len(previous_weights.means))
            padded_s = list(previous_weights.stds) + [1.0] * (d - len(previous_weights.stds))
            prev_probs = [
                _sigmoid(
                    previous_weights.bias
                    + sum(
                        padded_w[j] * ((r[j] - padded_m[j]) / (padded_s[j] if padded_s[j] > 1e-9 else 1.0))
                        for j in range(d)
                    )
                )
                for r in raw_oos_all
            ]
        if prev_probs is not None:
            prev_brier, prev_exp_r = _evaluate_preds(prev_probs, all_oos_samples)
            worse_brier = win_brier > prev_brier + 0.015
            worse_exp = win_exp_r < prev_exp_r - 0.03
            if worse_brier and worse_exp:
                return TrainingOutcome(
                    symbol=sym,
                    timeframe=timeframe,
                    accepted=False,
                    reason=(
                        f"Pesos descartados por Walk-Forward OOS ({n_folds} folds): "
                        f"Brier {win_brier:.4f} (ant. {prev_brier:.4f}) y E[R] {win_exp_r:+.2f}R (ant. {prev_exp_r:+.2f}R)."
                    ),
                    weights=previous_weights,
                    previous_brier_oos=round(prev_brier, 4),
                    previous_expectancy_r_oos=round(prev_exp_r, 4),
                    winner_kind="BAYESIAN_ONLY",
                    folds_evaluated=n_folds,
                    candidate_metrics=cand_metrics,
                )

    # --- 4) Ajuste final del modelo ganador sobre todo el conjunto limpio (con Time-Decay) ---
    ref_full = _parse_iso_utc(ordered[-1].timestamp_iso)
    w_full = _time_decay_weights_for(
        ordered,
        ref_full,
        enabled=time_decay_enabled,
        half_life_days=half_life_days,
        min_weight=min_sample_weight,
    )
    raw_full = [extract_feature_vector(s.features) for s in ordered]
    y_full = [int(s.won_tp) for s in ordered]
    new_version = (previous_weights.version + 1) if previous_weights is not None else 1
    train_count = len(ordered) - total_oos

    if winner_kind == "GBDT_D2":
        gbdt_final = GBDTDepth2Model.fit(
            raw_full,
            y_full,
            feature_names=FEATURE_NAMES,
            sample_weights=w_full,
            n_estimators=20,
            learning_rate=0.08,
            min_samples_leaf=8,
            l2_leaf_reg=5.0,
        )
        model = ModelWeights(
            symbol=sym,
            timeframe=timeframe,
            version=new_version,
            feature_names=FEATURE_NAMES,
            means=(0.0,) * d,
            stds=(1.0,) * d,
            weights=(0.0,) * d,
            bias=round(gbdt_final.base_score, 6),
            train_samples=max(1, train_count),
            oos_samples=total_oos,
            brier_oos=round(win_brier, 4),
            expectancy_r_oos=round(win_exp_r, 4),
            trained_at=ts,
            model_type=GBDT_MODEL_TYPE,
            model_payload=gbdt_final.to_dict(),
            folds_evaluated=n_folds,
        )
    else:
        x_full, _, means_f, stds_f = _normalize_split(raw_full, raw_full[:1])
        w_f, b_f = _fit_logistic_l2(x_full, y_full, sample_weights=w_full)
        model = ModelWeights(
            symbol=sym,
            timeframe=timeframe,
            version=new_version,
            feature_names=FEATURE_NAMES,
            means=tuple(round(v, 6) for v in means_f),
            stds=tuple(round(v, 6) for v in stds_f),
            weights=tuple(round(v, 6) for v in w_f),
            bias=round(b_f, 6),
            train_samples=max(1, train_count),
            oos_samples=total_oos,
            brier_oos=round(win_brier, 4),
            expectancy_r_oos=round(win_exp_r, 4),
            trained_at=ts,
            model_type="logistic_l2",
            model_payload=None,
            folds_evaluated=n_folds,
        )

    return TrainingOutcome(
        symbol=sym,
        timeframe=timeframe,
        accepted=True,
        reason=(
            f"[{winner_kind}] Pesos v{new_version} aceptados en {n_folds} folds purgados "
            f"({total_oos} ops OOS): Brier {win_brier:.4f} · E[R] {win_exp_r:+.2f}R."
        ),
        weights=model,
        previous_brier_oos=round(prev_brier, 4) if prev_brier is not None else None,
        previous_expectancy_r_oos=round(prev_exp_r, 4) if prev_exp_r is not None else None,
        winner_kind=winner_kind,
        folds_evaluated=n_folds,
        candidate_metrics=cand_metrics,
    )


def _infer_market_value(symbol: str, market_value: str | None) -> str:
    if market_value:
        return market_value.strip().lower()
    sym = symbol.upper()
    if any(sym.endswith(suf) and len(sym) > len(suf) for suf in ("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")):
        return "crypto"
    return "forex"


def _load_training_samples_readonly(
    db_path_str: str,
    symbol: str,
    timeframe: str,
    *,
    market_value: str | None = None,
    min_total_samples: int = 20,
) -> tuple[list[TrainingSample], ModelWeights | None, bool]:
    """Lee únicamente trades cerrados y shadow_trades resueltos en SQLite solo lectura (0 red).

    Si el (symbol, timeframe) individual tiene < min_total_samples, usa automáticamente el pool
    combinado del mismo (market, timeframe) sin mezclar mercados ni temporalidades.
    """
    path = Path(db_path_str)
    if not path.exists():
        return [], None, False
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    samples: list[TrainingSample] = []
    prev_weights: ModelWeights | None = None
    used_market_pool = False
    mkt_val = _infer_market_value(symbol, market_value)
    try:
        conn.execute("PRAGMA query_only=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")

        def _query_samples(by_market_pool: bool) -> list[TrainingSample]:
            out: list[TrainingSample] = []
            if by_market_pool:
                rows = conn.execute(
                    """
                    SELECT market, symbol, timeframe, side, opened_at, entry_price, stop_loss, take_profit,
                           r_multiple, indicators_json, strategy_group_id, regime, adx, atr_pct,
                           mtf_aligned, session, has_real_volume, closed_at, trade_id
                    FROM trades
                    WHERE LOWER(market) = ? AND timeframe = ? AND closed_at IS NOT NULL
                      AND r_multiple IS NOT NULL AND origin NOT IN ('gym')
                    ORDER BY opened_at ASC
                    """,
                    (mkt_val, timeframe),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT market, symbol, timeframe, side, opened_at, entry_price, stop_loss, take_profit,
                           r_multiple, indicators_json, strategy_group_id, regime, adx, atr_pct,
                           mtf_aligned, session, has_real_volume, closed_at, trade_id
                    FROM trades
                    WHERE symbol = ? AND timeframe = ? AND closed_at IS NOT NULL
                      AND r_multiple IS NOT NULL AND origin NOT IN ('gym')
                    ORDER BY opened_at ASC
                    """,
                    (symbol.upper(), timeframe),
                ).fetchall()

            for r in rows:
                r_mult = float(r[8])
                if abs(r_mult) > 10.0:
                    continue
                ind = orjson.loads(str(r[9])) if r[9] else {}
                entry = float(r[5])
                sl = float(r[6])
                tp = float(r[7])
                orig_sl = float(ind.get("original_sl", sl))
                risk = abs(entry - orig_sl)
                rr = (abs(tp - entry) / risk) if risk > 1e-9 else 2.0
                feat = SignalFeatures(
                    symbol=str(r[1]),
                    timeframe=str(r[2]),
                    market=MarketType(str(r[0])),
                    strategy_group_id=str(r[10] or "impulso_rapido"),
                    side=Side(str(r[3])),
                    entry_price=entry,
                    stop_loss=orig_sl,
                    take_profit=tp,
                    regime=str(r[11] or "unknown"),
                    adx=float(r[12]) if r[12] is not None else float(ind.get("adx", 20.0)),
                    atr=float(ind.get("atr", 0.0)),
                    atr_pct=float(r[13]) if r[13] is not None else 0.0,
                    mtf_aligned=None if r[14] is None else bool(int(r[14])),
                    session=str(r[15] or "FUERA_SESION"),
                    relative_volume=float(ind.get("volume_ratio", 1.0)),
                    has_real_volume=bool(int(r[16])) if r[16] is not None else True,
                    rr_ratio=rr,
                    historical_win_rate=0.50,
                    funding_rate_bps=float(ind.get("funding_rate_bps", 0.0)),
                    oi_change_pct=float(ind.get("oi_change_pct", 0.0)),
                    taker_imbalance=float(ind.get("taker_imbalance", 0.0)),
                    ema_extension_atr=float(ind.get("ema_extension_atr", 0.0)),
                    wick_rejection_ratio=float(ind.get("wick_rejection_ratio", 0.0)),
                    sr_clearance_atr=float(ind.get("sr_clearance_atr", 0.0)),
                )
                out.append(
                    TrainingSample(
                        timestamp_iso=str(r[4]),
                        features=feat,
                        won_tp=1 if r_mult > 0.0 else 0,
                        r_multiple=r_mult,
                        resolved_at_iso=str(r[17] or ""),
                        sample_id=str(r[18] or ""),
                        is_shadow=False,
                    )
                )

            tables_local = {
                str(t[0])
                for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "shadow_trades" in tables_local:
                sh_cols = {
                    str(c[1])
                    for c in conn.execute("PRAGMA table_info(shadow_trades)").fetchall()
                }
                has_sh_ind = "indicators_json" in sh_cols
                ind_sel = ", indicators_json" if has_sh_ind else ", '{}'"
                if by_market_pool:
                    srows = conn.execute(
                        f"""
                        SELECT symbol, timeframe, strategy_group_id, side, opened_at,
                               entry_price, stop_loss, take_profit, r_multiple, regime,
                               session, mtf_aligned, resolved_at, shadow_id{ind_sel}
                        FROM shadow_trades
                        WHERE timeframe = ? AND resolved_at IS NOT NULL
                          AND r_multiple IS NOT NULL
                        ORDER BY opened_at ASC
                        """,
                        (timeframe,),
                    ).fetchall()
                else:
                    srows = conn.execute(
                        f"""
                        SELECT symbol, timeframe, strategy_group_id, side, opened_at,
                               entry_price, stop_loss, take_profit, r_multiple, regime,
                               session, mtf_aligned, resolved_at, shadow_id{ind_sel}
                        FROM shadow_trades
                        WHERE symbol = ? AND timeframe = ? AND resolved_at IS NOT NULL
                          AND r_multiple IS NOT NULL
                        ORDER BY opened_at ASC
                        """,
                        (symbol.upper(), timeframe),
                    ).fetchall()
                for r in srows:
                    sh_sym = str(r[0])
                    if by_market_pool and _infer_market_value(sh_sym, None) != mkt_val:
                        continue
                    r_mult = float(r[8])
                    if abs(r_mult) > 10.0:
                        continue
                    sh_ind = orjson.loads(str(r[14])) if r[14] else {}
                    entry, sl, tp = float(r[5]), float(r[6]), float(r[7])
                    risk = abs(entry - sl)
                    rr = (abs(tp - entry) / risk) if risk > 1e-9 else 2.0
                    feat = SignalFeatures(
                        symbol=sh_sym,
                        timeframe=str(r[1]),
                        market=MarketType(mkt_val),
                        strategy_group_id=str(r[2] or "impulso_rapido"),
                        side=Side(str(r[3])),
                        entry_price=entry,
                        stop_loss=sl,
                        take_profit=tp,
                        regime=str(r[9] or "unknown"),
                        session=str(r[10] or "FUERA_SESION"),
                        mtf_aligned=None if r[11] is None else bool(int(r[11])),
                        relative_volume=float(sh_ind.get("volume_ratio", 1.0)),
                        rr_ratio=rr,
                        funding_rate_bps=float(sh_ind.get("funding_rate_bps", 0.0)),
                        oi_change_pct=float(sh_ind.get("oi_change_pct", 0.0)),
                        taker_imbalance=float(sh_ind.get("taker_imbalance", 0.0)),
                        ema_extension_atr=float(sh_ind.get("ema_extension_atr", 0.0)),
                        wick_rejection_ratio=float(sh_ind.get("wick_rejection_ratio", 0.0)),
                        sr_clearance_atr=float(sh_ind.get("sr_clearance_atr", 0.0)),
                    )
                    out.append(
                        TrainingSample(
                            timestamp_iso=str(r[4]),
                            features=feat,
                            won_tp=1 if r_mult > 0.0 else 0,
                            r_multiple=r_mult,
                            resolved_at_iso=str(r[12] or ""),
                            sample_id=str(r[13] or ""),
                            is_shadow=True,
                        )
                    )

            # Colapsar eventos físicos solapados `(symbol, timeframe, side)` antes de evaluar tamaño de muestra
            def _parse_iso(raw: str) -> datetime:
                dt = datetime.fromisoformat(raw)
                return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

            return collapse_overlapping_events(
                out,
                key_fn=lambda s: (s.features.symbol.upper(), s.features.timeframe, s.features.side.value),
                opened_at_fn=lambda s: _parse_iso(s.timestamp_iso),
                resolved_at_fn=lambda s: _parse_iso(s.resolved_at_iso) if s.resolved_at_iso else None,
                priority_fn=lambda s: 1 if s.is_shadow else 0,
                id_fn=lambda s: s.sample_id or s.timestamp_iso,
            )

        samples = _query_samples(by_market_pool=False)
        if len(samples) < max(min_total_samples, 32):
            pool_samples = _query_samples(by_market_pool=True)
            if len(pool_samples) > len(samples):
                samples = pool_samples
                used_market_pool = True

        tables = {
            str(t[0])
            for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        # 3) Cargar pesos previos si existen para validar mejora OOS
        if "scorer_weights" in tables:
            sw_cols = {
                str(c[1])
                for c in conn.execute("PRAGMA table_info(scorer_weights)").fetchall()
            }
            ext_sel = (
                ", model_type, model_payload_json, folds_evaluated"
                if "model_type" in sw_cols
                else ", 'logistic_l2', '', 1"
            )
            wrow = conn.execute(
                f"""
                SELECT symbol, timeframe, version, feature_names_json, means_json,
                       stds_json, weights_json, bias, train_samples, oos_samples,
                       brier_oos, expectancy_r_oos, trained_at{ext_sel}
                FROM scorer_weights
                WHERE symbol = ? AND timeframe = ?
                """,
                (symbol.upper(), timeframe),
            ).fetchone()
            if wrow is not None:
                raw_pl = str(wrow[14]) if wrow[14] else ""
                parsed_pl = orjson.loads(raw_pl) if raw_pl else None
                prev_weights = ModelWeights(
                    symbol=str(wrow[0]),
                    timeframe=str(wrow[1]),
                    version=int(wrow[2]),
                    feature_names=tuple(str(x) for x in orjson.loads(str(wrow[3]))),
                    means=tuple(float(x) for x in orjson.loads(str(wrow[4]))),
                    stds=tuple(float(x) for x in orjson.loads(str(wrow[5]))),
                    weights=tuple(float(x) for x in orjson.loads(str(wrow[6]))),
                    bias=float(wrow[7]),
                    train_samples=int(wrow[8]),
                    oos_samples=int(wrow[9]),
                    brier_oos=float(wrow[10]),
                    expectancy_r_oos=float(wrow[11]),
                    trained_at=datetime.fromisoformat(str(wrow[12])),
                    model_type=str(wrow[13] or "logistic_l2"),
                    model_payload=parsed_pl if isinstance(parsed_pl, dict) else None,
                    folds_evaluated=int(wrow[15]) if wrow[15] is not None else 1,
                )
    finally:
        conn.close()
    return samples, prev_weights, used_market_pool


def _trainer_subprocess_entry(
    out_queue: Any,
    db_path_str: str,
    symbol: str,
    timeframe: str,
    min_total_samples: int,
    market_value: str | None = None,
    min_oos_samples: int = 20,
    time_decay_enabled: bool = True,
    half_life_days: float = 45.0,
    min_sample_weight: float = 0.15,
    gbdt_min_samples: int = 200,
) -> None:
    """Punto de entrada picklable en subproceso spawn aislado (0 Qt, 0 red, SQLite mode=ro)."""
    _lower_process_priority()
    try:
        out_queue.put(("progress", 10, f"Leyendo historial local de {symbol} {timeframe}..."))
        samples, prev_weights, used_pool = _load_training_samples_readonly(
            db_path_str,
            symbol,
            timeframe,
            market_value=market_value,
            min_total_samples=max(int(min_total_samples), int(min_oos_samples) + 12),
        )
        scope_txt = f"pool {(market_value or _infer_market_value(symbol, None)).upper()} {timeframe}" if used_pool else f"{symbol} {timeframe}"
        out_queue.put(
            (
                "progress",
                45,
                f"Calibrando Walk-Forward multi-ventana ({len(samples)} eventos · {scope_txt})...",
            )
        )
        outcome = train_walk_forward_logistic(
            samples,
            symbol=symbol,
            timeframe=timeframe,
            previous_weights=prev_weights,
            min_total_samples=min_total_samples,
            min_oos_samples=min_oos_samples,
            time_decay_enabled=time_decay_enabled,
            half_life_days=half_life_days,
            min_sample_weight=min_sample_weight,
            gbdt_min_samples=gbdt_min_samples,
        )
        if used_pool and outcome.accepted:
            outcome = TrainingOutcome(
                symbol=outcome.symbol,
                timeframe=outcome.timeframe,
                accepted=outcome.accepted,
                reason=f"[{scope_txt}] {outcome.reason}",
                weights=outcome.weights,
                previous_brier_oos=outcome.previous_brier_oos,
                previous_expectancy_r_oos=outcome.previous_expectancy_r_oos,
                winner_kind=outcome.winner_kind,
                folds_evaluated=outcome.folds_evaluated,
                candidate_metrics=outcome.candidate_metrics,
            )
        out_queue.put(("progress", 100, outcome.reason))
        out_queue.put(("done", outcome))
    except BaseException as exc:  # pragma: no cover
        out_queue.put(("error", str(exc)))


class SpawnTrainerHandle:
    """Manejador no bloqueante del subproceso de recalibración Walk-Forward."""

    def __init__(self, process: Any, out_queue: Any) -> None:
        self._process = process
        self._queue = out_queue
        self._finished = False

    @property
    def is_running(self) -> bool:
        return (not self._finished) and bool(self._process.is_alive())

    def poll(self) -> list[tuple[str, Any]]:
        messages: list[tuple[str, Any]] = []
        while True:
            try:
                msg = self._queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            messages.append(msg)
            if msg and msg[0] in ("done", "error"):
                self._finished = True
                self.cleanup()
        if not self._finished and not self._process.is_alive():
            self._finished = True
            self.cleanup()
        return messages

    def cancel(self) -> None:
        self._finished = True
        try:
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2.0)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(timeout=1.0)
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        try:
            if self._process.exitcode is not None or not self._process.is_alive():
                self._process.join(timeout=0.5)
        except Exception:
            pass
        try:
            self._queue.close()
        except Exception:
            pass


class SpawnTrainerRunner:
    """Lanza la recalibración profunda Walk-Forward en un subproceso `spawn` aislado."""

    def start(
        self,
        *,
        db_path: Path,
        symbol: str,
        timeframe: str,
        min_total_samples: int = 20,
        min_oos_samples: int = 20,
        market: MarketType | None = None,
        time_decay_enabled: bool = True,
        half_life_days: float = 45.0,
        min_sample_weight: float = 0.15,
        gbdt_min_samples: int = 200,
    ) -> SpawnTrainerHandle:
        ctx = mp.get_context("spawn")
        out_q = ctx.Queue()
        mkt_val = market.value if market is not None else None
        proc = ctx.Process(
            target=_trainer_subprocess_entry,
            name=f"trader-train-{symbol.upper()}-{timeframe}",
            args=(
                out_q,
                str(db_path),
                symbol.upper(),
                timeframe,
                int(min_total_samples),
                mkt_val,
                int(min_oos_samples),
                bool(time_decay_enabled),
                float(half_life_days),
                float(min_sample_weight),
                int(gbdt_min_samples),
            ),
            daemon=True,
        )
        proc.start()
        return SpawnTrainerHandle(proc, out_q)

    def run_sync(
        self,
        *,
        db_path: Path,
        symbol: str,
        timeframe: str,
        min_total_samples: int = 20,
        min_oos_samples: int = 20,
        timeout_s: float = 30.0,
        market: MarketType | None = None,
        time_decay_enabled: bool = True,
        half_life_days: float = 45.0,
        min_sample_weight: float = 0.15,
        gbdt_min_samples: int = 200,
    ) -> TrainingOutcome:
        handle = self.start(
            db_path=db_path,
            symbol=symbol,
            timeframe=timeframe,
            min_total_samples=min_total_samples,
            min_oos_samples=min_oos_samples,
            market=market,
            time_decay_enabled=time_decay_enabled,
            half_life_days=half_life_days,
            min_sample_weight=min_sample_weight,
            gbdt_min_samples=gbdt_min_samples,
        )
        deadline = datetime.now(tz=UTC).timestamp() + timeout_s
        while datetime.now(tz=UTC).timestamp() < deadline:
            for msg in handle.poll():
                kind = msg[0]
                if kind == "done":
                    outcome = msg[1]
                    assert isinstance(outcome, TrainingOutcome)
                    return outcome
                if kind == "error":
                    raise RuntimeError(str(msg[1]))
            if not handle.is_running:
                break
            import time

            time.sleep(0.03)
        handle.cancel()
        raise TimeoutError(f"Recalibración agotó el tiempo límite ({timeout_s}s).")
