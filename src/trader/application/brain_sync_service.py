"""Servicio portátil de Exportación e Importación del cerebro adaptativo (.json, idempotente).

Permite entrenar/operar en 2 PCs y fusionar el aprendizaje (operaciones cerradas, Modo Sombra,
Auxiliar Chartista, autopsias, fichas de Auto-Estudio y propuestas) sin duplicar jamás registros
ni inflar los contadores Bayesianos.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from trader.domain.journal.context import LearnedInsight, normalize_origin
from trader.domain.learning.models import (
    BayesianBucket,
    ShadowTrade,
    TradeAutopsy,
    TuningProposal,
)
from trader.domain.learning.overlap import (
    collapse_overlapping_events,
    shadow_qualifies_for_market_pool,
)
from trader.domain.learning.time_decay import compute_time_decay_weight
from trader.domain.models import MarketType, Side, TradeRecord
from trader.ports.storage import StorageRepository

BRAIN_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class BrainExportSummary:
    path: Path
    trades_exported: int
    shadows_exported: int
    autopsies_exported: int
    insights_exported: int
    proposals_exported: int


@dataclass(frozen=True, slots=True)
class BrainImportSummary:
    path: Path
    trades_added: int
    trades_skipped: int
    shadows_added: int
    shadows_skipped: int
    autopsies_added: int
    insights_merged: int
    proposals_added: int
    buckets_rebuilt: int


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(UTC).isoformat() if dt.tzinfo is not None else dt.replace(tzinfo=UTC).isoformat()


def _parse_dt(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _infer_market_from_symbol(symbol: str) -> MarketType:
    sym = symbol.upper()
    if any(sym.endswith(suf) and len(sym) > len(suf) for suf in ("USDT", "BUSD", "USDC", "FDUSD", "BTC", "ETH")):
        return MarketType.CRYPTO
    return MarketType.FOREX


def _trade_sig_key(
    symbol: str,
    timeframe: str,
    strategy_group_id: str,
    side: Side,
) -> tuple[str, str, str, str]:
    """Clave semántica sin ventana fija de reloj (compara timestamp con tolerancia ±60s)."""
    return (symbol.upper(), timeframe, strategy_group_id or "impulso_rapido", side.value)


def _has_near_timestamp(
    index: dict[tuple[str, str, str, str], list[float]],
    key: tuple[str, str, str, str],
    opened_at: datetime,
    tolerance_s: float = 60.0,
) -> bool:
    ts = opened_at.astimezone(UTC).timestamp() if opened_at.tzinfo is not None else opened_at.replace(tzinfo=UTC).timestamp()
    for prev_ts in index.get(key, ()):
        if abs(ts - prev_ts) <= tolerance_s:
            return True
    return False


def _record_timestamp(
    index: dict[tuple[str, str, str, str], list[float]],
    key: tuple[str, str, str, str],
    opened_at: datetime,
) -> None:
    ts = opened_at.astimezone(UTC).timestamp() if opened_at.tzinfo is not None else opened_at.replace(tzinfo=UTC).timestamp()
    index.setdefault(key, []).append(ts)


def _mtf_bucket_key(mtf_aligned: bool | None) -> str:
    if mtf_aligned is True:
        return "true"
    if mtf_aligned is False:
        return "false"
    return "unknown"


class BrainSyncService:
    """Exporta e importa paquetes JSON del cerebro adaptativo con deduplicación e idempotencia total."""

    def __init__(self, repo: StorageRepository) -> None:
        self._repo = repo

    def export_brain(self, output_path: Path, *, lookback_days: int = 365) -> BrainExportSummary:
        """Exporta el conocimiento acumulado (sin Gym ni datos sensibles) a un archivo JSON portátil."""
        today = datetime.now(tz=UTC).date()
        start_day = today - timedelta(days=max(7, int(lookback_days)))

        all_trades = self._repo.list_trades_range(start_day, today)
        export_trades = [
            t
            for t in all_trades
            if t.closed_at is not None
            and t.r_multiple is not None
            and abs(float(t.r_multiple)) <= 10.0
            and normalize_origin(t.origin) not in ("gym", "backtest", "self_study")
        ]
        shadows = self._repo.list_shadow_trades(resolved_only=True, limit=5000)
        autopsies = self._repo.list_trade_autopsies(limit=5000)
        insights = self._repo.list_learned_insights()
        proposals = self._repo.list_tuning_proposals()

        payload: dict[str, Any] = {
            "schema_version": BRAIN_SCHEMA_VERSION,
            "exported_at": datetime.now(tz=UTC).isoformat(),
            "source_host": platform.node() or "trader-pc",
            "trades": [self._serialize_trade(t) for t in export_trades],
            "shadow_trades": [self._serialize_shadow(sh) for sh in shadows],
            "trade_autopsies": [self._serialize_autopsy(a) for a in autopsies],
            "learned_insights": [self._serialize_insight(i) for i in insights],
            "tuning_proposals": [self._serialize_proposal(p) for p in proposals],
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(output_path)

        return BrainExportSummary(
            path=output_path,
            trades_exported=len(export_trades),
            shadows_exported=len(shadows),
            autopsies_exported=len(autopsies),
            insights_exported=len(insights),
            proposals_exported=len(proposals),
        )

    def import_brain(self, input_path: Path) -> BrainImportSummary:
        """Importa y fusiona un archivo .json del cerebro, deduplicando y recalculando Bayes limpiamente."""
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or int(raw.get("schema_version", 0)) != BRAIN_SCHEMA_VERSION:
            raise ValueError(
                f"Archivo incompatible o versión no soportada (se esperaba schema_version={BRAIN_SCHEMA_VERSION})."
            )

        today = datetime.now(tz=UTC).date()
        existing_trades = self._repo.list_trades_range(date(2020, 1, 1), today + timedelta(days=1))
        existing_trade_ids = {t.trade_id for t in existing_trades}
        existing_trade_ts: dict[tuple[str, str, str, str], list[float]] = {}
        for t in existing_trades:
            _record_timestamp(
                existing_trade_ts,
                _trade_sig_key(t.symbol, t.timeframe, t.strategy_group_id, t.side),
                t.opened_at,
            )

        source_host = str(raw.get("source_host") or "externo").strip() or "externo"
        import_tag = f"[Importado · {source_host}]"
        trades_added = 0
        trades_skipped = 0
        for row in raw.get("trades", []):
            tr = self._deserialize_trade(row)
            if tr is None or tr.closed_at is None or tr.r_multiple is None or abs(float(tr.r_multiple)) > 10.0:
                trades_skipped += 1
                continue
            skey = _trade_sig_key(tr.symbol, tr.timeframe, tr.strategy_group_id, tr.side)
            if tr.trade_id in existing_trade_ids or _has_near_timestamp(existing_trade_ts, skey, tr.opened_at):
                trades_skipped += 1
                continue
            if "[Importado" not in (tr.notes or ""):
                from dataclasses import replace as _dc_replace

                tagged_notes = f"{tr.notes}\n{import_tag}" if (tr.notes or "").strip() else import_tag
                tr = _dc_replace(tr, notes=tagged_notes)
            self._repo.save_trade(tr)
            existing_trade_ids.add(tr.trade_id)
            _record_timestamp(existing_trade_ts, skey, tr.opened_at)
            trades_added += 1

        existing_shadows = self._repo.list_shadow_trades(resolved_only=False, limit=10000)
        existing_shadow_ids = {s.shadow_id for s in existing_shadows}
        existing_shadow_ts: dict[tuple[str, str, str, str], list[float]] = {}
        for s in existing_shadows:
            _record_timestamp(
                existing_shadow_ts,
                _trade_sig_key(s.symbol, s.timeframe, s.strategy_group_id, s.side),
                s.opened_at,
            )

        shadows_added = 0
        shadows_skipped = 0
        for row in raw.get("shadow_trades", []):
            sh = self._deserialize_shadow(row)
            if sh is None or sh.resolved_at is None or sh.r_multiple is None:
                shadows_skipped += 1
                continue
            skey = _trade_sig_key(sh.symbol, sh.timeframe, sh.strategy_group_id, sh.side)
            if sh.shadow_id in existing_shadow_ids or _has_near_timestamp(existing_shadow_ts, skey, sh.opened_at):
                shadows_skipped += 1
                continue
            self._repo.save_shadow_trade(sh)
            existing_shadow_ids.add(sh.shadow_id)
            _record_timestamp(existing_shadow_ts, skey, sh.opened_at)
            shadows_added += 1

        existing_autopsy_ids = {a.trade_id for a in self._repo.list_trade_autopsies(limit=10000)}
        autopsies_added = 0
        for row in raw.get("trade_autopsies", []):
            au = self._deserialize_autopsy(row)
            if au is None or au.trade_id in existing_autopsy_ids:
                continue
            self._repo.save_trade_autopsy(au)
            existing_autopsy_ids.add(au.trade_id)
            autopsies_added += 1

        existing_insights_map = {
            (i.symbol.upper(), i.timeframe, i.strategy_group_id, i.session, i.regime): i
            for i in self._repo.list_learned_insights()
        }
        to_save_insights: list[LearnedInsight] = []
        for row in raw.get("learned_insights", []):
            ins = self._deserialize_insight(row)
            if ins is None:
                continue
            k = (ins.symbol.upper(), ins.timeframe, ins.strategy_group_id, ins.session, ins.regime)
            prev = existing_insights_map.get(k)
            if prev is None or (ins.study_trades + ins.oos_trades) > (prev.study_trades + prev.oos_trades) or ins.updated_at > prev.updated_at:
                to_save_insights.append(ins)
                existing_insights_map[k] = ins
        if to_save_insights:
            self._repo.save_learned_insights(to_save_insights)

        existing_proposals = {p.proposal_id: p for p in self._repo.list_tuning_proposals()}
        proposals_added = 0
        for row in raw.get("tuning_proposals", []):
            prop = self._deserialize_proposal(row)
            if prop is None or prop.proposal_id in existing_proposals:
                continue
            self._repo.save_tuning_proposal(prop)
            existing_proposals[prop.proposal_id] = prop
            proposals_added += 1

        buckets_rebuilt = self.rebuild_bayesian_stats_from_history()

        return BrainImportSummary(
            path=input_path,
            trades_added=trades_added,
            trades_skipped=trades_skipped,
            shadows_added=shadows_added,
            shadows_skipped=shadows_skipped,
            autopsies_added=autopsies_added,
            insights_merged=len(to_save_insights),
            proposals_added=proposals_added,
            buckets_rebuilt=buckets_rebuilt,
        )

    def rebuild_bayesian_stats_from_history(
        self,
        *,
        time_decay_enabled: bool = True,
        half_life_days: float = 45.0,
        min_sample_weight: float = 0.15,
    ) -> int:
        """Recalcula de forma exacta e idempotente los buckets Bayesianos (par + pool sin solapamientos).

        - Nivel 2 (por par y patrón): colapsa solapamientos dentro del mismo `(symbol, tf, side, strategy_group_id)`
          para que cada patrón conserve su evaluación individual sin auto-inflarse en un mismo movimiento.
        - Nivel 1 (pool compartido `__POOL_<MARKET>__`): colapsa solapamientos por evento físico
          `(symbol, tf, side)` entre trades y sombras (priorizando trades reales/Paper en empates),
          evitando que múltiples patrones en la misma vela/movimiento inflen el pool compartido.
        - Aplica olvido gradual exponencial (Time-Decay) respecto al timestamp más reciente para que el
          régimen actual pese más que operaciones antiguas sin perder la memoria estructural.
        """
        if hasattr(self._repo, "clear_bayesian_buckets"):
            self._repo.clear_bayesian_buckets()

        today = datetime.now(tz=UTC).date()
        all_trades = self._repo.list_trades_range(date(2020, 1, 1), today + timedelta(days=1))
        all_shadows = self._repo.list_shadow_trades(resolved_only=True, limit=10000)

        # (priority, id, symbol, market, tf, side, gid, regime, mtf, session, opened_at, resolved_at, r_mult, pool_ok)
        obs: list[
            tuple[
                int,
                str,
                str,
                MarketType,
                str,
                Side,
                str,
                str,
                bool | None,
                str,
                datetime,
                datetime,
                float,
                bool,
            ]
        ] = []

        for t in all_trades:
            if t.closed_at is None or t.r_multiple is None or abs(float(t.r_multiple)) > 10.0:
                continue
            if normalize_origin(t.origin) in ("gym", "backtest", "self_study"):
                continue
            obs.append(
                (
                    0,
                    t.trade_id,
                    t.symbol.upper(),
                    t.market,
                    t.timeframe,
                    t.side,
                    t.strategy_group_id or "impulso_rapido",
                    (t.regime or "unknown").lower(),
                    t.mtf_aligned,
                    (t.session or "FUERA_SESION").upper(),
                    t.opened_at,
                    t.closed_at,
                    float(t.r_multiple),
                    True,
                )
            )

        for sh in all_shadows:
            if sh.resolved_at is None or sh.r_multiple is None or abs(float(sh.r_multiple)) > 10.0:
                continue
            obs.append(
                (
                    1,
                    sh.shadow_id,
                    sh.symbol.upper(),
                    _infer_market_from_symbol(sh.symbol),
                    sh.timeframe,
                    sh.side,
                    sh.strategy_group_id or "impulso_rapido",
                    (sh.regime or "unknown").lower(),
                    sh.mtf_aligned,
                    (sh.session or "FUERA_SESION").upper(),
                    sh.opened_at,
                    sh.resolved_at,
                    float(sh.r_multiple),
                    shadow_qualifies_for_market_pool(sh.rejection_reason),
                )
            )

        if not obs:
            return 0

        ref_ts = max(o[11] for o in obs)
        acc: dict[tuple[str, str, str, str, str, str], list[float]] = {}

        def _weight_for(sample_dt: datetime) -> float:
            if not time_decay_enabled:
                return 1.0
            return compute_time_decay_weight(
                sample_dt,
                ref_ts,
                half_life_days=half_life_days,
                min_weight=min_sample_weight,
            )

        def _accum(
            target_sym: str,
            timeframe: str,
            gid: str,
            reg: str,
            mtf_aligned: bool | None,
            sess: str,
            r_mult: float,
            sample_w: float,
        ) -> None:
            win = sample_w if r_mult > 0.0 else 0.0
            loss = 0.0 if r_mult > 0.0 else sample_w
            mtf_k = _mtf_bucket_key(mtf_aligned)
            k = (target_sym, timeframe, gid, reg, mtf_k, sess)
            cur = acc.get(k)
            if cur is None:
                acc[k] = [win, loss, float(r_mult) * sample_w]
            else:
                cur[0] += win
                cur[1] += loss
                cur[2] += float(r_mult) * sample_w

        # Nivel 2 (par + patrón): colapsar solo solapamientos dentro del mismo patrón
        per_pattern_obs = collapse_overlapping_events(
            obs,
            key_fn=lambda o: (o[2], o[4], o[5].value, o[6]),
            opened_at_fn=lambda o: o[10],
            resolved_at_fn=lambda o: o[11],
            priority_fn=lambda o: o[0],
            id_fn=lambda o: o[1],
        )
        for o in per_pattern_obs:
            _accum(o[2], o[4], o[6], o[7], o[8], o[9], o[12], _weight_for(o[11]))

        # Nivel 1 (pool compartido por mercado): solo evidencia limpia (excluye SHADOW_ONLY y CONTRA MTF)
        # y colapsada por evento físico (symbol, tf, side)
        pool_eligible_obs = [o for o in obs if o[13]]
        physical_obs = collapse_overlapping_events(
            pool_eligible_obs,
            key_fn=lambda o: (o[2], o[4], o[5].value),
            opened_at_fn=lambda o: o[10],
            resolved_at_fn=lambda o: o[11],
            priority_fn=lambda o: o[0],
            id_fn=lambda o: o[1],
        )
        for o in physical_obs:
            pool_sym = f"__POOL_{o[3].value.upper()}__"
            _accum(pool_sym, o[4], o[6], o[7], o[8], o[9], o[12], _weight_for(o[11]))

        now = datetime.now(tz=UTC)
        for (sym, tf, gid, reg, mtf_k, sess), (w, lo, tot_r) in acc.items():
            self._repo.save_bayesian_bucket(
                BayesianBucket(
                    symbol=sym,
                    timeframe=tf,
                    strategy_group_id=gid,
                    regime=reg,
                    mtf_aligned=mtf_k,
                    session=sess,
                    wins=w,
                    losses=lo,
                    total_r=tot_r,
                    updated_at=now,
                )
            )
        return len(acc)

    # --- Serialización pura (sin dependencias externas) ---

    @staticmethod
    def _serialize_trade(t: TradeRecord) -> dict[str, Any]:
        return {
            "trade_id": t.trade_id,
            "market": t.market.value,
            "symbol": t.symbol.upper(),
            "timeframe": t.timeframe,
            "side": t.side.value,
            "origin": t.origin,
            "opened_at": _iso(t.opened_at),
            "entry_price": t.entry_price,
            "stop_loss": t.stop_loss,
            "take_profit": t.take_profit,
            "closed_at": _iso(t.closed_at),
            "exit_price": t.exit_price,
            "pnl": t.pnl,
            "r_multiple": t.r_multiple,
            "execution_score": t.execution_score,
            "error_tags": list(t.error_tags),
            "notes": t.notes,
            "indicators_snapshot": dict(t.indicators_snapshot),
            "strategy_group_id": t.strategy_group_id,
            "regime": t.regime,
            "adx": t.adx,
            "atr_pct": t.atr_pct,
            "mtf_trend": t.mtf_trend,
            "mtf_aligned": t.mtf_aligned,
            "session": t.session,
            "hour_utc": t.hour_utc,
            "has_real_volume": t.has_real_volume,
            "mae_atr": t.mae_atr,
            "mfe_atr": t.mfe_atr,
            "mae_r": t.mae_r,
            "mfe_r": t.mfe_r,
            "estimated_fee_usd": t.estimated_fee_usd,
        }

    @staticmethod
    def _deserialize_trade(d: Any) -> TradeRecord | None:
        if not isinstance(d, dict):
            return None
        try:
            opened = _parse_dt(d.get("opened_at"))
            if opened is None:
                return None
            return TradeRecord(
                trade_id=str(d["trade_id"]),
                market=MarketType(str(d.get("market", "crypto"))),
                symbol=str(d["symbol"]).upper(),
                timeframe=str(d["timeframe"]),
                side=Side(str(d["side"])),
                origin=str(d.get("origin", "paper")),
                opened_at=opened,
                entry_price=float(d["entry_price"]),
                stop_loss=float(d["stop_loss"]),
                take_profit=float(d["take_profit"]),
                closed_at=_parse_dt(d.get("closed_at")),
                exit_price=None if d.get("exit_price") is None else float(d["exit_price"]),
                pnl=None if d.get("pnl") is None else float(d["pnl"]),
                r_multiple=None if d.get("r_multiple") is None else float(d["r_multiple"]),
                execution_score=None if d.get("execution_score") is None else int(d["execution_score"]),
                error_tags=tuple(str(x) for x in (d.get("error_tags") or ())),
                notes=str(d.get("notes", "")),
                indicators_snapshot={
                    str(k): float(v)
                    for k, v in (d.get("indicators_snapshot") or {}).items()
                    if isinstance(v, (int, float))
                },
                strategy_group_id=str(d.get("strategy_group_id", "")),
                regime=str(d.get("regime", "")),
                adx=None if d.get("adx") is None else float(d["adx"]),
                atr_pct=None if d.get("atr_pct") is None else float(d["atr_pct"]),
                mtf_trend=str(d.get("mtf_trend", "")),
                mtf_aligned=None if d.get("mtf_aligned") is None else bool(d["mtf_aligned"]),
                session=str(d.get("session", "")),
                hour_utc=None if d.get("hour_utc") is None else int(d["hour_utc"]),
                has_real_volume=bool(d.get("has_real_volume", True)),
                mae_atr=None if d.get("mae_atr") is None else float(d["mae_atr"]),
                mfe_atr=None if d.get("mfe_atr") is None else float(d["mfe_atr"]),
                mae_r=None if d.get("mae_r") is None else float(d["mae_r"]),
                mfe_r=None if d.get("mfe_r") is None else float(d["mfe_r"]),
                estimated_fee_usd=float(d.get("estimated_fee_usd", 0.0)),
            )
        except (KeyError, ValueError, TypeError):
            return None

    @staticmethod
    def _serialize_shadow(sh: ShadowTrade) -> dict[str, Any]:
        return {
            "shadow_id": sh.shadow_id,
            "symbol": sh.symbol.upper(),
            "timeframe": sh.timeframe,
            "strategy_group_id": sh.strategy_group_id,
            "side": sh.side.value,
            "entry_price": sh.entry_price,
            "stop_loss": sh.stop_loss,
            "take_profit": sh.take_profit,
            "probability_tp": sh.probability_tp,
            "rejection_reason": sh.rejection_reason,
            "opened_at": _iso(sh.opened_at),
            "resolved_at": _iso(sh.resolved_at),
            "hit_level": sh.hit_level,
            "r_multiple": sh.r_multiple,
            "regime": sh.regime,
            "session": sh.session,
            "mtf_aligned": sh.mtf_aligned,
            "indicators_snapshot": dict(sh.indicators_snapshot or {}),
        }

    @staticmethod
    def _deserialize_shadow(d: Any) -> ShadowTrade | None:
        if not isinstance(d, dict):
            return None
        try:
            opened = _parse_dt(d.get("opened_at"))
            if opened is None:
                return None
            return ShadowTrade(
                shadow_id=str(d["shadow_id"]),
                symbol=str(d["symbol"]).upper(),
                timeframe=str(d["timeframe"]),
                strategy_group_id=str(d["strategy_group_id"]),
                side=Side(str(d["side"])),
                entry_price=float(d["entry_price"]),
                stop_loss=float(d["stop_loss"]),
                take_profit=float(d["take_profit"]),
                probability_tp=float(d.get("probability_tp", 0.5)),
                rejection_reason=str(d.get("rejection_reason", "")),
                opened_at=opened,
                resolved_at=_parse_dt(d.get("resolved_at")),
                hit_level=None if d.get("hit_level") is None else str(d["hit_level"]),
                r_multiple=None if d.get("r_multiple") is None else float(d["r_multiple"]),
                regime=str(d.get("regime", "")),
                session=str(d.get("session", "")),
                mtf_aligned=None if d.get("mtf_aligned") is None else bool(d["mtf_aligned"]),
                indicators_snapshot={
                    str(k): float(v)
                    for k, v in (d.get("indicators_snapshot") or {}).items()
                    if isinstance(v, (int, float))
                },
            )
        except (KeyError, ValueError, TypeError):
            return None

    @staticmethod
    def _serialize_autopsy(a: TradeAutopsy) -> dict[str, Any]:
        return {
            "trade_id": a.trade_id,
            "symbol": a.symbol.upper(),
            "timeframe": a.timeframe,
            "strategy_group_id": a.strategy_group_id,
            "origin": a.origin,
            "cause_code": a.cause_code,
            "summary": a.summary,
            "severity": a.severity,
            "metrics": dict(a.metrics),
            "created_at": _iso(a.created_at),
        }

    @staticmethod
    def _deserialize_autopsy(d: Any) -> TradeAutopsy | None:
        if not isinstance(d, dict):
            return None
        try:
            created = _parse_dt(d.get("created_at")) or datetime.now(tz=UTC)
            sev = str(d.get("severity", "info"))
            if sev not in ("info", "warn", "high"):
                sev = "info"
            return TradeAutopsy(
                trade_id=str(d["trade_id"]),
                symbol=str(d["symbol"]).upper(),
                timeframe=str(d["timeframe"]),
                strategy_group_id=str(d.get("strategy_group_id", "")),
                origin=str(d.get("origin", "paper")),
                cause_code=str(d["cause_code"]),
                summary=str(d.get("summary", "")),
                severity=sev,  # type: ignore[arg-type]
                metrics={
                    str(k): float(v)
                    for k, v in (d.get("metrics") or {}).items()
                    if isinstance(v, (int, float))
                },
                created_at=created,
            )
        except (KeyError, ValueError, TypeError):
            return None

    @staticmethod
    def _serialize_insight(i: LearnedInsight) -> dict[str, Any]:
        return {
            "symbol": i.symbol.upper(),
            "timeframe": i.timeframe,
            "strategy_group_id": i.strategy_group_id,
            "session": i.session,
            "regime": i.regime,
            "verdict": i.verdict,
            "study_trades": i.study_trades,
            "oos_trades": i.oos_trades,
            "win_rate_oos": i.win_rate_oos,
            "profit_factor_oos": i.profit_factor_oos,
            "expectancy_r_oos": i.expectancy_r_oos,
            "bayesian_r": i.bayesian_r,
            "max_dd_oos": i.max_dd_oos,
            "mae_p75_atr": i.mae_p75_atr,
            "mfe_p65_atr": i.mfe_p65_atr,
            "recommended_sl_atr": i.recommended_sl_atr,
            "recommended_rr": i.recommended_rr,
            "updated_at": _iso(i.updated_at),
            "summary": i.summary,
        }

    @staticmethod
    def _deserialize_insight(d: Any) -> LearnedInsight | None:
        if not isinstance(d, dict):
            return None
        try:
            upd = _parse_dt(d.get("updated_at")) or datetime.now(tz=UTC)
            return LearnedInsight(
                symbol=str(d["symbol"]).upper(),
                timeframe=str(d["timeframe"]),
                strategy_group_id=str(d["strategy_group_id"]),
                session=str(d.get("session", "ALL")),
                regime=str(d.get("regime", "ALL")),
                verdict=str(d["verdict"]),
                study_trades=int(d.get("study_trades", 0)),
                oos_trades=int(d.get("oos_trades", 0)),
                win_rate_oos=float(d.get("win_rate_oos", 0.0)),
                profit_factor_oos=float(d.get("profit_factor_oos", 0.0)),
                expectancy_r_oos=float(d.get("expectancy_r_oos", 0.0)),
                bayesian_r=float(d.get("bayesian_r", 0.0)),
                max_dd_oos=float(d.get("max_dd_oos", 0.0)),
                mae_p75_atr=float(d.get("mae_p75_atr", 0.0)),
                mfe_p65_atr=float(d.get("mfe_p65_atr", 0.0)),
                recommended_sl_atr=float(d.get("recommended_sl_atr", 1.5)),
                recommended_rr=float(d.get("recommended_rr", 2.0)),
                updated_at=upd,
                summary=str(d.get("summary", "")),
            )
        except (KeyError, ValueError, TypeError):
            return None

    @staticmethod
    def _serialize_proposal(p: TuningProposal) -> dict[str, Any]:
        return {
            "proposal_id": p.proposal_id,
            "symbol": p.symbol.upper(),
            "timeframe": p.timeframe,
            "strategy_group_id": p.strategy_group_id,
            "title": p.title,
            "rationale": p.rationale,
            "evidence_count": p.evidence_count,
            "suggested_change": dict(p.suggested_change),
            "status": p.status,
            "created_at": _iso(p.created_at),
            "decided_at": _iso(p.decided_at),
        }

    @staticmethod
    def _deserialize_proposal(d: Any) -> TuningProposal | None:
        if not isinstance(d, dict):
            return None
        try:
            created = _parse_dt(d.get("created_at")) or datetime.now(tz=UTC)
            st = str(d.get("status", "PENDING"))
            if st not in ("PENDING", "APPROVED", "DISMISSED"):
                st = "PENDING"
            return TuningProposal(
                proposal_id=str(d["proposal_id"]),
                symbol=str(d["symbol"]).upper(),
                timeframe=str(d["timeframe"]),
                strategy_group_id=str(d.get("strategy_group_id", "")),
                title=str(d["title"]),
                rationale=str(d.get("rationale", "")),
                evidence_count=int(d.get("evidence_count", 0)),
                suggested_change=dict(d.get("suggested_change") or {}),
                status=st,  # type: ignore[arg-type]
                created_at=created,
                decided_at=_parse_dt(d.get("decided_at")),
            )
        except (KeyError, ValueError, TypeError):
            return None
