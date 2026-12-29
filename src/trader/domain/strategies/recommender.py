"""Recomendador determinístico de grupos según mercado, volumen, temporalidad y régimen."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from trader.domain.models import MarketType
from trader.domain.regime.classifier import MarketRegime


class RecommendationStatus(str, Enum):
    RECOMENDADO = "recomendado"
    CAUTELA = "cautela"
    NO_RECOMENDADO = "no_recomendado"
    ESPERAR_VOLATILIDAD = "esperar_volatilidad"


_TF_MINUTES: dict[str, int] = {
    "1m": 1,
    "2m": 2,
    "3m": 3,
    "5m": 5,
    "10m": 10,
    "15m": 15,
    "30m": 30,
    "45m": 45,
    "1h": 60,
    "2h": 120,
    "3h": 180,
    "4h": 240,
    "6h": 360,
    "8h": 480,
    "12h": 720,
    "1d": 1440,
}


@dataclass(frozen=True, slots=True)
class GroupMetadata:
    id: str
    name: str
    tier: str
    target_regimes: tuple[str, ...]
    ideal_markets: tuple[str, ...]
    min_timeframe: str
    ideal_timeframes: tuple[str, ...]
    requires_real_volume: bool
    volume_fallback_for_forex: bool


@dataclass(frozen=True, slots=True)
class GroupRecommendation:
    group_id: str
    status: RecommendationStatus
    score: int
    reason: str
    hard_blocked: bool = False


class StrategyRecommender:
    """Evalúa qué grupo conviene ahora mismo y explica claramente el porqué."""

    def __init__(self, groups: Sequence[GroupMetadata]) -> None:
        self._groups = tuple(groups)

    def evaluate_group(
        self,
        group: GroupMetadata,
        *,
        market: MarketType,
        has_real_volume: bool,
        timeframe: str,
        regime: MarketRegime,
    ) -> GroupRecommendation:
        # 1. Incompatibilidad dura: requiere volumen real y el mercado no lo tiene (ej. VWAP en Forex)
        if group.requires_real_volume and not has_real_volume:
            return GroupRecommendation(
                group_id=group.id,
                status=RecommendationStatus.NO_RECOMENDADO,
                score=-100,
                reason="Bloqueado en Forex: requiere volumen real centralizado (solo Cripto Binance).",
                hard_blocked=True,
            )

        if market.value not in group.ideal_markets:
            return GroupRecommendation(
                group_id=group.id,
                status=RecommendationStatus.NO_RECOMENDADO,
                score=-50,
                reason=f"Diseñado para {', '.join(m.upper() for m in group.ideal_markets)}, no para {market.value.upper()}.",
                hard_blocked=group.requires_real_volume,
            )

        # 2. Volatilidad extrema -> pausar
        if regime is MarketRegime.VOLATILE:
            return GroupRecommendation(
                group_id=group.id,
                status=RecommendationStatus.ESPERAR_VOLATILIDAD,
                score=0,
                reason="Volatilidad extrema detectada: conviene pausar entradas hasta que el rango se normalice.",
                hard_blocked=False,
            )

        tf_min = _TF_MINUTES.get(timeframe, 5)
        min_req = _TF_MINUTES.get(group.min_timeframe, 1)
        tf_too_fast = tf_min < min_req
        tf_ideal = timeframe in group.ideal_timeframes
        regime_match = regime.value in group.target_regimes

        # 3. Advertencia explícita de ruido en 1m-3m para estrategias lentas
        if tf_too_fast:
            return GroupRecommendation(
                group_id=group.id,
                status=RecommendationStatus.NO_RECOMENDADO,
                score=10,
                reason=(
                    f"Demasiado ruido en {timeframe}: {group.name} requiere al menos {group.min_timeframe} "
                    f"(ideal {', '.join(group.ideal_timeframes)})."
                ),
            )

        if not regime_match:
            target_txt = ", ".join(r.upper() for r in group.target_regimes)
            return GroupRecommendation(
                group_id=group.id,
                status=RecommendationStatus.NO_RECOMENDADO,
                score=20,
                reason=(
                    f"El mercado está en {regime.value.upper()}, pero este grupo rinde en {target_txt}."
                ),
            )

        score = 80 + (15 if tf_ideal else 5)
        if not has_real_volume and group.volume_fallback_for_forex:
            extra = " (usando expansión ATR en lugar de volumen en Forex)"
        else:
            extra = ""

        if tf_ideal:
            return GroupRecommendation(
                group_id=group.id,
                status=RecommendationStatus.RECOMENDADO,
                score=score,
                reason=f"Ideal ahora: régimen {regime.value.upper()} y velas {timeframe}{extra}.",
            )
        return GroupRecommendation(
            group_id=group.id,
            status=RecommendationStatus.CAUTELA,
            score=score - 15,
            reason=f"Compatible con régimen {regime.value.upper()}, aunque rinde mejor en {', '.join(group.ideal_timeframes)}{extra}.",
        )

    def recommend_all(
        self,
        *,
        market: MarketType,
        has_real_volume: bool,
        timeframe: str,
        regime: MarketRegime,
        include_experimental: bool = False,
    ) -> list[GroupRecommendation]:
        recs = [
            self.evaluate_group(
                g,
                market=market,
                has_real_volume=has_real_volume,
                timeframe=timeframe,
                regime=regime,
            )
            for g in self._groups
            if include_experimental or g.tier == "core"
        ]
        recs.sort(key=lambda r: r.score, reverse=True)
        return recs

    def best_group_id(
        self,
        *,
        market: MarketType,
        has_real_volume: bool,
        timeframe: str,
        regime: MarketRegime,
    ) -> str:
        ranked = self.recommend_all(
            market=market,
            has_real_volume=has_real_volume,
            timeframe=timeframe,
            regime=regime,
        )
        for rec in ranked:
            if not rec.hard_blocked:
                return rec.group_id
        return "impulso_rapido"
