"""Catálogo puro de estrategias plug-and-play, compositor y recomendador en dominio."""

from trader.domain.strategies.composer import StrategyComposer
from trader.domain.strategies.playbooks import (
    ALL_PLAYBOOKS,
    CORE_GROUP_IDS,
    get_playbook,
)
from trader.domain.strategies.protocol import (
    ChartOverlay,
    GroupEvaluation,
    OverlayKind,
    StrategyProtocol,
    StrategyRole,
    StrategyVote,
)
from trader.domain.strategies.recommender import (
    GroupMetadata,
    GroupRecommendation,
    RecommendationStatus,
    StrategyRecommender,
)

__all__ = [
    "ALL_PLAYBOOKS",
    "CORE_GROUP_IDS",
    "ChartOverlay",
    "GroupEvaluation",
    "GroupMetadata",
    "GroupRecommendation",
    "OverlayKind",
    "RecommendationStatus",
    "StrategyComposer",
    "StrategyProtocol",
    "StrategyRecommender",
    "StrategyRole",
    "StrategyVote",
    "get_playbook",
]
