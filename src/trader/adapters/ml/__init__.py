"""Adaptador ML local en CPU puro (Python stdlib math, cero librerías pesadas)."""

from trader.adapters.ml.scorer import (
    FEATURE_NAMES,
    BayesianLogisticScorer,
    extract_feature_vector,
)
from trader.adapters.ml.trainer import (
    SpawnTrainerHandle,
    SpawnTrainerRunner,
    train_walk_forward_logistic,
)

__all__ = [
    "FEATURE_NAMES",
    "BayesianLogisticScorer",
    "SpawnTrainerHandle",
    "SpawnTrainerRunner",
    "extract_feature_vector",
    "train_walk_forward_logistic",
]
