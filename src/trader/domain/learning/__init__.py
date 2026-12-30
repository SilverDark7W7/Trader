"""Dominio puro de la Membrana Adaptativa Explicable (Fase 4 — cero dependencias externas)."""

from trader.domain.learning.autopsy import diagnose_trade
from trader.domain.learning.autopilot import (
    AutoPilotState,
    evaluate_autopilot_entry,
    evaluate_playbook_switch,
    evaluate_safety_brake,
)
from trader.domain.learning.drift import evaluate_drift
from trader.domain.learning.models import (
    AutoPilotConfig,
    AutoPilotDecision,
    BayesianBucket,
    DriftStatus,
    ModelWeights,
    ScoreReason,
    ShadowTrade,
    SignalFeatures,
    SignalScore,
    TradeAutopsy,
    TrainingOutcome,
    TrainingSample,
    TuningProposal,
)
from trader.domain.learning.proposals import generate_tuning_proposals

__all__ = [
    "AutoPilotConfig",
    "AutoPilotDecision",
    "AutoPilotState",
    "BayesianBucket",
    "DriftStatus",
    "ModelWeights",
    "ScoreReason",
    "ShadowTrade",
    "SignalFeatures",
    "SignalScore",
    "TradeAutopsy",
    "TrainingOutcome",
    "TrainingSample",
    "TuningProposal",
    "diagnose_trade",
    "evaluate_autopilot_entry",
    "evaluate_drift",
    "evaluate_playbook_switch",
    "evaluate_safety_brake",
    "generate_tuning_proposals",
]
