"""Contratos puros e inmutables para estrategias, overlays y composición."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from trader.domain.engine.hub import MarketSnapshot
from trader.domain.models import Side, SignalStage
from trader.domain.regime.classifier import RegimeState


class StrategyRole(str, Enum):
    FILTER = "FILTER"
    SETUP = "SETUP"
    TRIGGER = "TRIGGER"
    FULL = "FULL"


class OverlayKind(str, Enum):
    SERIES = "series"
    ZONE = "zone"
    LEVEL = "level"


@dataclass(frozen=True, slots=True)
class ChartOverlay:
    """Descriptor puro de qué elemento dibujar en PyQtGraph (sin acoplar Qt)."""

    key: str
    kind: OverlayKind
    label: str
    color: str
    value_low: float | None = None
    value_high: float | None = None


@dataclass(frozen=True, slots=True)
class StrategyVote:
    """Resultado individual de una regla o estrategia en el equipo."""

    strategy_id: str
    role: StrategyRole
    side: Side | None
    passed: bool
    score: int
    max_score: int
    reason: str
    mentor_tip: str = ""
    stop_loss: float | None = None
    take_profit: float | None = None
    volume_mode_note: str = ""
    overlays: tuple[ChartOverlay, ...] = ()
    short_label: str = ""


@dataclass(frozen=True, slots=True)
class GroupEvaluation:
    """Evaluación agregada de un grupo/playbook completo sobre un MarketSnapshot."""

    group_id: str
    stage: SignalStage
    side: Side | None
    confluences: int
    max_confluences: int
    stop_loss: float | None
    take_profit: float | None
    reason: str
    mentor_message: str
    volume_mode_note: str
    votes: tuple[StrategyVote, ...]
    overlays: tuple[ChartOverlay, ...]


class StrategyProtocol(Protocol):
    @property
    def group_id(self) -> str: ...

    @property
    def required_indicators(self) -> frozenset[str]: ...

    @property
    def requires_real_volume(self) -> bool: ...

    def evaluate(
        self,
        snapshot: MarketSnapshot,
        regime: RegimeState,
    ) -> GroupEvaluation: ...
