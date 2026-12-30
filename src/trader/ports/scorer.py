"""Puerto desacoplado SignalScorer para inferencia local explicable en CPU."""

from __future__ import annotations

from typing import Protocol

from trader.domain.learning.models import ModelWeights, SignalFeatures, SignalScore


class SignalScorer(Protocol):
    """Contrato puro para evaluar señales 4/4 cerradas sin acoplar algoritmos ni storage."""

    def score(self, features: SignalFeatures) -> SignalScore:
        """Calcula probabilidad de TP, expectativa en R y las Top 3 razones (+/-)."""
        ...

    def reload_weights(self, weights: ModelWeights | None) -> None:
        """Actualiza atómicamente los pesos calibrados en memoria sin reiniciar el motor."""
        ...
