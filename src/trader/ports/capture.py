"""Puerto para captura rápida de una región de pantalla (mss en Fase 4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class CaptureRegion:
    left: int
    top: int
    width: int
    height: int


class ScreenCapturer(Protocol):
    def capture_region(self, region: CaptureRegion, output_path: Path) -> Path:
        """Captura la región indicada y la guarda en output_path."""
        ...
