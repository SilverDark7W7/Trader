"""Adaptador de captura de región de pantalla con mss (X11 en Linux, GDI en Windows)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import mss
import mss.tools

from trader.ports.capture import CaptureRegion


class MssScreenCapturer:
    """Implementa ScreenCapturer; reutiliza una instancia mss por hilo."""

    def __init__(self, png_compression_level: int = 1) -> None:
        self._level = png_compression_level
        self._local = threading.local()
        self.last_capture_ms: float = 0.0

    def _sct(self) -> mss.base.MSSBase:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def capture_region(self, region: CaptureRegion, output_path: Path) -> Path:
        if region.width <= 0 or region.height <= 0:
            raise ValueError("La región de captura debe tener ancho y alto > 0.")
        t0 = time.perf_counter()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shot = self._sct().grab(
            {
                "left": int(region.left),
                "top": int(region.top),
                "width": int(region.width),
                "height": int(region.height),
            }
        )
        mss.tools.to_png(shot.rgb, shot.size, level=self._level, output=str(output_path))
        self.last_capture_ms = (time.perf_counter() - t0) * 1000.0
        return output_path
