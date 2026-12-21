"""Alertas sonoras multiplataforma sin dependencias pesadas (Windows winsound / Linux paplay|aplay)."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

_TONES: dict[str, tuple[float, float]] = {
    "buy": (880.0, 0.18),
    "sell": (440.0, 0.22),
    "preparing": (660.0, 0.10),
    "critical": (300.0, 0.30),
}


def _write_tone(path: Path, freq: float, duration_s: float, rate: int = 22_050) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(rate * duration_s)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        data = bytearray()
        for i in range(frames):
            envelope = min(1.0, i / 200.0, (frames - i) / 200.0)
            sample = int(12_000 * envelope * math.sin(2.0 * math.pi * freq * i / rate))
            data += struct.pack("<h", sample)
        wav.writeframes(bytes(data))


class SoundPlayer:
    """Genera tonos WAV cortos una vez y los reproduce de forma asíncrona."""

    def __init__(self, sounds_dir: Path, enabled: bool = True) -> None:
        self._dir = sounds_dir
        self.enabled = enabled
        self._player_cmd = shutil.which("paplay") or shutil.which("aplay")

    def _path_for(self, kind: str) -> Path | None:
        if kind not in _TONES:
            return None
        path = self._dir / f"{kind}.wav"
        if not path.exists():
            freq, dur = _TONES[kind]
            _write_tone(path, freq, dur)
        return path

    def play(self, kind: str) -> bool:
        if not self.enabled:
            return False
        path = self._path_for(kind)
        if path is None:
            return False
        try:
            if sys.platform == "win32":
                import winsound

                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
                return True
            if self._player_cmd:
                subprocess.Popen(
                    [self._player_cmd, str(path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
        except Exception:
            return False
        return False
