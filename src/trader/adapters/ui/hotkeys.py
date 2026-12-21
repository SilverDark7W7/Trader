"""Atajos globales de teclado (Linux X11 / Windows) con pynput, con importación diferida."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

DEFAULT_HOTKEYS: dict[str, str] = {
    "buy": "<ctrl>+<shift>+b",
    "sell": "<ctrl>+<shift>+s",
    "capture": "<ctrl>+<shift>+c",
    "ghost": "<ctrl>+<shift>+g",
}


class GlobalHotkeys:
    """Registra atajos globales; los callbacks se ejecutan en el hilo de pynput.

    El llamador debe reenviar al hilo de la UI (p. ej. con una señal Qt).
    """

    def __init__(self, bindings: dict[str, Callable[[], None]], combos: dict[str, str] | None = None) -> None:
        self._bindings = bindings
        self._combos = combos or DEFAULT_HOTKEYS
        self._listener: Any = None
        self.error: str = ""

    def start(self) -> bool:
        try:
            from pynput import keyboard
        except Exception as exc:  # pragma: no cover - depende del entorno gráfico
            self.error = f"pynput no disponible: {exc}"
            return False

        mapping = {
            self._combos[name]: callback
            for name, callback in self._bindings.items()
            if name in self._combos
        }
        try:
            self._listener = keyboard.GlobalHotKeys(mapping)
            self._listener.daemon = True
            self._listener.start()
        except Exception as exc:  # pragma: no cover - depende del entorno gráfico
            self.error = f"No se pudieron registrar atajos globales: {exc}"
            self._listener = None
            return False
        return True

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
