"""Selección del event loop de asyncio más rápido según el sistema operativo."""

from __future__ import annotations

import importlib
import sys


def select_event_loop_name(platform: str | None = None) -> str:
    """Devuelve el nombre del event loop preferido para la plataforma indicada."""
    target = sys.platform if platform is None else platform
    return "winloop" if target == "win32" else "uvloop"


def install_best_event_loop() -> str:
    """Instala uvloop (Linux/macOS) o winloop (Windows) si está disponible.

    Retorna el nombre del loop activo ('uvloop', 'winloop' o 'asyncio').
    """
    preferred = select_event_loop_name()
    try:
        module = importlib.import_module(preferred)
    except ImportError:
        return "asyncio"

    install = getattr(module, "install", None)
    if callable(install):
        install()
        return preferred
    return "asyncio"
