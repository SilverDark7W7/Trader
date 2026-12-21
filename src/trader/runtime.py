"""Selección y ejecución del event loop de asyncio más rápido según el SO."""

from __future__ import annotations

import asyncio
import importlib
import sys
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


def select_event_loop_name(platform: str | None = None) -> str:
    """Devuelve el nombre del event loop preferido para la plataforma indicada."""
    target = sys.platform if platform is None else platform
    return "winloop" if target == "win32" else "uvloop"


def detect_event_loop_name(platform: str | None = None) -> str:
    """Detecta si uvloop/winloop está disponible sin instalar nada globalmente."""
    preferred = select_event_loop_name(platform)
    try:
        module = importlib.import_module(preferred)
    except ImportError:
        return "asyncio"
    return preferred if callable(getattr(module, "run", None)) else "asyncio"


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Ejecuta una corrutina usando uvloop.run / winloop.run o asyncio.run."""
    preferred = select_event_loop_name()
    try:
        module = importlib.import_module(preferred)
    except ImportError:
        return asyncio.run(coro)

    runner = getattr(module, "run", None)
    if callable(runner):
        return runner(coro)
    return asyncio.run(coro)
