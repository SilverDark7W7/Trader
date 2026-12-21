"""EventBus en memoria thread-safe (cumple el puerto ports.bus.EventBus)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any


class InMemoryEventBus:
    """Despacha eventos por tipo exacto (y suscriptores comodín de `object`).

    Es thread-safe para suscribir/desuscribir/publicar desde cualquier hilo.
    Los manejadores se ejecutan en el hilo que publica: para la UI se debe
    suscribir un puente Qt (QueuedConnection) que reenvíe al hilo principal.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._handlers: dict[type, list[Callable[[Any], None]]] = {}

    def subscribe(self, event_type: type, handler: Callable[[Any], None]) -> None:
        with self._lock:
            self._handlers.setdefault(event_type, []).append(handler)

    def unsubscribe(self, event_type: type, handler: Callable[[Any], None]) -> None:
        with self._lock:
            handlers = self._handlers.get(event_type, [])
            if handler in handlers:
                handlers.remove(handler)

    def publish(self, event: object) -> None:
        with self._lock:
            specific = list(self._handlers.get(type(event), ()))
            wildcard = list(self._handlers.get(object, ())) if type(event) is not object else []
        for handler in (*specific, *wildcard):
            handler(event)
