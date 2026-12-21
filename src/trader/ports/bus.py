"""Puerto de bus de eventos en memoria entre el hilo de datos y la UI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, TypeVar

EventT = TypeVar("EventT")
EventHandler = Callable[[EventT], None]


class EventBus(Protocol):
    def publish(self, event: object) -> None:
        """Publica un evento a todos los suscriptores de su tipo."""
        ...

    def subscribe(self, event_type: type[EventT], handler: EventHandler[EventT]) -> None:
        """Registra un manejador para el tipo de evento indicado."""
        ...

    def unsubscribe(self, event_type: type[EventT], handler: EventHandler[EventT]) -> None:
        """Elimina un manejador previamente suscrito."""
        ...
