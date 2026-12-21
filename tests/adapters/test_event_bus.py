"""Pruebas del bus de eventos en memoria thread-safe."""

from __future__ import annotations

import threading

from trader.adapters.bus.memory import InMemoryEventBus


class _EvtA:
    def __init__(self, value: int) -> None:
        self.value = value


class _EvtB:
    pass


def test_event_bus_subscribe_unsubscribe_and_wildcard() -> None:
    bus = InMemoryEventBus()
    seen_a: list[int] = []
    seen_all: list[object] = []

    def on_a(evt: _EvtA) -> None:
        seen_a.append(evt.value)

    bus.subscribe(_EvtA, on_a)
    bus.subscribe(object, seen_all.append)

    bus.publish(_EvtA(1))
    bus.publish(_EvtB())
    assert seen_a == [1]
    assert len(seen_all) == 2

    bus.unsubscribe(_EvtA, on_a)
    bus.publish(_EvtA(2))
    assert seen_a == [1]
    assert len(seen_all) == 3


def test_event_bus_is_thread_safe() -> None:
    bus = InMemoryEventBus()
    lock = threading.Lock()
    received: list[int] = []

    def handler(evt: _EvtA) -> None:
        with lock:
            received.append(evt.value)

    bus.subscribe(_EvtA, handler)

    def worker(start: int) -> None:
        for i in range(start, start + 100):
            bus.publish(_EvtA(i))

    threads = [threading.Thread(target=worker, args=(k * 100,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(received) == 400
