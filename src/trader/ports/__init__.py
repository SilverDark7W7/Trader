"""Contratos (puertos) typing.Protocol para desacoplar el núcleo de dominio."""

from trader.ports.bus import EventBus, EventHandler
from trader.ports.capture import CaptureRegion, ScreenCapturer
from trader.ports.feed import MarketFeed
from trader.ports.storage import CandleCache, StorageRepository

__all__ = [
    "CandleCache",
    "CaptureRegion",
    "EventBus",
    "EventHandler",
    "MarketFeed",
    "ScreenCapturer",
    "StorageRepository",
]
