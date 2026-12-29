"""Registro centralizado de iconos vectoriales (qtawesome / Material Design 6)."""

from __future__ import annotations

from functools import lru_cache

import qtawesome as qta
from PySide6.QtCore import QSize
from PySide6.QtGui import QIcon, QPixmap

from trader.adapters.ui.theme import TEXT_PRIMARY

ICON_MAP: dict[str, str] = {
    "menu": "mdi6.menu",
    "search": "mdi6.magnify",
    "live": "mdi6.chart-line",
    "alerts": "mdi6.bell-outline",
    "strategy": "mdi6.compass-outline",
    "backtest": "mdi6.history",
    "journal": "mdi6.book-open-variant",
    "star_filled": "mdi6.star",
    "star_outline": "mdi6.star-outline",
    "center": "mdi6.crosshairs-gps",
    "tools": "mdi6.tools",
    "ghost": "mdi6.ghost-outline",
    "region": "mdi6.crop",
    "capture": "mdi6.camera-outline",
    "sound_on": "mdi6.volume-high",
    "sound_off": "mdi6.volume-off",
    "paper": "mdi6.wallet-outline",
    "overlay": "mdi6.layers-outline",
    "buy": "mdi6.trending-up",
    "sell": "mdi6.trending-down",
    "check": "mdi6.check-circle",
    "pending": "mdi6.circle-outline",
    "clock": "mdi6.clock-outline",
    "shield": "mdi6.shield-check-outline",
    "rsi": "mdi6.pulse",
    "volume": "mdi6.chart-bar",
    "atr": "mdi6.speedometer",
    "close": "mdi6.close",
    "crypto": "mdi6.currency-btc",
    "forex": "mdi6.currency-usd",
    "all": "mdi6.view-grid-outline",
    "dot": "mdi6.circle",
    "warning": "mdi6.alert-circle-outline",
    "save": "mdi6.content-save-outline",
    "confirm": "mdi6.check-bold",
    "settings": "mdi6.cog-outline",
    "reset": "mdi6.restore",
    "font": "mdi6.format-size",
    "test_sound": "mdi6.volume-source",
    "gym": "mdi6.dumbbell",
}


@lru_cache(maxsize=256)
def app_icon(name: str, color: str = TEXT_PRIMARY) -> QIcon:
    """Devuelve un QIcon vectorial cacheado desde qtawesome (Material Design 6)."""
    glyph = ICON_MAP.get(name, name)
    try:
        return qta.icon(glyph, color=color)
    except Exception:
        return QIcon()


@lru_cache(maxsize=256)
def app_pixmap(name: str, color: str = TEXT_PRIMARY, size: int = 16) -> QPixmap:
    """Devuelve un QPixmap vectorial para incrustar iconos en QLabel."""
    return app_icon(name, color=color).pixmap(QSize(size, size))
