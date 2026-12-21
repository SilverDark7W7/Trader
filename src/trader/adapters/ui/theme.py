"""Paleta oscura fintech y hojas de estilo QSS para Overlay y Dashboard."""

from __future__ import annotations

from trader.domain.models import LatencyStatus, Side, SignalStage

BG_DARK = "#0d1117"
BG_PANEL = "#131a24"
BG_CARD = "#192231"
BORDER_SUBTLE = "#263244"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"

ACCENT_CYAN = "#38bdf8"
COLOR_GREEN = "#10b981"
COLOR_AMBER = "#f59e0b"
COLOR_RED = "#ef4444"
COLOR_NEUTRAL = "#64748b"


def latency_color(status: LatencyStatus) -> str:
    if status is LatencyStatus.OK:
        return COLOR_GREEN
    if status is LatencyStatus.WARN:
        return COLOR_AMBER
    return COLOR_RED


def signal_colors(stage: SignalStage, side: Side | None) -> tuple[str, str]:
    """Devuelve (color_borde_texto, color_fondo) para la tarjeta de señal."""
    if stage is SignalStage.CONFIRMED and side is Side.BUY:
        return COLOR_GREEN, "rgba(16, 185, 129, 0.22)"
    if stage is SignalStage.CONFIRMED and side is Side.SELL:
        return COLOR_RED, "rgba(239, 68, 68, 0.22)"
    if stage is SignalStage.PREPARING:
        return COLOR_AMBER, "rgba(245, 158, 11, 0.20)"
    return COLOR_NEUTRAL, "rgba(100, 116, 139, 0.16)"


APP_QSS = f"""
QMainWindow, QWidget {{
    background-color: {BG_DARK};
    color: {TEXT_PRIMARY};
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
    font-size: 13px;
}}
QFrame#Panel {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
}}
QFrame#Card {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}
QPushButton {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: 600;
}}
QPushButton:hover {{
    border-color: {ACCENT_CYAN};
    background-color: #1e293b;
}}
QPushButton:checked {{
    background-color: rgba(56, 189, 248, 0.20);
    border-color: {ACCENT_CYAN};
    color: {ACCENT_CYAN};
}}
QListWidget {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    padding: 4px;
}}
QListWidget::item {{
    padding: 6px 8px;
    border-radius: 6px;
}}
QListWidget::item:selected {{
    background-color: rgba(56, 189, 248, 0.18);
    color: {TEXT_PRIMARY};
}}
QComboBox {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    padding: 4px 8px;
}}
QLabel#Muted {{
    color: {TEXT_MUTED};
    font-size: 12px;
}}
QLabel#Title {{
    font-size: 16px;
    font-weight: 700;
}}
"""
