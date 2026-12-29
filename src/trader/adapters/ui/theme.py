"""Paleta oscura fintech y generador dinámico de estilos QSS con escalado de fuentes."""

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


def build_app_qss(font_size: int = 14) -> str:
    """Construye la hoja QSS completa escalando fuentes y paddings de forma proporcional."""
    base = max(11, min(22, int(font_size)))
    muted = max(10, base - 1)
    title = base + 4
    pad_v = max(5, int(round(base * 0.44)))
    pad_h = max(8, int(round(base * 0.72)))

    return f"""
QMainWindow, QWidget, QDialog {{
    background-color: {BG_DARK};
    color: {TEXT_PRIMARY};
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
    font-size: {base}px;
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
    padding: {pad_v}px {pad_h}px;
    font-size: {base}px;
    font-weight: 600;
}}
QPushButton:hover {{
    border-color: {ACCENT_CYAN};
    background-color: #1e293b;
}}
QPushButton:pressed {{
    background-color: rgba(56, 189, 248, 0.30);
    border-color: {ACCENT_CYAN};
    padding-top: {pad_v + 1}px;
    padding-bottom: {max(3, pad_v - 1)}px;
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
    font-size: {base}px;
}}
QListWidget::item {{
    padding: 6px 8px;
    border-radius: 6px;
}}
QListWidget::item:selected {{
    background-color: rgba(56, 189, 248, 0.18);
    color: {TEXT_PRIMARY};
}}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QTextEdit {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    padding: 5px 8px;
    font-size: {base}px;
}}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:focus, QTextEdit:focus {{
    border-color: {ACCENT_CYAN};
}}
QCheckBox {{
    spacing: 8px;
    font-size: {base}px;
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: #0f172a;
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: {ACCENT_CYAN};
}}
QLabel#Muted {{
    color: {TEXT_MUTED};
    font-size: {muted}px;
}}
QLabel#Title {{
    font-size: {title}px;
    font-weight: 700;
}}
QToolTip {{
    background-color: #0f172a;
    color: {TEXT_PRIMARY};
    border: 1px solid {ACCENT_CYAN};
    border-radius: 6px;
    padding: 6px 8px;
    font-size: {muted}px;
}}
"""


APP_QSS = build_app_qss(14)
