"""Configuración de logs rotativos y verificación de arranque multiplataforma."""

from __future__ import annotations

import logging
import sqlite3
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from trader.config import Settings
from trader.runtime import detect_event_loop_name


def setup_rotating_logging(
    logs_dir: Path,
    *,
    filename: str = "trader.log",
    max_bytes: int = 2_000_000,
    backup_count: int = 5,
    logger_name: str = "trader",
) -> logging.Logger:
    """Configura un RotatingFileHandler UTF-8 seguro para Linux y Windows."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / filename

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    for handler in list(logger.handlers):
        if isinstance(handler, RotatingFileHandler):
            logger.removeHandler(handler)
            handler.close()

    handler = RotatingFileHandler(
        filename=str(log_path),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def run_startup_diagnostics(settings: Settings) -> list[str]:
    """Verifica Python, event loop, archivo de configuración y escritura SQLite WAL."""
    warnings: list[str] = []
    if sys.version_info < (3, 12):
        warnings.append(f"Se recomienda Python 3.12+ (detectado {sys.version.split()[0]}).")

    loop_name = detect_event_loop_name()
    if loop_name == "asyncio":
        warnings.append("uvloop/winloop no disponible; usando asyncio estándar.")

    if not settings.config_path.exists():
        warnings.append(f"Archivo de configuración no encontrado: {settings.config_path}")

    try:
        settings.storage.data_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(settings.storage.db_path))
        mode = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
        conn.close()
        if not mode or str(mode[0]).lower() != "wal":
            warnings.append(f"SQLite no activó modo WAL (actual: {mode}).")
    except Exception as exc:
        warnings.append(f"Error verificando SQLite WAL: {exc}")

    return warnings
