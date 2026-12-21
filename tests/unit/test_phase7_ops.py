"""Pruebas de la Fase 7: logs rotativos, diagnóstico de arranque y perfilado E2E."""

from __future__ import annotations

from pathlib import Path

from trader.config import load_settings
from trader.logging_setup import run_startup_diagnostics, setup_rotating_logging
from trader.profiler import run_end_to_end_profile


def test_rotating_logging_creates_and_rotates_files(tmp_path: Path) -> None:
    logger = setup_rotating_logging(
        tmp_path / "logs",
        filename="test.log",
        max_bytes=200,
        backup_count=2,
        logger_name="trader.test_rot",
    )
    for i in range(25):
        logger.info("Mensaje de prueba de rotación número %d con relleno", i)
    for h in list(logger.handlers):
        h.flush()
        h.close()
        logger.removeHandler(h)

    assert (tmp_path / "logs" / "test.log").exists()
    assert (tmp_path / "logs" / "test.log.1").exists()


def test_startup_diagnostics_and_end_to_end_profile() -> None:
    settings = load_settings()
    warnings = run_startup_diagnostics(settings)
    assert isinstance(warnings, list)

    report = run_end_to_end_profile(iterations=500)
    assert report.iterations == 500
    assert report.total_local_avg_us < 5_000.0
    assert report.sqlite_write_avg_us > 0.0
