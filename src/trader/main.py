"""Composition root inicial de Trader (Fase 0)."""

from __future__ import annotations

import platform
from pathlib import Path

from trader import __version__
from trader.config import load_settings
from trader.runtime import install_best_event_loop


def main(config_path: Path | None = None) -> int:
    """Carga configuración, prepara el runtime óptimo y muestra resumen de arranque."""
    settings = load_settings(config_path)
    loop_name = install_best_event_loop()

    print(f"{settings.app.name} v{__version__} [{settings.app.mode}]")
    print(f"SO: {platform.system()} {platform.release()} | Event loop: {loop_name}")
    print(
        f"Mercado inicial: {settings.markets.default_market} "
        f"{settings.markets.default_symbol} ({', '.join(settings.markets.timeframes)})"
    )
    print(
        f"Umbrales latencia: OK < {settings.latency.ok_ms:.0f} ms | "
        f"WARN <= {settings.latency.warn_ms:.0f} ms | "
        f"STALE > {settings.latency.stale_seconds:.1f} s"
    )
    print(f"DB SQLite (WAL): {settings.storage.db_path}")
    print(f"Capturas: {settings.storage.screenshots_dir}")
    print("Estado Fase 0: base hexagonal lista (sin conexión de red ni UI todavía).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
