"""Composition root y CLI de Trader (Fases 0 y 1)."""

from __future__ import annotations

import argparse
import platform
import time
from collections.abc import Sequence
from pathlib import Path

from trader import __version__
from trader.adapters.feeds.binance import BinanceFeed, FeedError, wall_clock_ms
from trader.application.live_monitor import LiveMonitor
from trader.config import Settings, load_settings
from trader.domain.events import CandleUpdated, FeedStatusChanged, LatencyUpdated
from trader.domain.latency import LatencyTracker
from trader.domain.models import LatencyStatus
from trader.runtime import detect_event_loop_name, run_async


class ConsolePrinter:
    """Imprime eventos del feed en consola evitando saturar con logs de latencia."""

    def __init__(self, latency_interval_s: float = 1.0) -> None:
        self._latency_interval_s = latency_interval_s
        self._last_latency_print = 0.0

    def __call__(self, event: object) -> None:
        if isinstance(event, FeedStatusChanged):
            extra = ""
            if event.attempt:
                extra += f" intento={event.attempt}"
            if event.retry_in_s > 0:
                extra += f" espera={event.retry_in_s:.2f}s"
            detail = f" {event.detail}" if event.detail else ""
            print(f"[FEED] {event.status.value.upper()}{extra}{detail}", flush=True)
            return

        if isinstance(event, CandleUpdated) and event.candle.is_closed:
            c = event.candle
            print(
                f"[VELA] {c.timeframe} cerrada "
                f"O={c.open:.2f} H={c.high:.2f} L={c.low:.2f} "
                f"C={c.close:.2f} V={c.volume:.4f}",
                flush=True,
            )
            return

        if isinstance(event, LatencyUpdated):
            snap = event.snapshot
            now = time.monotonic()
            is_critical = snap.status is LatencyStatus.CRITICAL
            if not is_critical and (now - self._last_latency_print) < self._latency_interval_s:
                return
            self._last_latency_print = now
            stale_txt = f" stale={snap.stale_seconds:.1f}s" if snap.stale_seconds > 0 else ""
            print(
                f"[LAT] red={snap.network_ms:.1f}ms app={snap.app_ms:.2f}ms "
                f"total={snap.total_ms:.1f}ms offset={snap.clock_offset_ms:+.1f}ms"
                f"{stale_txt} {snap.status.value.upper()}",
                flush=True,
            )


def _cmd_info(settings: Settings) -> int:
    loop_name = detect_event_loop_name()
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
    print("Estado: Fase 1 — feed Binance listo (uv run trader live)")
    return 0


def _cmd_live(settings: Settings, args: argparse.Namespace) -> int:
    symbol = (args.symbol or settings.markets.default_symbol).upper()
    timeframes = (
        tuple(tf.strip() for tf in args.timeframes.split(",") if tf.strip())
        if args.timeframes
        else settings.markets.timeframes
    )
    history_limit = args.history if args.history is not None else settings.markets.history_candles
    duration_s = args.duration

    printer = ConsolePrinter()
    tracker = LatencyTracker(
        ok_ms=settings.latency.ok_ms,
        warn_ms=settings.latency.warn_ms,
        stale_limit_s=settings.latency.stale_seconds,
    )

    monitor_holder: list[LiveMonitor] = []

    def forward_status(event: FeedStatusChanged) -> None:
        if monitor_holder:
            monitor_holder[0].handle_status(event)
        else:
            printer(event)

    binance_cfg = settings.feeds.binance
    feed = BinanceFeed(
        rest_base_url=binance_cfg.rest_base_url,
        ws_base_url=binance_cfg.ws_base_url,
        backoff_base_s=binance_cfg.backoff_base_seconds,
        backoff_cap_s=binance_cfg.backoff_max_seconds,
        on_status=forward_status,
        force_drop_after_s=args.simulate_drop_after,
    )
    monitor = LiveMonitor(
        feed=feed,
        tracker=tracker,
        publish=printer,
        clock_ms=wall_clock_ms,
        stale_check_interval_s=settings.feeds.stale_check_interval_seconds,
    )
    monitor_holder.append(monitor)

    loop_name = detect_event_loop_name()
    print(
        f"Iniciando live Binance: {symbol} ({', '.join(timeframes)}) "
        f"| duración={duration_s}s | loop={loop_name}",
        flush=True,
    )

    try:
        report = run_async(
            monitor.run(
                symbol=symbol,
                timeframes=timeframes,
                history_limit=history_limit,
                duration_s=duration_s,
            )
        )
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.", flush=True)
        return 130
    except (FeedError, ValueError) as exc:
        print(f"[ERROR] {exc}", flush=True)
        return 1

    hist_summary = ", ".join(f"{tf}={cnt}" for tf, cnt in report.history_counts.items())
    lat = report.latency
    print("\n--- Resumen sesión live ---")
    print(f"Símbolo: {report.symbol} | Timeframes: {', '.join(report.timeframes)}")
    print(f"Offset reloj (exchange - local): {report.clock_offset_ms:+.1f} ms")
    print(f"Históricos: {hist_summary}")
    print(
        f"Ticks: {report.ticks} | Velas cerradas: {report.closed_candles} | "
        f"Reconexiones: {report.reconnects} | Alertas stale: {report.stale_alerts}"
    )
    print(
        f"Latencia red: p50={lat.p50_network_ms:.1f} ms | p95={lat.p95_network_ms:.1f} ms | "
        f"máx={lat.max_network_ms:.1f} ms | app prom={lat.avg_app_ms:.2f} ms "
        f"(muestras={lat.samples})"
    )
    return 0 if report.ticks > 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trader", description="Asistente Trader CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Muestra resumen de configuración y runtime.")

    live = sub.add_parser("live", help="Conecta al feed en vivo de Binance.")
    live.add_argument("--symbol", default=None, help="Par (ej. BTCUSDT).")
    live.add_argument("--timeframes", default=None, help="Lista separada por comas (ej. 1m,5m).")
    live.add_argument("--duration", type=float, default=60.0, help="Duración en segundos.")
    live.add_argument("--history", type=int, default=None, help="Velas históricas por timeframe.")
    live.add_argument(
        "--simulate-drop-after",
        type=float,
        default=None,
        help="Simula una caída única del WebSocket tras N segundos conectados.",
    )
    return parser


def main(argv: Sequence[str] | None = None, config_path: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings(config_path)

    if args.command == "live":
        return _cmd_live(settings, args)
    return _cmd_info(settings)


if __name__ == "__main__":
    raise SystemExit(main())
