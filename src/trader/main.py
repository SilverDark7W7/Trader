"""Composition root y CLI de Trader (Fases 0, 1 y 2)."""

from __future__ import annotations

import argparse
import platform
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trader import __version__
from trader.adapters.feeds.binance import BinanceFeed, FeedError, wall_clock_ms
from trader.adapters.storage.signal_log import JsonlSignalLogger
from trader.application.live_monitor import LiveMonitor
from trader.application.signal_service import SignalService
from trader.config import Settings, load_settings
from trader.domain.engine.rules import EngineParams
from trader.domain.engine.signal_engine import SignalEngine
from trader.domain.events import (
    CandleUpdated,
    FeedStatusChanged,
    LatencyUpdated,
    SignalCleared,
    SignalConfirmed,
    SignalEvaluated,
    SignalPreparing,
)
from trader.domain.models import Candle, LatencyStatus, MarketType, Side
from trader.domain.latency import LatencyTracker
from trader.runtime import detect_event_loop_name, run_async


def engine_params_from(settings: Settings) -> EngineParams:
    """Construye EngineParams a partir de Settings."""
    e = settings.engine
    return EngineParams(
        ema_fast=e.ema_fast,
        ema_slow=e.ema_slow,
        rsi_period=e.rsi_period,
        atr_period=e.atr_period,
        volume_period=e.volume_period,
        volume_multiplier=e.volume_multiplier,
        rsi_buy_min=e.rsi_buy_min,
        rsi_buy_max=e.rsi_buy_max,
        rsi_sell_min=e.rsi_sell_min,
        rsi_sell_max=e.rsi_sell_max,
        cooldown_candles=e.cooldown_candles,
        min_confluences_preparing=e.min_confluences_preparing,
        min_confluences_confirmed=e.min_confluences_confirmed,
        atr_stop_multiplier=e.atr_stop_multiplier,
        atr_target_multiplier=e.atr_target_multiplier,
    )


def _side_es(side: Side | None) -> str:
    if side is Side.BUY:
        return "COMPRA"
    if side is Side.SELL:
        return "VENTA"
    return "NEUTRAL"


class ConsolePrinter:
    """Imprime eventos del feed y del motor evitando saturar con logs de latencia."""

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

        if isinstance(event, SignalEvaluated):
            s = event.signal
            ind = s.indicators
            buy = int(ind.get("buy_score", 0))
            sell = int(ind.get("sell_score", 0))
            print(
                f"[MOTOR] {s.timeframe} cierre C={s.price:.2f} "
                f"compra={buy}/{s.max_confluences} venta={sell}/{s.max_confluences} "
                f"RSI={ind.get('rsi', 0.0):.1f} EMA20={ind.get('ema_fast', 0.0):.2f} "
                f"EMA50={ind.get('ema_slow', 0.0):.2f} "
                f"vol=x{ind.get('volume_ratio', 0.0):.2f} app={s.app_ms:.2f}ms",
                flush=True,
            )
            return

        if isinstance(event, SignalPreparing):
            s = event.signal
            print(
                f"[SEÑAL] PREPARANDO {_side_es(s.side)} {s.timeframe} "
                f"{s.confluences}/{s.max_confluences} precio={s.price:.2f} {s.reason}",
                flush=True,
            )
            return

        if isinstance(event, SignalConfirmed):
            s = event.signal
            ind = s.indicators
            print(
                f"[SEÑAL] CONFIRMADA {_side_es(s.side)} {s.timeframe} "
                f"{s.confluences}/{s.max_confluences} precio={s.price:.2f} "
                f"SL={ind.get('stop_suggest', 0.0):.2f} "
                f"TP={ind.get('target_suggest', 0.0):.2f} app={s.app_ms:.2f}ms",
                flush=True,
            )
            return

        if isinstance(event, SignalCleared):
            print(f"[SEÑAL] NEUTRAL {event.timeframe} (preparación disuelta)", flush=True)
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
    print(f"Log señales: {settings.storage.signals_log_path}")
    print("Estado: Fase 2 — motor de señales listo (uv run trader live | uv run trader bench)")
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
    signal_logger = JsonlSignalLogger(settings.storage.signals_log_path)

    def publish_signal(event: object) -> None:
        printer(event)
        signal_logger(event)

    signal_service = SignalService(
        params=engine_params_from(settings),
        publish=publish_signal,
        timer=time.perf_counter,
        history_capacity=history_limit,
    )

    def publish_monitor(event: object) -> None:
        printer(event)
        signal_service.handle(event)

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
        publish=publish_monitor,
        clock_ms=wall_clock_ms,
        stale_check_interval_s=settings.feeds.stale_check_interval_seconds,
        on_history=signal_service.warmup,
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
    print(
        f"Offset reloj inicial/final: "
        f"{report.initial_clock_offset_ms:+.1f} ms / {report.final_clock_offset_ms:+.1f} ms"
    )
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


def _cmd_bench(settings: Settings, args: argparse.Namespace) -> int:
    total_candles = max(201, int(args.candles))
    intrabar_steps = max(0, int(args.intrabar))
    warmup_count = 200

    rng = np.random.default_rng(42)
    changes = rng.normal(loc=0.0, scale=1.5, size=total_candles)
    volumes = rng.uniform(8.0, 22.0, size=total_candles)
    price = 45_000.0
    candles: list[Candle] = []
    base_ms = 1_700_000_000_000

    for i in range(total_candles):
        open_p = price
        close_p = max(1.0, price + float(changes[i]))
        spread = abs(float(changes[i])) * 0.5 + 0.5
        high_p = max(open_p, close_p) + spread
        low_p = min(open_p, close_p) - spread
        open_ms = base_ms + i * 60_000
        candles.append(
            Candle(
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="1m",
                open_time_ms=open_ms,
                close_time_ms=open_ms + 59_999,
                open=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=float(volumes[i]),
                is_closed=True,
            )
        )
        price = close_p

    engine = SignalEngine("BTCUSDT", "1m", params=engine_params_from(settings))
    engine.warmup(candles[:warmup_count])

    timings_us: list[float] = []
    preparing = 0
    confirmed = 0

    for candle in candles[warmup_count:]:
        for step in range(intrabar_steps):
            frac = (step + 1) / (intrabar_steps + 1)
            mid_close = candle.open + (candle.close - candle.open) * frac
            intra = Candle(
                market=candle.market,
                symbol=candle.symbol,
                timeframe=candle.timeframe,
                open_time_ms=candle.open_time_ms,
                close_time_ms=candle.close_time_ms,
                open=candle.open,
                high=max(candle.open, mid_close),
                low=min(candle.open, mid_close),
                close=mid_close,
                volume=candle.volume * frac,
                is_closed=False,
            )
            t0 = time.perf_counter()
            evts = engine.on_candle(intra)
            timings_us.append((time.perf_counter() - t0) * 1_000_000.0)
            for e in evts:
                if isinstance(e, SignalPreparing):
                    preparing += 1
                elif isinstance(e, SignalConfirmed):
                    confirmed += 1

        t0 = time.perf_counter()
        evts = engine.on_candle(candle)
        timings_us.append((time.perf_counter() - t0) * 1_000_000.0)
        for e in evts:
            if isinstance(e, SignalPreparing):
                preparing += 1
            elif isinstance(e, SignalConfirmed):
                confirmed += 1

    arr = np.array(timings_us, dtype=np.float64)
    avg_us = float(arr.mean())
    p99_us = float(np.percentile(arr, 99))
    max_us = float(arr.max())
    ok = avg_us < 5_000.0

    print(f"Benchmark motor O(1) — velas={total_candles - warmup_count}, intrabar={intrabar_steps}")
    print(f"Actualizaciones medidas: {len(timings_us)}")
    print(f"Promedio: {avg_us:.2f} µs | p99: {p99_us:.2f} µs | máx: {max_us:.2f} µs")
    print(f"Señales generadas: PREPARANDO={preparing} | CONFIRMADAS={confirmed}")
    print(f"Resultado: {'OK (< 5 ms)' if ok else 'FALLA (>= 5 ms)'}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trader", description="Asistente Trader CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Muestra resumen de configuración y runtime.")

    live = sub.add_parser("live", help="Conecta al feed en vivo de Binance y evalúa señales.")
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

    bench = sub.add_parser("bench", help="Mide rendimiento O(1) del motor de señales.")
    bench.add_argument("--candles", type=int, default=20_000, help="Total de velas sintéticas.")
    bench.add_argument("--intrabar", type=int, default=3, help="Ticks intravela por vela.")
    return parser


def main(argv: Sequence[str] | None = None, config_path: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings(config_path)

    if args.command == "live":
        return _cmd_live(settings, args)
    if args.command == "bench":
        return _cmd_bench(settings, args)
    return _cmd_info(settings)


if __name__ == "__main__":
    raise SystemExit(main())
