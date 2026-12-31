"""Composition root y CLI de Trader (Fases 0, 1 y 2)."""

from __future__ import annotations

import argparse
import platform
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from trader import __version__
from trader.adapters.feeds.binance import TIMEFRAME_MS, BinanceFeed, FeedError, wall_clock_ms
from trader.adapters.feeds.factory import create_market_feed
from trader.adapters.storage.candle_cache import SqliteCandleCache
from trader.adapters.storage.signal_log import JsonlSignalLogger
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.backtest_service import (
    compare_groups,
    compare_variants,
    sync_historical_cache,
)
from trader.application.journal_service import JournalService
from trader.application.live_monitor import LiveMonitor
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.application.signal_service import SignalService
from trader.config import Settings, load_settings
from trader.domain.backtest.models import BacktestConfig, BacktestResult
from trader.domain.backtest.simulator import run_backtest, run_group_backtest
from trader.domain.strategies.playbooks import CORE_GROUP_IDS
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
from trader.logging_setup import run_startup_diagnostics, setup_rotating_logging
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
    warnings = run_startup_diagnostics(settings)
    if warnings:
        for w in warnings:
            print(f"[DIAGNÓSTICO] {w}")
    else:
        print("Diagnóstico de arranque: OK (SQLite WAL + runtime listos)")
    print(
        "Estado: Fase 7 — etapa inicial completa "
        "(uv run trader ui | uv run trader live | uv run trader backtest | uv run trader profile)"
    )
    return 0


def _cmd_live(settings: Settings, args: argparse.Namespace) -> int:
    market = MarketType(args.market or settings.markets.default_market)
    default_sym = (
        settings.markets.default_symbol
        if market is MarketType.CRYPTO
        else settings.feeds.forex.default_symbol
    )
    symbol = (args.symbol or default_sym).upper()
    timeframes = (
        tuple(tf.strip() for tf in args.timeframes.split(",") if tf.strip())
        if args.timeframes
        else settings.markets.timeframes
    )
    history_limit = args.history if args.history is not None else settings.markets.history_candles
    duration_s = args.duration

    printer = ConsolePrinter()
    signal_logger = JsonlSignalLogger(settings.storage.signals_log_path)

    repo = SqliteStorageRepository(settings.storage.db_path) if args.paper else None
    paper_trader: PaperTrader | None = None
    if repo is not None:
        journal = JournalService(
            repo=repo,
            publish=printer,
            default_error_tags=settings.journal.default_error_tags,
            anti_tilt_consecutive_losses=settings.journal.anti_tilt_consecutive_losses,
        )
        paper_trader = PaperTrader(
            journal=journal,
            config=PaperAccountConfig(
                initial_balance=settings.paper_trading.initial_balance,
                risk_per_trade_pct=settings.paper_trading.risk_per_trade_pct,
                auto_execute_signals=settings.paper_trading.auto_execute_signals,
            ),
            market=market,
        )

    def publish_signal(event: object) -> None:
        printer(event)
        signal_logger(event)
        if paper_trader is not None:
            paper_trader.handle(event)

    signal_service = SignalService(
        params=engine_params_from(settings),
        publish=publish_signal,
        timer=time.perf_counter,
        history_capacity=history_limit,
    )

    def publish_monitor(event: object) -> None:
        printer(event)
        signal_service.handle(event)
        if paper_trader is not None:
            paper_trader.handle(event)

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

    feed = create_market_feed(
        market=market,
        settings=settings,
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
    paper_tag = " | PAPER=ON" if args.paper else ""
    print(
        f"Iniciando live {market.value.upper()}: {symbol} ({', '.join(timeframes)}) "
        f"| duración={duration_s}s | loop={loop_name}{paper_tag}",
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
    finally:
        if repo is not None:
            repo.close()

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
    import numpy as np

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


def _fmt_date(ms: int) -> str:
    if ms <= 0:
        return "-"
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")


def _fmt_pf(pf: float) -> str:
    return "inf" if pf == float("inf") else f"{pf:.2f}"


def _print_backtest_result(label: str, res: BacktestResult) -> None:
    m = res.metrics
    exits = ", ".join(f"{k}={v}" for k, v in sorted(m.exit_counts.items())) or "ninguna"
    print(f"\n=== Backtest [{label}] — {res.symbol} {res.timeframe} ===")
    print(f"Periodo: {_fmt_date(res.start_ms)} -> {_fmt_date(res.end_ms)}")
    print(
        f"Velas evaluadas: {res.candles_evaluated} (warmup={res.warmup_used}) | "
        f"Supuestos: cap=${res.config.initial_capital:,.0f}, riesgo={res.config.risk_per_trade_pct:.1f}%, "
        f"com={res.config.commission_bps:.1f}bps, spread={res.config.spread_bps:.1f}bps, "
        f"max_hold={res.config.max_hold_candles}"
    )
    print(
        f"Operaciones: {m.total_trades} (W={m.wins} / L={m.losses} / BE={m.breakeven}) | "
        f"Win rate: {m.win_rate_pct:.1f}% | Profit factor: {_fmt_pf(m.profit_factor)}"
    )
    print(
        f"Esperanza: {m.expectancy_r:+.3f}R (prom win {m.avg_win_r:+.2f}R / prom loss {m.avg_loss_r:+.2f}R)"
    )
    print(
        f"PnL neto: ${m.net_pnl:+,.2f} ({m.net_return_pct:+.2f}%) | "
        f"Capital final: ${m.final_capital:,.2f} | Comisiones: ${m.total_fees:,.2f}"
    )
    print(f"Max drawdown: ${m.max_drawdown_abs:,.2f} ({m.max_drawdown_pct:.2f}%)")
    print(f"Salidas: {exits}")


def _cmd_backtest(settings: Settings, args: argparse.Namespace) -> int:
    symbol = (args.symbol or settings.markets.default_symbol).upper()
    timeframe = args.timeframe or "15m"
    if timeframe not in TIMEFRAME_MS:
        print(f"[ERROR] Timeframe no soportado: {timeframe}", flush=True)
        return 1

    days = int(args.days if args.days is not None else settings.backtest.default_days)
    if days < 1:
        print("[ERROR] --days debe ser >= 1.", flush=True)
        return 1

    bt_cfg = BacktestConfig(
        initial_capital=args.capital if args.capital is not None else settings.backtest.initial_capital,
        risk_per_trade_pct=args.risk_pct if args.risk_pct is not None else settings.backtest.risk_per_trade_pct,
        commission_bps=args.commission_bps if args.commission_bps is not None else settings.backtest.commission_bps,
        spread_bps=args.spread_bps if args.spread_bps is not None else settings.backtest.spread_bps,
        max_hold_candles=args.max_hold if args.max_hold is not None else settings.backtest.max_hold_candles,
        close_on_opposite_signal=settings.backtest.close_on_opposite_signal,
        warmup_candles=settings.backtest.warmup_candles,
    )

    interval_ms = TIMEFRAME_MS[timeframe]
    span_ms = days * 86_400_000 + bt_cfg.warmup_candles * interval_ms

    with SqliteCandleCache(settings.storage.db_path) as cache:
        if not args.offline:
            now_ms = wall_clock_ms()
            sync_start = now_ms - span_ms
            binance_cfg = settings.feeds.binance
            feed = BinanceFeed(
                rest_base_url=binance_cfg.rest_base_url,
                ws_base_url=binance_cfg.ws_base_url,
                backoff_base_s=binance_cfg.backoff_base_seconds,
                backoff_cap_s=binance_cfg.backoff_max_seconds,
            )
            print(
                f"Sincronizando caché SQLite ({cache.journal_mode().upper()}) "
                f"para {symbol} {timeframe} ({days} días + {bt_cfg.warmup_candles} warmup)...",
                flush=True,
            )
            try:
                downloaded, total_cached = run_async(
                    sync_historical_cache(
                        cache=cache,
                        fetcher=feed,
                        symbol=symbol,
                        timeframe=timeframe,
                        start_ms=sync_start,
                        end_ms=now_ms,
                        interval_ms=interval_ms,
                    )
                )
            except (FeedError, ValueError) as exc:
                print(f"[ERROR] {exc}", flush=True)
                return 1
            print(
                f"Caché lista: descargadas={downloaded}, disponibles en rango={total_cached}",
                flush=True,
            )

        bounds = cache.candle_bounds(symbol, timeframe)
        if bounds is None:
            print(
                f"[ERROR] No hay velas cacheadas para {symbol} {timeframe} en {settings.storage.db_path}. "
                "Ejecuta sin --offline primero.",
                flush=True,
            )
            return 1

        end_ms = bounds[1]
        start_ms = end_ms - span_ms
        candles = cache.load_candles(symbol, timeframe, start_ms=start_ms, end_ms=end_ms)

    if len(candles) <= bt_cfg.warmup_candles:
        print(
            f"[ERROR] Velas insuficientes ({len(candles)}) para warmup={bt_cfg.warmup_candles}.",
            flush=True,
        )
        return 1

    base_params = engine_params_from(settings)
    t0 = time.perf_counter()

    if getattr(args, "compare_groups", False):
        results = compare_groups(candles, CORE_GROUP_IDS, base_params, bt_cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for gid, res in results:
            _print_backtest_result(gid, res)
        print(f"\n--- Comparativa de 5 grupos ({len(candles)} velas, {elapsed_ms:.1f} ms) ---")
        for gid, res in results:
            m = res.metrics
            print(
                f"  {gid:<26} | trades={m.total_trades:>4} | WR={m.win_rate_pct:>5.1f}% | "
                f"PF={_fmt_pf(m.profit_factor):>5} | E[R]={m.expectancy_r:+.3f}R | "
                f"DD={m.max_drawdown_pct:>5.2f}% | PnL=${m.net_pnl:+,.2f}"
            )
    elif getattr(args, "group", None):
        gid = str(args.group)
        res = run_group_backtest(candles, gid, base_params, bt_cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _print_backtest_result(gid, res)
        print(f"Tiempo de simulación: {elapsed_ms:.1f} ms")
    elif args.compare:
        variants = [
            ("base (vol>=1.5x, RR 1:2)", base_params),
            ("vol_1.2 (vol>=1.2x, RR 1:2)", replace(base_params, volume_multiplier=1.2)),
            (
                "rr_2.5_rsi_amplio",
                replace(
                    base_params,
                    volume_multiplier=1.2,
                    atr_target_multiplier=2.5,
                    rsi_buy_min=45.0,
                    rsi_buy_max=75.0,
                    rsi_sell_min=25.0,
                    rsi_sell_max=55.0,
                ),
            ),
        ]
        results = compare_variants(candles, variants, bt_cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for label, res in results:
            _print_backtest_result(label, res)

        print(f"\n--- Comparativa rápida ({len(candles)} velas, {elapsed_ms:.1f} ms) ---")
        for label, res in results:
            m = res.metrics
            print(
                f"  {label:<28} | trades={m.total_trades:>4} | WR={m.win_rate_pct:>5.1f}% | "
                f"PF={_fmt_pf(m.profit_factor):>5} | E[R]={m.expectancy_r:+.3f}R | "
                f"DD={m.max_drawdown_pct:>5.2f}% | PnL=${m.net_pnl:+,.2f}"
            )
    else:
        res = run_backtest(candles, base_params, bt_cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _print_backtest_result("base", res)
        print(f"Tiempo de simulación: {elapsed_ms:.1f} ms")

    return 0


def _cmd_study(settings: Settings, args: argparse.Namespace) -> int:
    from trader.adapters.study.worker import SpawnStudyRunner
    from trader.application.self_study_service import SelfStudyService

    market = MarketType(args.market or settings.markets.default_market)
    default_sym = (
        settings.markets.default_symbol
        if market is MarketType.CRYPTO
        else settings.feeds.forex.default_symbol
    )
    symbol = (args.symbol or default_sym).upper()
    timeframe = args.timeframe
    days = int(args.days)

    if args.sync:
        if market is MarketType.CRYPTO:
            now_ms = wall_clock_ms()
            start_ms = now_ms - days * 86_400_000
            interval_ms = TIMEFRAME_MS.get(timeframe, 900_000)
            feed = BinanceFeed(
                rest_base_url=settings.feeds.binance.rest_base_url,
                ws_base_url=settings.feeds.binance.ws_base_url,
            )
            with SqliteCandleCache(settings.storage.db_path) as cache:
                downloaded, total_cached = run_async(
                    sync_historical_cache(
                        cache=cache,
                        fetcher=feed,
                        symbol=symbol,
                        timeframe=timeframe,
                        start_ms=start_ms,
                        end_ms=now_ms,
                        interval_ms=interval_ms,
                    )
                )
            print(
                f"[SYNC] {symbol} {timeframe}: descargadas={downloaded}, total en rango={total_cached}."
            )
        else:
            fx_feed = create_market_feed(market=MarketType.FOREX, settings=settings)
            candles = run_async(fx_feed.fetch_historical(symbol, timeframe, 500))
            with SqliteCandleCache(settings.storage.db_path) as cache:
                cache.save_candles(candles)
                cache.flush()
            print(f"[SYNC] {len(candles)} velas Forex cacheadas para {symbol} {timeframe}.")

    from trader.domain.analysis.chartist import CHARTIST_PATTERN_IDS
    from trader.domain.study.walk_forward import ALL_STUDY_GROUP_IDS
    from trader.domain.trading.broker_rules import BROKER_PROFILES

    broker_profile = str(getattr(args, "broker_profile", "crypto_futures") or "crypto_futures")
    prof_spec = BROKER_PROFILES.get(broker_profile) or BROKER_PROFILES["crypto_futures"]
    comm_bps = prof_spec.fee_bps_per_side if market is MarketType.CRYPTO else 0.0
    spr_bps = prof_spec.spread_bps

    bt_cfg = BacktestConfig(
        initial_capital=settings.backtest.initial_capital,
        risk_per_trade_pct=settings.backtest.risk_per_trade_pct,
        commission_bps=comm_bps,
        spread_bps=spr_bps,
        max_hold_candles=settings.backtest.max_hold_candles,
        close_on_opposite_signal=settings.backtest.close_on_opposite_signal,
        warmup_candles=settings.backtest.warmup_candles,
    )
    study_groups = CHARTIST_PATTERN_IDS if getattr(args, "chartist_only", False) else ALL_STUDY_GROUP_IDS
    print(
        f"Iniciando Auto-Estudio Walk-Forward (subproceso spawn, perfil {broker_profile}, "
        f"{len(study_groups)} estrategias/patrones, solo caché SQLite) "
        f"para {symbol} {timeframe} [{market.value.upper()}]..."
    )
    t0 = time.perf_counter()
    with SqliteStorageRepository(settings.storage.db_path) as repo:
        service = SelfStudyService(repo=repo, runner=SpawnStudyRunner(), db_path=settings.storage.db_path)
        try:
            report = service.run_and_persist(
                symbol=symbol,
                timeframe=timeframe,
                market=market,
                group_ids=study_groups,
                engine_params=engine_params_from(settings),
                backtest_config=bt_cfg,
                min_study_trades=int(args.min_study),
                min_oos_trades=int(args.min_oos),
                broker_profile=broker_profile,
                on_progress=lambda pct, msg: print(f"  [{pct:>3}%] {msg}", flush=True),
            )
            repo.flush()
        except Exception as exc:
            print(f"[ERROR] {exc}")
            return 1

    elapsed_s = time.perf_counter() - t0
    print(
        f"\n--- Ficha de Auto-Estudio ({report.symbol} {report.timeframe} · "
        f"{report.study_candles} estudio / {report.oos_candles} OOS · {elapsed_s:.2f}s) ---"
    )
    for r in report.results:
        print(
            f"  [{r.verdict.value:<20}] {r.strategy_group_id:<24} | "
            f"Est={r.study_trades:>3} ({r.study_expectancy_r:+.2f}R) | "
            f"OOS={r.oos_trades:>3} ({r.oos_expectancy_r:+.2f}R, Bayes={r.bayesian_r:+.2f}R, PF={r.oos_pf:.2f}) | "
            f"MAE p75={r.mae_p75_atr:.2f}×ATR MFE p65={r.mfe_p65_atr:.2f}×ATR"
        )
    if report.best_validated is not None:
        b = report.best_validated
        print(
            f"\nGANADOR VALIDADO: {b.strategy_group_id} — {b.summary} "
            f"(SL sugerido {b.recommended_sl_atr:g}× ATR · R:R 1:{b.recommended_rr:g})"
        )
    else:
        print("\nNingún Playbook superó el Examen a Ciegas con muestra suficiente.")
    print(f"Fichas persistidas en learned_insights: {len(report.insights)}")
    return 0


def _cmd_profile(settings: Settings, args: argparse.Namespace) -> int:
    from trader.profiler import run_end_to_end_profile

    iters = max(200, int(args.iterations))
    rep = run_end_to_end_profile(iterations=iters, params=engine_params_from(settings))
    print(f"Perfilado extremo a extremo ({rep.iterations} iteraciones)")
    print(f"  Parseo orjson:    {rep.parse_avg_us:>7.2f} µs")
    print(f"  Motor O(1):       {rep.engine_avg_us:>7.2f} µs")
    print(f"  EventBus memoria: {rep.bus_avg_us:>7.2f} µs")
    print(f"  TOTAL tick local: {rep.total_local_avg_us:>7.2f} µs ({rep.total_local_avg_us / 1000.0:.4f} ms)")
    print(f"  SQLite WAL write: {rep.sqlite_write_avg_us:>7.2f} µs ({rep.sqlite_write_avg_us / 1000.0:.3f} ms)")
    print(f"  Delta memoria:    {rep.memory_delta_kb:+.1f} KB")
    ok = rep.total_local_avg_us < 5_000.0
    print(f"Resultado: {'OK (< 5 ms, sin necesidad de módulo Rust extra)' if ok else 'REVISAR'}")
    return 0 if ok else 1


def _cmd_train(settings: Settings, args: argparse.Namespace) -> int:
    from trader.adapters.ml.scorer import BayesianLogisticScorer
    from trader.adapters.ml.trainer import SpawnTrainerRunner
    from trader.application.learning_service import LearningService

    symbol = (args.symbol or settings.markets.default_symbol).upper()
    timeframe = str(args.timeframe or "15m")
    min_samples = max(10, int(args.min_samples))

    with SqliteStorageRepository(settings.storage.db_path) as repo:
        scorer = BayesianLogisticScorer()
        runner = SpawnTrainerRunner()
        svc = LearningService(
            repo=repo,
            scorer=scorer,
            db_path=settings.storage.db_path,
            trainer=runner,
        )
        print(
            f"Recalibrando Membrana Adaptativa (spawn offline, SQLite mode=ro): "
            f"{symbol} {timeframe} (mínimo {min_samples} ops)...",
            flush=True,
        )
        outcome = svc.run_recalibration_sync(
            symbol=symbol,
            timeframe=timeframe,
            min_total_samples=min_samples,
        )
        repo.flush()

    status = "ACEPTADOS" if outcome.accepted else "NO REEMPLAZADOS"
    print(f"\nResultado recalibración [{status}]: {outcome.reason}")
    if outcome.weights is not None:
        w = outcome.weights
        print(
            f"Pesos activos v{w.version} · train={w.train_samples} · OOS={w.oos_samples} · "
            f"Brier OOS={w.brier_oos:.4f} · E[R] OOS={w.expectancy_r_oos:+.3f}R"
        )
    return 0


def _cmd_ui(settings: Settings, args: argparse.Namespace) -> int:
    from trader.adapters.ui.app_controller import run_desktop_ui

    logger = setup_rotating_logging(settings.storage.logs_dir)
    for w in run_startup_diagnostics(settings):
        logger.warning("Startup diagnostic: %s", w)
    logger.info("Iniciando interfaz de escritorio Trader v%s", __version__)

    market = MarketType(args.market or settings.markets.default_market)
    default_sym = (
        settings.markets.default_symbol
        if market is MarketType.CRYPTO
        else settings.feeds.forex.default_symbol
    )
    symbol = args.symbol or default_sym
    timeframes = (
        tuple(tf.strip() for tf in args.timeframes.split(",") if tf.strip())
        if args.timeframes
        else settings.markets.timeframes
    )
    return run_desktop_ui(
        settings=settings,
        engine_params=engine_params_from(settings),
        market=market,
        symbol=symbol,
        timeframes=timeframes,
        overlay_only=bool(args.overlay_only),
        enable_feed=not bool(args.no_feed),
        enable_hotkeys=not bool(args.no_hotkeys),
        enable_paper=bool(args.paper),
        auto_close_s=args.auto_close,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trader", description="Asistente Trader CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Muestra resumen de configuración y runtime.")

    live = sub.add_parser("live", help="Conecta al feed en vivo (Cripto o Forex) y evalúa señales.")
    live.add_argument("--market", choices=["crypto", "forex"], default=None, help="Mercado (crypto|forex).")
    live.add_argument("--symbol", default=None, help="Par (ej. BTCUSDT o EURUSD).")
    live.add_argument("--timeframes", default=None, help="Lista separada por comas (ej. 1m,5m).")
    live.add_argument("--duration", type=float, default=60.0, help="Duración en segundos.")
    live.add_argument("--history", type=int, default=None, help="Velas históricas por timeframe.")
    live.add_argument("--paper", action="store_true", help="Activa Paper Trading registrando en SQLite.")
    live.add_argument(
        "--simulate-drop-after",
        type=float,
        default=None,
        help="Simula una caída única del WebSocket tras N segundos conectados.",
    )

    bench = sub.add_parser("bench", help="Mide rendimiento O(1) del motor de señales.")
    bench.add_argument("--candles", type=int, default=20_000, help="Total de velas sintéticas.")
    bench.add_argument("--intrabar", type=int, default=3, help="Ticks intravela por vela.")

    bt = sub.add_parser("backtest", help="Ejecuta backtest histórico con caché SQLite WAL.")
    bt.add_argument("--symbol", default=None, help="Par (ej. BTCUSDT).")
    bt.add_argument("--timeframe", default="15m", help="Temporalidad (ej. 15m, 1h, 5m).")
    bt.add_argument("--days", type=int, default=None, help="Días de histórico (ej. 90 a 180).")
    bt.add_argument("--offline", action="store_true", help="Usa solo caché SQLite sin red.")
    bt.add_argument("--compare", action="store_true", help="Compara 3 variantes de parámetros.")
    bt.add_argument("--group", default=None, help="Ejecuta un grupo/playbook específico (ej. tendencia_institucional).")
    bt.add_argument("--compare-groups", action="store_true", help="Compara los 5 grupos núcleo con IndicatorHub.")
    bt.add_argument("--capital", type=float, default=None, help="Capital inicial.")
    bt.add_argument("--risk-pct", type=float, default=None, help="Riesgo por operación (%%).")
    bt.add_argument("--commission-bps", type=float, default=None, help="Comisión por lado en bps.")
    bt.add_argument("--spread-bps", type=float, default=None, help="Spread total en bps.")
    bt.add_argument("--max-hold", type=int, default=None, help="Máximo de velas abiertas (0=sin límite).")

    ui = sub.add_parser("ui", help="Abre la app de escritorio PySide6 (Dashboard + Overlay).")
    ui.add_argument("--market", choices=["crypto", "forex"], default=None, help="Mercado inicial (crypto|forex).")
    ui.add_argument("--symbol", default=None, help="Par inicial (ej. BTCUSDT o EURUSD).")
    ui.add_argument("--timeframes", default=None, help="Lista separada por comas (ej. 1m,5m,15m).")
    ui.add_argument("--overlay-only", action="store_true", help="Abre únicamente el overlay flotante.")
    ui.add_argument("--no-feed", action="store_true", help="Inicia la UI sin conectar al feed.")
    ui.add_argument("--no-hotkeys", action="store_true", help="Desactiva atajos globales.")
    ui.add_argument("--paper", action="store_true", help="Inicia con Paper Trading activado.")
    ui.add_argument("--auto-close", type=float, default=None, help="Cierra automáticamente tras N segundos.")

    prof = sub.add_parser("profile", help="Perfila latencia extremo a extremo y uso de memoria.")
    prof.add_argument("--iterations", type=int, default=5_000, help="Número de ticks sintéticos.")

    study = sub.add_parser(
        "study",
        help="Ejecuta Auto-Estudio Walk-Forward en subproceso spawn (solo caché local por defecto).",
    )
    study.add_argument("--market", choices=["crypto", "forex"], default=None, help="Mercado (crypto|forex).")
    study.add_argument("--symbol", default=None, help="Par (ej. BTCUSDT o EURUSD).")
    study.add_argument("--timeframe", default="15m", help="Temporalidad (ej. 15m, 1h, 4h).")
    study.add_argument("--days", type=int, default=60, help="Días a sincronizar si se pasa --sync.")
    study.add_argument("--sync", action="store_true", help="Descarga histórico a SQLite antes de estudiar.")
    study.add_argument("--min-study", type=int, default=25, help="Mínimo de trades en bloque Estudio.")
    study.add_argument("--min-oos", type=int, default=8, help="Mínimo de trades en Examen a Ciegas OOS.")
    study.add_argument(
        "--broker-profile",
        choices=["crypto_futures", "crypto_spot", "forex_cfd"],
        default="crypto_futures",
        help="Perfil de broker para validar reglas y comisiones en Auto-Estudio.",
    )
    study.add_argument(
        "--chartist-only",
        action="store_true",
        help="Evalúa únicamente los 6 patrones del Auxiliar Chartista.",
    )

    train = sub.add_parser(
        "train",
        help="Recalibra pesos Walk-Forward de la Membrana Adaptativa en subproceso spawn offline.",
    )
    train.add_argument("--symbol", default=None, help="Par (ej. BTCUSDT o EURUSD).")
    train.add_argument("--timeframe", default="15m", help="Temporalidad (ej. 5m, 15m, 1h).")
    train.add_argument("--min-samples", type=int, default=20, help="Mínimo de operaciones cerradas.")

    worker = sub.add_parser(
        "worker",
        help="Corre Trader 24/7 sin pantalla (Android Termux / Linux) en modo Auto (Solo Paper) + Auxiliar.",
    )
    worker.add_argument("--market", choices=["crypto", "forex"], default="crypto", help="Mercado.")
    worker.add_argument("--symbol", default=None, help="Par inicial (ej. AVAXUSDT).")
    worker.add_argument("--timeframe", default="15m", help="Temporalidad fija (recomendado: 15m o 1h).")
    worker.add_argument(
        "--pool",
        choices=["all", "group_a", "group_b"],
        default="group_b",
        help="Bloque de criptos para AUTO PAR (default: group_b para no repetir tu PC principal).",
    )
    worker.add_argument("--balance", type=float, default=None, help="Capital virtual Paper inicial.")
    worker.add_argument("--risk-pct", type=float, default=None, help="Riesgo por operación (%%).")
    worker.add_argument(
        "--auto-export-hours",
        type=float,
        default=6.0,
        help="Exporta respaldo automático del cerebro .json cada N horas (0=solo al salir).",
    )
    worker.add_argument("--duration", type=float, default=None, help="Duración opcional en segundos.")

    bexp = sub.add_parser(
        "brain-export",
        help="Exporta el cerebro adaptativo (.json) para compartirlo entre PC y móvil.",
    )
    bexp.add_argument("--out", default=None, help="Ruta destino .json (default: Descargas en Android o data/).")

    bimp = sub.add_parser(
        "brain-import",
        help="Importa y fusiona un archivo .json del cerebro (deduplicado y recalibrado).",
    )
    bimp.add_argument("path", help="Ruta al archivo trader_brain_*.json.")
    return parser


def _cmd_worker(settings: Settings, args: argparse.Namespace) -> int:
    from trader.headless_worker import run_headless_worker

    setup_rotating_logging(settings.storage.logs_dir)
    return run_headless_worker(
        settings=settings,
        engine_params=engine_params_from(settings),
        market=MarketType(args.market or "crypto"),
        symbol=args.symbol,
        timeframe=args.timeframe,
        asset_pool=args.pool,
        balance=args.balance,
        risk_pct=args.risk_pct,
        auto_export_hours=float(args.auto_export_hours),
        duration_s=args.duration,
    )


def _cmd_brain_export(settings: Settings, args: argparse.Namespace) -> int:
    from trader.application.brain_sync_service import BrainSyncService
    from trader.headless_worker import _default_android_or_data_dir

    if args.out:
        out_path = Path(args.out).expanduser()
    else:
        fname = f"trader_brain_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        out_path = _default_android_or_data_dir(settings) / fname
    with SqliteStorageRepository(settings.storage.db_path) as repo:
        res = BrainSyncService(repo).export_brain(out_path)
    print(
        f"✓ Cerebro exportado a: {res.path}\n"
        f"  Operaciones: {res.trades_exported} | Sombras: {res.shadows_exported} | "
        f"Autopsias: {res.autopsies_exported} | Fichas Auto-Estudio: {res.insights_exported}"
    )
    return 0


def _cmd_brain_import(settings: Settings, args: argparse.Namespace) -> int:
    from trader.application.brain_sync_service import BrainSyncService

    in_path = Path(args.path).expanduser()
    if not in_path.exists():
        print(f"Error: no se encontró el archivo {in_path}")
        return 1
    with SqliteStorageRepository(settings.storage.db_path) as repo:
        res = BrainSyncService(repo).import_brain(in_path)
    print(
        f"✓ Cerebro fusionado desde: {res.path}\n"
        f"  +{res.trades_added} ops ({res.trades_skipped} duplicadas omitidas) | "
        f"+{res.shadows_added} sombras ({res.shadows_skipped} dup.) | "
        f"+{res.insights_merged} fichas | {res.buckets_rebuilt} buckets Bayesianos recalculados"
    )
    return 0


def main(argv: Sequence[str] | None = None, config_path: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings(config_path)

    if args.command == "live":
        return _cmd_live(settings, args)
    if args.command == "bench":
        return _cmd_bench(settings, args)
    if args.command == "backtest":
        return _cmd_backtest(settings, args)
    if args.command == "study":
        return _cmd_study(settings, args)
    if args.command == "train":
        return _cmd_train(settings, args)
    if args.command == "profile":
        return _cmd_profile(settings, args)
    if args.command == "ui":
        return _cmd_ui(settings, args)
    if args.command == "worker":
        return _cmd_worker(settings, args)
    if args.command == "brain-export":
        return _cmd_brain_export(settings, args)
    if args.command == "brain-import":
        return _cmd_brain_import(settings, args)
    return _cmd_info(settings)


if __name__ == "__main__":
    raise SystemExit(main())
