"""Modo trabajador 24/7 sin pantalla (headless) para Android Termux, Raspberry Pi o servidores Linux.

Ejecuta exactamente el mismo motor de Trader (Feed WebSocket, SignalService, AutoPilot,
AUTO PAR, AUTO CAMBIO, PaperTrader con reglas de broker, ShadowTracker, LearningService
y Auxiliar Chartista de 10 patrones) sin importar PySide6 ni PyQtGraph (~50–80 MB RAM).
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from trader.adapters.bus.memory import InMemoryEventBus
from trader.adapters.feeds.binance import wall_clock_ms
from trader.adapters.feeds.factory import create_market_feed
from trader.adapters.feeds.futures_context import BinanceFuturesContextProvider
from trader.adapters.feeds.instrument_specs import BinanceInstrumentSpecProvider
from trader.adapters.feeds.open_positions_poller import OpenPositionsPricePoller
from trader.adapters.feeds.opportunity_scanner import scan_best_asset_opportunity
from trader.adapters.feeds.resampling import higher_timeframe_for
from trader.adapters.ml.scorer import BayesianLogisticScorer
from trader.adapters.ml.trainer import SpawnTrainerRunner
from trader.adapters.storage.signal_log import JsonlSignalLogger
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.application.autopilot_service import AutoPilotService
from trader.application.brain_sync_service import BrainSyncService
from trader.application.chartist_assistant import ChartistAssistantService
from trader.application.journal_service import JournalService
from trader.application.learning_service import LearningService
from trader.application.live_monitor import LiveMonitor
from trader.application.paper_trader import PaperAccountConfig, PaperTrader
from trader.application.shadow_tracker import ShadowTracker
from trader.application.signal_service import SignalService
from trader.config import Settings, load_ui_preferences, save_ui_preferences
from trader.domain.engine.rules import EngineParams
from trader.domain.events import (
    AutoPilotAssetSwitched,
    AutoPilotGroupSwitched,
    AutoPilotSignalSkipped,
    AutoPilotStateChanged,
    CandleUpdated,
    ChartistNotice,
    FeedStatusChanged,
    PaperTradeClosed,
    ShadowTradeResolved,
    SignalConfirmed,
    SignalPreparing,
)
from trader.domain.latency import LatencyTracker
from trader.domain.learning.models import AutoPilotConfig
from trader.domain.learning.scanner import CRYPTO_ASSET_POOLS
from trader.domain.models import Candle, MarketType, Side
from trader.domain.strategies.recommender import GroupMetadata
from trader.runtime import run_async


# Colores ANSI limpios para Termux y terminales Linux/Windows (sin librerías externas)
_USE_COLOR = sys.stdout.isatty()
_RESET = "\033[0m" if _USE_COLOR else ""
_BOLD = "\033[1m" if _USE_COLOR else ""
_DIM = "\033[2m" if _USE_COLOR else ""
_CYAN = "\033[96m" if _USE_COLOR else ""
_GREEN = "\033[92m" if _USE_COLOR else ""
_RED = "\033[91m" if _USE_COLOR else ""
_AMBER = "\033[93m" if _USE_COLOR else ""
_BLUE = "\033[94m" if _USE_COLOR else ""

_GROUP_LABELS: dict[str, str] = {
    "impulso_rapido": "Impulso Rápido",
    "tendencia_institucional": "Tendencia Inst.",
    "cazador_rangos": "Cazador Rangos",
    "ruptura_volatilidad": "Ruptura Volat.",
    "flujo_intradia_vwap": "Flujo VWAP",
}

_POOL_LABELS: dict[str, str] = {
    "all": "Todas (8)",
    "group_a": "Grupo A (Líderes)",
    "group_b": "Grupo B (Altcoins)",
}


def _c(text: str, color: str) -> str:
    return f"{color}{text}{_RESET}" if _USE_COLOR else text


def _short_price(val: float) -> str:
    if val >= 1000:
        return f"{val:,.2f}"
    if val >= 1:
        return f"{val:.4f}".rstrip("0").rstrip(".")
    return f"{val:.5f}".rstrip("0").rstrip(".")


def _short_group(gid: str) -> str:
    return _GROUP_LABELS.get(gid, gid)


def _default_android_or_data_dir(settings: Settings) -> Path:
    """En Android Termux usa ~/storage/downloads si existe para enviar fácil por WhatsApp/correo."""
    termux_dl = Path.home() / "storage" / "downloads"
    if termux_dl.exists() and termux_dl.is_dir():
        return termux_dl
    return settings.storage.data_dir


def _groups_meta(settings: Settings) -> tuple[GroupMetadata, ...]:
    return tuple(
        GroupMetadata(
            id=g.id,
            name=g.name,
            tier=g.tier,
            target_regimes=g.target_regimes,
            ideal_markets=g.ideal_markets,
            min_timeframe=g.min_timeframe,
            ideal_timeframes=g.ideal_timeframes,
            requires_real_volume=g.requires_real_volume,
            volume_fallback_for_forex=g.volume_fallback_for_forex,
        )
        for g in settings.strategies.groups
    )


def run_headless_worker(
    *,
    settings: Settings,
    engine_params: EngineParams,
    market: MarketType = MarketType.CRYPTO,
    symbol: str | None = None,
    timeframe: str = "15m",
    asset_pool: str = "group_b",
    balance: float | None = None,
    risk_pct: float | None = None,
    auto_export_hours: float = 6.0,
    duration_s: float | None = None,
) -> int:
    """Arranca Trader en modo trabajador 24/7 sin interfaz gráfica (Auto + Auxiliar Chartista)."""
    ui_prefs = load_ui_preferences(settings.storage.ui_preferences_path)
    # Migración automática de preferencias heredadas (1% / 1× / 52% / auxiliar off) al perfil operativo actual
    from dataclasses import replace as _dc_replace

    migrated = False
    if (
        ui_prefs.paper_broker_profile == "crypto_futures_1x"
        or (
            ui_prefs.paper_broker_profile == "crypto_futures"
            and ui_prefs.paper_max_leverage <= 1.0
            and abs(ui_prefs.paper_risk_per_trade_pct - 1.0) < 1e-6
        )
    ):
        ui_prefs = _dc_replace(
            ui_prefs,
            paper_broker_profile="crypto_futures",
            paper_max_leverage=5.0,
            paper_risk_per_trade_pct=2.0,
            paper_allow_short=True,
            paper_fee_bps_per_side=5.0,
            paper_spread_bps=2.0,
            paper_min_notional_usd=5.0,
            max_auto_open_positions=2,
            auto_max_same_side_positions=2,
        )
        migrated = True
    if abs(ui_prefs.auto_min_probability - 0.52) < 1e-6:
        ui_prefs = _dc_replace(ui_prefs, auto_min_probability=0.40)
        migrated = True
    if not ui_prefs.chartist_assistant_allow_execution:
        ui_prefs = _dc_replace(ui_prefs, chartist_assistant_allow_execution=True)
        migrated = True
    if migrated:
        ui_prefs = ui_prefs.normalized()
        save_ui_preferences(ui_prefs, settings.storage.ui_preferences_path)
    pool_clean = asset_pool if asset_pool in ("all", "group_a", "group_b") else "all"
    if symbol:
        active_symbol = symbol.strip().upper()
    elif market is MarketType.CRYPTO:
        active_symbol = CRYPTO_ASSET_POOLS[pool_clean][0]
    else:
        active_symbol = settings.feeds.forex.default_symbol.upper()

    init_bal = float(balance) if balance is not None else ui_prefs.effective_paper_balance()
    use_risk = float(risk_pct) if risk_pct is not None else ui_prefs.paper_risk_per_trade_pct

    bus = InMemoryEventBus()
    repo = SqliteStorageRepository(settings.storage.db_path)
    signal_logger = JsonlSignalLogger(settings.storage.signals_log_path)
    brain_sync = BrainSyncService(repo)
    bus.subscribe(object, signal_logger)

    paper_ref: list[PaperTrader | None] = [None]
    shadow_ref: list[ShadowTracker | None] = [None]
    chartist_ref: list[ChartistAssistantService | None] = [None]
    current_gid = [ui_prefs.active_group_for(market.value)]
    last_prep_print: dict[tuple[str, str], float] = {}

    def _print_event(ev: object) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        ts_short = ts[:5]
        if isinstance(ev, FeedStatusChanged):
            st_u = ev.status.value.upper()
            if st_u == "CONNECTED":
                print(
                    _c(f"● {ts_short} CONECTADO · {ev.detail}", _GREEN + _BOLD),
                    flush=True,
                )
            elif st_u == "CONNECTING":
                print(_c(f"◌ {ts_short} Conectando · {ev.detail}...", _DIM), flush=True)
            elif st_u == "STOPPED":
                print(_c(f"■ {ts_short} {ev.detail}", _DIM), flush=True)
            else:
                print(_c(f"▲ {ts_short} FEED {st_u} · {ev.detail}", _AMBER), flush=True)
        elif isinstance(ev, CandleUpdated) and ev.candle.is_closed:
            c = ev.candle
            p_bal = paper_ref[0].balance if paper_ref[0] is not None else init_bal
            p_open = len(paper_ref[0].open_positions) if paper_ref[0] is not None else 0
            sh_open = shadow_ref[0].open_count() if shadow_ref[0] is not None else 0
            ch_val = (
                len(chartist_ref[0]._validated_names_for(c.market, c.timeframe))
                if chartist_ref[0] is not None
                else 0
            )
            print(
                "\n"
                + _c(f"── {ts_short} · {c.symbol} {c.timeframe} ──────────────────", _CYAN)
                + f"\n  Precio:   {_c(_short_price(c.close), _BOLD)}  |  {_short_group(current_gid[0])}"
                + f"\n  Paper:    {_c(f'${p_bal:,.2f}', _GREEN)}  |  Abiertas: {p_open}  |  Sombras: {sh_open}"
                + f"\n  Auxiliar: {ch_val}/10 validados · vigilando",
                flush=True,
            )
        elif isinstance(ev, SignalPreparing):
            s = ev.signal
            side_t = "COMPRA" if s.side is Side.BUY else "VENTA"
            now_m = time.monotonic()
            pkey = (s.symbol.upper(), side_t)
            # Evitar spam en pantalla si 3/4 parpadea varios segundos seguidos
            if (now_m - last_prep_print.get(pkey, 0.0)) < 60.0:
                return
            last_prep_print[pkey] = now_m
            side_col = _GREEN if s.side is Side.BUY else _RED
            print(
                "\n"
                + _c(f"⚡ {ts_short} CASI LISTO ({s.confluences}/{s.max_confluences}) · ", _AMBER + _BOLD)
                + _c(side_t, side_col + _BOLD)
                + f"\n   {s.symbol} {s.timeframe} @ {_short_price(s.price)}"
                + f"\n   {_c(s.reason, _DIM)}",
                flush=True,
            )
        elif isinstance(ev, SignalConfirmed):
            s = ev.signal
            is_buy = s.side is Side.BUY
            side_t = "COMPRA" if is_buy else "VENTA"
            ico = "🟢" if is_buy else "🔴"
            col = _GREEN if is_buy else _RED
            print(
                "\n"
                + _c(f"{ico} {ts_short} SEÑAL 4/4 CONFIRMADA · {side_t}", col + _BOLD)
                + f"\n   {s.symbol} {s.timeframe} @ {_short_price(s.price)}"
                + f"\n   {_c(s.reason, _DIM)}",
                flush=True,
            )
        elif isinstance(ev, PaperTradeClosed):
            tr = ev.trade
            r_v = tr.r_multiple or 0.0
            win = r_v > 0.0
            ico = "✅" if win else "❌"
            col = _GREEN if win else _RED
            side_t = "COMPRA" if tr.side is Side.BUY else "VENTA"
            print(
                "\n"
                + _c(f"{ico} {ts_short} PAPER CERRADO · {tr.symbol} {side_t}", col + _BOLD)
                + f"\n   Resultado: {_c(f'{r_v:+.2f}R', col + _BOLD)}  |  Balance: {_c(f'${ev.balance:,.2f}', _BOLD)}",
                flush=True,
            )
            from dataclasses import replace as _dc_replace

            cur_p = load_ui_preferences(settings.storage.ui_preferences_path)
            save_ui_preferences(
                _dc_replace(cur_p, paper_current_balance=round(ev.balance, 4)).normalized(),
                settings.storage.ui_preferences_path,
            )
        elif isinstance(ev, AutoPilotGroupSwitched):
            print(
                "\n"
                + _c(f"🔄 {ts_short} AUTO CAMBIO → {ev.new_group_name}", _CYAN + _BOLD)
                + f"\n   {_c(ev.reason, _DIM)}",
                flush=True,
            )
        elif isinstance(ev, AutoPilotAssetSwitched):
            print(
                "\n"
                + _c(f"🔄 {ts_short} AUTO PAR · {ev.previous_symbol} → {ev.new_symbol}", _CYAN + _BOLD)
                + f"\n   {_c(ev.reason, _DIM)}",
                flush=True,
            )
        elif isinstance(ev, AutoPilotSignalSkipped):
            print(
                _c(f"⊘ {ts_short} OMITIDA: ", _AMBER) + ev.reason,
                flush=True,
            )
        elif isinstance(ev, AutoPilotStateChanged):
            if ev.braked:
                print(_c(f"⚠ {ts_short} AUTO FRENADO · {ev.reason}", _RED + _BOLD), flush=True)
            elif not ev.enabled:
                print(_c(f"■ {ts_short} AUTO OFF · {ev.reason}", _DIM), flush=True)
        elif isinstance(ev, ChartistNotice):
            if ev.kind == "advisory":
                print(_c(f"★ {ts_short} {ev.message}", _GREEN + _BOLD), flush=True)
            elif ev.kind == "executed":
                print(_c(f"★ {ts_short} {ev.message}", _GREEN + _BOLD), flush=True)
            elif ev.kind == "promoted":
                print(_c(f"↑ {ts_short} {ev.message}", _GREEN), flush=True)
            elif ev.kind == "demoted":
                print(_c(f"↓ {ts_short} {ev.message}", _AMBER), flush=True)
            elif ev.kind == "shadow":
                clean_msg = ev.message.replace("[Auxiliar Chartista] ", "")
                print(_c(f"👁 {ts_short} Auxiliar (Sombra): ", _BLUE) + clean_msg, flush=True)
            elif ev.kind == "blocked":
                clean_msg = ev.message.replace("[Auxiliar Chartista] ", "")
                print(_c(f"⊘ {ts_short} Auxiliar: ", _DIM) + clean_msg, flush=True)
        elif isinstance(ev, ShadowTradeResolved):
            sh = ev.shadow_trade
            r_v = getattr(sh, "r_multiple", 0.0) or 0.0
            col = _GREEN if r_v > 0 else _RED
            hit = getattr(sh, "hit_level", "")
            print(
                _c(f"👁 {ts_short} Sombra {hit} ({r_v:+.2f}R) · ", col)
                + f"{getattr(sh, 'symbol', '')} {getattr(sh, 'strategy_group_id', '')}",
                flush=True,
            )

    journal = JournalService(
        repo=repo,
        publish=bus.publish,
        default_error_tags=settings.journal.default_error_tags,
        anti_tilt_consecutive_losses=settings.journal.anti_tilt_consecutive_losses,
    )
    futures_provider = BinanceFuturesContextProvider(
        enabled=ui_prefs.auto_futures_context_enabled,
    )
    if market is MarketType.CRYPTO and ui_prefs.auto_futures_context_enabled:
        futures_provider.track_symbol(active_symbol)
        futures_provider.start()

    # Reconstruir estadísticas Bayesianas limpias (sin sombras SHADOW_ONLY / CONTRA MTF en el pool)
    brain_sync.rebuild_bayesian_stats_from_history(
        time_decay_enabled=ui_prefs.learning_time_decay_enabled,
        half_life_days=ui_prefs.learning_half_life_days,
        min_sample_weight=ui_prefs.learning_min_sample_weight,
    )

    scorer = BayesianLogisticScorer()
    trainer = SpawnTrainerRunner()
    learning = LearningService(
        repo=repo,
        scorer=scorer,
        db_path=settings.storage.db_path,
        trainer=trainer,
        publish=bus.publish,
        recalibrate_every_n_trades=ui_prefs.recalibrate_every_n_trades,
        market=market,
        futures_context=futures_provider,
    )
    learning.load_pair_state(active_symbol, timeframe)
    bus.subscribe(object, learning.handle)

    spec_provider = BinanceInstrumentSpecProvider(
        binance_spot_base_url=settings.feeds.binance.rest_base_url,
        cache_path=settings.storage.data_dir / "instrument_specs_cache.json",
    )
    spec_provider.refresh_async(profile=ui_prefs.paper_broker_profile)

    paper = PaperTrader(
        journal=journal,
        config=PaperAccountConfig(
            initial_balance=init_bal,
            current_balance=init_bal,
            risk_per_trade_pct=use_risk,
            auto_execute_signals=True,
            fee_bps_per_side=ui_prefs.paper_fee_bps_per_side,
            spread_bps=ui_prefs.paper_spread_bps,
            broker_profile=ui_prefs.paper_broker_profile,
            max_leverage=ui_prefs.paper_max_leverage,
            allow_short=ui_prefs.paper_allow_short,
            min_notional_usd=ui_prefs.paper_min_notional_usd,
            min_sl_pct=ui_prefs.paper_min_sl_pct,
            auto_breakeven_enabled=ui_prefs.paper_auto_breakeven_enabled,
            auto_breakeven_trigger_r=ui_prefs.paper_auto_breakeven_trigger_r,
            auto_trailing_enabled=ui_prefs.paper_auto_trailing_enabled,
            auto_trailing_trigger_r=ui_prefs.paper_auto_trailing_trigger_r,
            auto_trailing_atr_mult=ui_prefs.paper_auto_trailing_atr_mult,
        ),
        market=market,
        publish=bus.publish,
        spec_provider=spec_provider,
    )
    paper.enabled = True
    paper_ref[0] = paper
    bus.subscribe(object, paper.handle)

    shadow = ShadowTracker(
        repo=repo,
        publish=bus.publish,
        fee_bps_per_side=ui_prefs.paper_fee_bps_per_side,
        spread_bps=ui_prefs.paper_spread_bps,
    )
    shadow_ref[0] = shadow

    def _cached_after(sym: str, tf: str, start_ms: int) -> list[Candle]:
        return repo.load_candles(sym, tf, start_ms=start_ms)

    today_utc = datetime.now(tz=UTC).date()
    cutoff_7d = datetime.now(tz=UTC) - timedelta(days=7)
    open_trades = [
        t
        for t in journal.list_trades_range(today_utc - timedelta(days=7), today_utc)
        if t.closed_at is None and t.origin not in ("gym", "self_study", "backtest")
    ]
    paper.track_existing(open_trades, candles_loader=_cached_after)
    open_shadows = [
        sh
        for sh in repo.list_shadow_trades(resolved_only=False, limit=200)
        if sh.resolved_at is None and sh.opened_at >= cutoff_7d
    ]
    shadow.track_existing(open_shadows, candles_loader=_cached_after)
    bus.subscribe(object, shadow.handle)

    state_lock = threading.Lock()
    current_sym = [active_symbol]
    pending_switch_sym: list[str | None] = [None]
    stop_event = threading.Event()
    active_signal_svc: list[SignalService | None] = [None]
    scan_in_flight = [False]

    def _on_switch_group(new_gid: str) -> None:
        with state_lock:
            current_gid[0] = new_gid
            svc = active_signal_svc[0]
        if svc is not None:
            svc.set_active_group(new_gid)

    def _request_asset_scan(cur_s: str, cur_tf: str, cur_m: MarketType, open_syms: frozenset[str]) -> None:
        with state_lock:
            if scan_in_flight[0]:
                return
            scan_in_flight[0] = True

        def _bg() -> None:
            try:
                wl = settings.markets.watchlist if cur_m is MarketType.CRYPTO else settings.feeds.forex.watchlist
                dec = scan_best_asset_opportunity(
                    market=cur_m,
                    current_symbol=cur_s,
                    timeframe=cur_tf,
                    open_symbols=open_syms,
                    max_open_positions=ui_prefs.max_auto_open_positions,
                    binance_rest_base_url=settings.feeds.binance.rest_base_url,
                    watchlist=wl,
                    asset_pool=pool_clean,
                )
                if dec.should_switch and autopilot.enabled:
                    autopilot.notify_asset_rotated(
                        previous_symbol=cur_s,
                        new_symbol=dec.target_symbol,
                        timeframe=cur_tf,
                        reason=dec.reason,
                        previous_score=dec.current_score,
                        new_score=dec.target_score,
                    )
                    with state_lock:
                        pending_switch_sym[0] = dec.target_symbol.upper()
                else:
                    ts_now = datetime.now().strftime("%H:%M")
                    print(_c(f"◌ {ts_now} AUTO PAR · mantiene {cur_s} ({dec.reason})", _DIM), flush=True)
            except Exception as exc:
                logging.getLogger("trader").warning("Worker asset scan error: %s", exc)
            finally:
                with state_lock:
                    scan_in_flight[0] = False

        threading.Thread(target=_bg, name="trader-headless-scan", daemon=True).start()

    autopilot = AutoPilotService(
        paper_trader=paper,
        learning=learning,
        shadow_tracker=shadow,
        journal=journal,
        repo=repo,
        groups_metadata=_groups_meta(settings),
        config=AutoPilotConfig(
            min_probability=ui_prefs.auto_min_probability,
            max_consecutive_losses=ui_prefs.auto_max_consecutive_losses,
            allow_playbook_switch=ui_prefs.auto_allow_playbook_switch,
            hysteresis_candles=ui_prefs.auto_playbook_confirm_candles,
            max_open_positions=ui_prefs.max_auto_open_positions,
            allow_asset_rotation=ui_prefs.auto_allow_asset_rotation,
            asset_idle_candles=ui_prefs.auto_asset_idle_candles,
            max_same_side_positions=ui_prefs.auto_max_same_side_positions,
            sl_cooldown_candles=ui_prefs.auto_sl_cooldown_candles,
            max_friction_r=ui_prefs.auto_max_friction_r,
            fee_bps_per_side=ui_prefs.paper_fee_bps_per_side,
            spread_bps=ui_prefs.paper_spread_bps,
            block_counter_mtf_trending=ui_prefs.auto_block_counter_mtf_trending,
            futures_context_enabled=ui_prefs.auto_futures_context_enabled,
            block_extreme_funding_crowding=ui_prefs.auto_block_extreme_funding_crowding,
            dynamic_risk_enabled=ui_prefs.auto_dynamic_risk_enabled,
            min_dynamic_risk_pct=ui_prefs.auto_min_dynamic_risk_pct,
            max_dynamic_risk_pct=ui_prefs.auto_max_dynamic_risk_pct,
            max_total_open_risk_pct=ui_prefs.auto_max_total_open_risk_pct,
        ),
        publish=bus.publish,
        on_switch_group=_on_switch_group,
        on_request_asset_scan=_request_asset_scan,
        futures_context=futures_provider,
    )
    bus.subscribe(object, autopilot.handle)

    chartist = ChartistAssistantService(
        paper_trader=paper,
        autopilot=autopilot,
        learning=learning,
        shadow_tracker=shadow,
        repo=repo,
        publish=bus.publish,
        enabled=ui_prefs.chartist_assistant_enabled,
        allow_execution=ui_prefs.chartist_assistant_allow_execution,
    )
    chartist_ref[0] = chartist
    chartist.update_settings(
        enabled=ui_prefs.chartist_assistant_enabled,
        allow_execution=ui_prefs.chartist_assistant_allow_execution,
        min_probability=ui_prefs.auto_min_probability,
    )
    learning.set_chartist_advisory_provider(chartist.get_active_advisory)
    autopilot.set_chartist_advisory_provider(chartist.get_active_advisory)
    bus.subscribe(object, chartist.handle)

    # Pre-evaluar ciclo de vida del Auxiliar para mostrar el resumen exacto en el encabezado
    from trader.domain.analysis.chartist import CHARTIST_PATTERN_IDS

    for _pid in CHARTIST_PATTERN_IDS:
        chartist.evaluate_pattern_lifecycle(market, timeframe, _pid, symbol_for_notice=active_symbol)
    val_names = chartist._validated_names_for(market, timeframe)
    val_summary = (
        f"{len(val_names)}/{len(CHARTIST_PATTERN_IDS)} ({', '.join(n.split('(')[0].strip() for n in val_names[:2])})"
        if val_names
        else f"0/{len(CHARTIST_PATTERN_IDS)} (cuarentena Sombra)"
    )
    print(
        "\n"
        + _c("══════════════════════════════════════════", _CYAN)
        + "\n"
        + _c("  TRADER 24/7 · MODO AUTÓNOMO (PAPER)", _CYAN + _BOLD)
        + "\n"
        + _c("──────────────────────────────────────────", _DIM)
        + f"\n  Par:      {_c(f'{active_symbol} ({timeframe})', _BOLD)} · {_POOL_LABELS.get(pool_clean, pool_clean)}"
        + f"\n  Capital:  {_c(f'${init_bal:,.2f}', _GREEN)} (Riesgo {use_risk:.1f}% · {ui_prefs.paper_max_leverage:g}× · Prob ≥{ui_prefs.auto_min_probability * 100:.0f}%)"
        + f"\n  Auxiliar: {_c(val_summary, _GREEN if val_names else _AMBER)} · Ejec: {'ON' if ui_prefs.chartist_assistant_allow_execution else 'OFF'}"
        + f"\n  Estado:   {_c('AUTO ACTIVO', _GREEN + _BOLD)} · Respaldo c/{auto_export_hours:g}h"
        + "\n"
        + _c("══════════════════════════════════════════\n", _CYAN),
        flush=True,
    )

    bus.subscribe(object, _print_event)
    autopilot.set_enabled(True, reason="Worker 24/7 iniciado en modo Auto (Solo Paper).")

    poller = OpenPositionsPricePoller(
        get_open_trades=lambda: list(paper.open_positions.values()),
        get_open_shadows=shadow.open_shadows,
        get_active_symbol=lambda: current_sym[0],
        publish=bus.publish,
        binance_rest_base_url=settings.feeds.binance.rest_base_url,
    )
    poller.start()

    last_export_ts = [time.monotonic()]

    def _maybe_auto_export(force: bool = False) -> None:
        if auto_export_hours <= 0 and not force:
            return
        if force or (time.monotonic() - last_export_ts[0]) >= auto_export_hours * 3600.0:
            last_export_ts[0] = time.monotonic()
            out_dir = _default_android_or_data_dir(settings)
            out_file = out_dir / "trader_brain_worker_latest.json"
            try:
                res = brain_sync.export_brain(out_file)
                print(
                    _c(f"💾 Respaldo guardado: {res.path.name}", _CYAN)
                    + f" ({res.trades_exported} ops · {res.shadows_exported} sombras · {res.insights_exported} fichas)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[EXPORT ERROR] {exc}", flush=True)

    def _handle_sigint(_sig: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    async def _run_loop() -> None:
        started_at = time.monotonic()
        groups_meta = _groups_meta(settings)
        while not stop_event.is_set():
            if duration_s is not None and (time.monotonic() - started_at) >= duration_s:
                break
            sym = current_sym[0]
            chartist.set_active_pair(sym, timeframe, market)
            learning.load_pair_state(sym, timeframe)

            sig_svc = SignalService(
                params=engine_params,
                publish=bus.publish,
                timer=time.perf_counter,
                history_capacity=settings.markets.history_candles,
                group_id=current_gid[0],
                groups_metadata=groups_meta,
            )
            with state_lock:
                active_signal_svc[0] = sig_svc

            def _handle_history(h_sym: str, h_tf: str, cands: list[Candle]) -> None:
                sig_svc.warmup(h_sym, h_tf, cands)
                closed = [c for c in cands if c.is_closed]
                if closed:
                    repo.save_candles(closed)
                    paper.catch_up_candles(h_sym, h_tf, closed)
                    shadow.catch_up_candles(h_sym, h_tf, closed)
                    chartist.warmup_history(h_sym, h_tf, closed)

            def _on_monitor_evt(ev: object) -> None:
                bus.publish(ev)
                sig_svc.handle(ev)

            tracker = LatencyTracker(
                ok_ms=settings.latency.ok_ms,
                warn_ms=settings.latency.warn_ms,
                stale_limit_s=settings.latency.stale_seconds,
            )

            monitor_holder: list[LiveMonitor] = []

            def _forward_status(event: FeedStatusChanged) -> None:
                if monitor_holder:
                    monitor_holder[0].handle_status(event)
                else:
                    bus.publish(event)

            feed = create_market_feed(
                market=market,
                settings=settings,
                on_status=_forward_status,
            )

            higher_tf = higher_timeframe_for(timeframe)

            async def _load_mtf_bg() -> None:
                if higher_tf == timeframe:
                    return
                refresh_s = 300.0
                while not stop_event.is_set():
                    try:
                        mtf_candles = await feed.fetch_historical(sym, higher_tf, 220)
                        sig_svc.update_mtf_candles(sym, higher_tf, mtf_candles)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logging.getLogger("trader").debug(
                            "MTF %s no disponible para %s: %s", higher_tf, sym, exc
                        )
                    await asyncio.sleep(refresh_s)

            mtf_task = asyncio.create_task(_load_mtf_bg())

            monitor = LiveMonitor(
                feed=feed,
                tracker=tracker,
                publish=_on_monitor_evt,
                clock_ms=wall_clock_ms,
                stale_check_interval_s=settings.feeds.stale_check_interval_seconds,
                on_history=_handle_history,
            )
            monitor_holder.append(monitor)

            mon_task = asyncio.create_task(
                monitor.run(
                    symbol=sym,
                    timeframes=(timeframe,),
                    history_limit=settings.markets.history_candles,
                    duration_s=None,
                )
            )

            async def _watchdog() -> None:
                while not stop_event.is_set() and not mon_task.done():
                    await asyncio.sleep(1.0)
                    _maybe_auto_export(force=False)
                    if duration_s is not None and (time.monotonic() - started_at) >= duration_s:
                        stop_event.set()
                        mon_task.cancel()
                        return
                    with state_lock:
                        next_sym = pending_switch_sym[0]
                        if next_sym is not None:
                            pending_switch_sym[0] = None
                            current_sym[0] = next_sym
                    if next_sym is not None:
                        mon_task.cancel()
                        return
                if not mon_task.done():
                    mon_task.cancel()

            wd_task = asyncio.create_task(_watchdog())
            try:
                await mon_task
            except asyncio.CancelledError:
                pass
            finally:
                wd_task.cancel()
                if not mtf_task.done():
                    mtf_task.cancel()
                await feed.close()
                with state_lock:
                    active_signal_svc[0] = None

    try:
        run_async(_run_loop())
    finally:
        _maybe_auto_export(force=True)
        futures_provider.stop()
        poller.stop()
        repo.close()
        print("[WORKER] Detenido limpiamente y cerebro respaldado.", flush=True)
    return 0
