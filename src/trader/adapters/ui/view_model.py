"""Puente thread-safe Qt y ViewModel ligero (MVVM) para Overlay y Dashboard."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import QObject, Signal

from trader.domain.engine.indicators import (
    IncrementalBollinger,
    IncrementalEMA,
    IncrementalKeltner,
    IncrementalVWAP,
    RollingMean,
)
from trader.domain.events import (
    AutoPilotAssetSwitched,
    AutoPilotGroupSwitched,
    AutoPilotSignalSkipped,
    AutoPilotStateChanged,
    AutoPilotSwitchProgress,
    CandleUpdated,
    ChartistNotice,
    ChartistThoughtUpdated,
    DriftStatusUpdated,
    FeedStatusChanged,
    LatencyUpdated,
    PositionPriceTick,
    ShadowTradeResolved,
    SignalCleared,
    SignalConfirmed,
    SignalEvaluated,
    SignalPreparing,
    SignalScoredEvent,
    StrategyContextUpdated,
    TradeClosed,
    TradeLevelsUpdated,
    TradeRecorded,
)
from trader.domain.learning.models import DriftStatus, SignalScore
from trader.domain.journal.context import normalize_origin
from trader.domain.journal.levels import validate_sl_tp
from trader.domain.latency import candle_countdown_ms
from trader.domain.models import (
    Candle,
    FeedStatus,
    LatencySnapshot,
    LatencyStatus,
    Side,
    SignalSnapshot,
    SignalStage,
    TradeRecord,
)
from trader.ports.capture import CaptureRegion


class QtEventBridge(QObject):
    """Reenvía eventos desde el hilo asyncio/pynput al hilo principal Qt."""

    event_received = Signal(object)
    hotkey_triggered = Signal(str)

    def handle_event(self, event: object) -> None:
        self.event_received.emit(event)

    def handle_hotkey(self, action: str) -> None:
        self.hotkey_triggered.emit(action)


@dataclass(frozen=True, slots=True)
class AlertEntry:
    time_str: str
    symbol: str
    timeframe: str
    label: str
    detail: str
    stage: SignalStage
    side: Side | None


@dataclass(frozen=True, slots=True)
class ChartMarker:
    index: int
    price: float
    side: Side


class MarketViewModel(QObject):
    """Estado reactivo compartido entre OverlayWindow y DashboardWindow."""

    state_changed = Signal()
    candles_changed = Signal()
    alert_added = Signal(object)
    ghost_mode_changed = Signal(bool)
    region_changed = Signal(object)
    status_message = Signal(str)

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        ema_fast_period: int = 20,
        ema_slow_period: int = 50,
        max_candles: int = 300,
    ) -> None:
        super().__init__()
        self.active_symbol = symbol.upper()
        self.active_timeframe = timeframe
        self._ema_fast_period = ema_fast_period
        self._ema_slow_period = ema_slow_period
        self._max_candles = max_candles

        self.feed_status: FeedStatus = FeedStatus.CONNECTING
        self.feed_detail: str = "Iniciando..."
        self.latency: LatencySnapshot = LatencySnapshot(
            symbol=self.active_symbol,
            network_ms=0.0,
            app_ms=0.0,
            clock_offset_ms=0.0,
            stale_seconds=0.0,
            status=LatencyStatus.OK,
        )
        self.signal: SignalSnapshot | None = None
        self.strategy_context: StrategyContextUpdated | None = None
        self.last_signal_score: SignalScore | None = None
        self.drift_status: DriftStatus | None = None
        self.autopilot_enabled: bool = False
        self.autopilot_braked: bool = False
        self.autopilot_reason: str = ""
        self.autopilot_consecutive_losses: int = 0
        self.autopilot_switch_progress: AutoPilotSwitchProgress | None = None
        self.chartist_thought: ChartistThoughtUpdated | None = None
        self.active_group_id: str = "impulso_rapido"
        self.context_generation: int = 0
        self.active_position: TradeRecord | None = None
        self._open_positions: dict[str, TradeRecord] = {}
        self._planned_levels: dict[tuple[str, Side], tuple[float, float]] = {}
        self.ghost_mode: bool = False
        self.capture_region: CaptureRegion | None = None
        self.last_capture_ms: float = 0.0
        self.last_capture_path: str = ""

        self._candles: dict[tuple[str, str], deque[Candle]] = {}
        self._markers: dict[tuple[str, str], deque[tuple[int, float, Side]]] = {}
        self.watchlist_prices: dict[str, float] = {}
        self.watchlist_stages: dict[str, tuple[SignalStage, Side | None]] = {}
        self.alerts: deque[AlertEntry] = deque(maxlen=40)

    def load_history(self, symbol: str, timeframe: str, candles: list[Candle]) -> None:
        key = (symbol.upper(), timeframe)
        buf: deque[Candle] = deque(maxlen=self._max_candles)
        for c in candles[-self._max_candles :]:
            buf.append(c)
        self._candles[key] = buf
        if buf:
            self.watchlist_prices[symbol.upper()] = buf[-1].close
        if key == (self.active_symbol, self.active_timeframe):
            self.candles_changed.emit()
            self.state_changed.emit()

    def active_context_key(self) -> tuple[str, str, str, int]:
        """Clave inmutable del contexto visual activo (símbolo, temporalidad, grupo, generación)."""
        return (
            self.active_symbol,
            self.active_timeframe,
            self.active_group_id,
            self.context_generation,
        )

    def bump_context_generation(self) -> int:
        self.context_generation += 1
        return self.context_generation

    def set_active_group(self, group_id: str) -> int:
        """Cambia la estrategia activa, invalida contexto rezagado e incrementa la generación."""
        if group_id != self.active_group_id or (
            self.strategy_context is not None and self.strategy_context.group_id != group_id
        ):
            self.active_group_id = group_id
            self.strategy_context = None
            self.autopilot_switch_progress = None
            self.context_generation += 1
        return self.context_generation

    def set_active(self, symbol: str, timeframe: str) -> None:
        new_sym = symbol.upper()
        if new_sym != self.active_symbol or timeframe != self.active_timeframe:
            self.strategy_context = None
            self.signal = None
            self.last_signal_score = None
            self.autopilot_switch_progress = None
            self.context_generation += 1
        self.active_symbol = new_sym
        self.active_timeframe = timeframe
        self.active_position = self._open_positions.get(self.active_symbol)
        self.candles_changed.emit()
        self.state_changed.emit()

    def set_planned_levels(self, symbol: str, side: Side, stop_loss: float, take_profit: float) -> None:
        self._planned_levels[(symbol.upper(), side)] = (stop_loss, take_profit)
        if symbol.upper() == self.active_symbol:
            self.candles_changed.emit()
            self.state_changed.emit()

    def planned_levels_for(self, symbol: str, side: Side) -> tuple[float, float] | None:
        return self._planned_levels.get((symbol.upper(), side))

    def clear_planned_levels(self, symbol: str | None = None, side: Side | None = None) -> None:
        if symbol is None:
            self._planned_levels.clear()
        elif side is not None:
            self._planned_levels.pop((symbol.upper(), side), None)
        else:
            sym = symbol.upper()
            for key in [k for k in self._planned_levels if k[0] == sym]:
                self._planned_levels.pop(key, None)

    def active_levels_info(self) -> tuple[float | None, float | None, float | None, bool]:
        """Devuelve (entry, sl, tp, is_open_position) priorizando posición abierta y validando lado."""
        pos = self._open_positions.get(self.active_symbol)
        if pos is not None:
            return pos.entry_price, pos.stop_loss, pos.take_profit, True

        sig = self.signal
        live_p = self.watchlist_prices.get(
            self.active_symbol, sig.price if sig is not None else 0.0
        )
        has_active_sig = (
            sig is not None
            and sig.stage in {SignalStage.PREPARING, SignalStage.CONFIRMED}
            and sig.side is not None
        )

        # Limpiar niveles pre-operación caducados si el precio ya los atravesó
        if live_p > 0.0:
            for check_side in (Side.BUY, Side.SELL):
                cand = self._planned_levels.get((self.active_symbol, check_side))
                if cand is not None and not validate_sl_tp(check_side, live_p, cand[0], cand[1]).valid:
                    self._planned_levels.pop((self.active_symbol, check_side), None)

        if has_active_sig:
            assert sig is not None and sig.side is not None
            # Con señal activa, SOLO usar planned_levels si coinciden con el mismo lado y siguen vigentes
            # (y si Auto está encendido, priorizar los niveles dinámicos frescos de la señal)
            if not self.autopilot_enabled:
                planned = self._planned_levels.get((self.active_symbol, sig.side))
                if planned is not None and live_p > 0.0:
                    return live_p, planned[0], planned[1], False
            sl = sig.indicators.get("stop_suggest")
            tp = sig.indicators.get("target_suggest")
            return sig.price, sl, tp, False

        # Sin señal activa: mostrar planned_levels manuales vigentes si existen
        for check_side in (Side.BUY, Side.SELL):
            planned = self._planned_levels.get((self.active_symbol, check_side))
            if planned is not None and live_p > 0.0:
                return live_p, planned[0], planned[1], False

        return None, None, None, False

    def active_price_levels(self) -> tuple[float | None, float | None, float | None]:
        """Devuelve (entry, stop_loss, take_profit) de posición abierta o señal activa."""
        entry, sl, tp, _is_pos = self.active_levels_info()
        return entry, sl, tp

    def open_positions(self) -> list[TradeRecord]:
        """Devuelve todas las operaciones actualmente abiertas en memoria."""
        return list(self._open_positions.values())

    def floating_metrics_for(self, pos: TradeRecord) -> tuple[float, float, float, int]:
        """Calcula (live_price, pct_change, r_multiple, progress_0_100) para un trade abierto."""
        current = self.watchlist_prices.get(pos.symbol.upper(), pos.entry_price)
        if pos.entry_price <= 0:
            return current, 0.0, 0.0, 50
        direction = 1.0 if pos.side is Side.BUY else -1.0
        diff = (current - pos.entry_price) * direction
        pct = (diff / pos.entry_price) * 100.0
        risk = abs(pos.entry_price - pos.stop_loss)
        r_mult = (diff / risk) if risk > 0 else 0.0
        total_span = abs(pos.take_profit - pos.stop_loss)
        if total_span > 0:
            raw_prog = ((current - pos.stop_loss) / (pos.take_profit - pos.stop_loss)) * 100.0
            progress = max(0, min(100, int(round(raw_prog))))
        else:
            progress = 50
        return current, pct, r_mult, progress

    def floating_position_metrics(self) -> tuple[float, float, int] | None:
        """Calcula (pct_change, r_multiple, progress_0_100) en vivo para la posición abierta."""
        pos = self._open_positions.get(self.active_symbol)
        if pos is None or pos.entry_price <= 0:
            return None
        _cur, pct, r_mult, progress = self.floating_metrics_for(pos)
        return pct, r_mult, progress

    def set_ghost_mode(self, enabled: bool) -> None:
        if self.ghost_mode != enabled:
            self.ghost_mode = enabled
            self.ghost_mode_changed.emit(enabled)
            self.state_changed.emit()

    def set_capture_region(self, region: CaptureRegion) -> None:
        self.capture_region = region
        self.region_changed.emit(region)
        self.status_message.emit(
            f"Región seleccionada: {region.width}x{region.height} en ({region.left}, {region.top})"
        )
        self.state_changed.emit()

    def record_capture(self, path_str: str, elapsed_ms: float) -> None:
        self.last_capture_path = path_str
        self.last_capture_ms = elapsed_ms
        self.status_message.emit(f"Captura guardada ({elapsed_ms:.1f} ms): {path_str}")
        self.state_changed.emit()

    def active_candles(self) -> list[Candle]:
        buf = self._candles.get((self.active_symbol, self.active_timeframe))
        return list(buf) if buf else []

    def active_emas(self) -> tuple[list[float | None], list[float | None]]:
        candles = self.active_candles()
        ema_f = IncrementalEMA(self._ema_fast_period)
        ema_s = IncrementalEMA(self._ema_slow_period)
        fast_vals: list[float | None] = []
        slow_vals: list[float | None] = []
        for c in candles:
            fast_vals.append(ema_f.update(c.close))
            slow_vals.append(ema_s.update(c.close))
        return fast_vals, slow_vals

    def active_overlay_series(
        self,
        overlay_keys: set[str],
    ) -> dict[str, list[float | None]]:
        """Calcula únicamente las series requeridas por los overlays del grupo activo."""
        candles = self.active_candles()
        if not candles or not overlay_keys:
            return {}
        out: dict[str, list[float | None]] = {}
        if "ema_20" in overlay_keys:
            ema_f = IncrementalEMA(self._ema_fast_period)
            out["ema_20"] = [ema_f.update(c.close) for c in candles]
        if "ema_50" in overlay_keys:
            ema_s = IncrementalEMA(self._ema_slow_period)
            out["ema_50"] = [ema_s.update(c.close) for c in candles]
        if "sma_50" in overlay_keys:
            s50 = RollingMean(50)
            out["sma_50"] = [s50.update(c.close) for c in candles]
        if "sma_200" in overlay_keys:
            s200 = RollingMean(200)
            out["sma_200"] = [s200.update(c.close) for c in candles]
        if overlay_keys & {"bb_upper", "bb_mid", "bb_lower", "bollinger"}:
            bb = IncrementalBollinger(20, 2.0)
            u_vals: list[float | None] = []
            m_vals: list[float | None] = []
            l_vals: list[float | None] = []
            for c in candles:
                res = bb.update(c.close)
                if res is None:
                    m_vals.append(None)
                    u_vals.append(None)
                    l_vals.append(None)
                else:
                    m_vals.append(res[0])
                    u_vals.append(res[1])
                    l_vals.append(res[2])
            if "bb_upper" in overlay_keys or "bollinger" in overlay_keys:
                out["bb_upper"] = u_vals
            if "bb_mid" in overlay_keys or "bollinger" in overlay_keys:
                out["bb_mid"] = m_vals
            if "bb_lower" in overlay_keys or "bollinger" in overlay_keys:
                out["bb_lower"] = l_vals
        if overlay_keys & {"kc_upper", "kc_lower", "keltner"}:
            kc = IncrementalKeltner(20, 14, 1.5)
            ku_vals: list[float | None] = []
            kl_vals: list[float | None] = []
            for c in candles:
                res = kc.update(c.high, c.low, c.close)
                if res is None:
                    ku_vals.append(None)
                    kl_vals.append(None)
                else:
                    ku_vals.append(res[1])
                    kl_vals.append(res[2])
            out["kc_upper"] = ku_vals
            out["kc_lower"] = kl_vals
        if "vwap" in overlay_keys:
            vw = IncrementalVWAP()
            out["vwap"] = [
                vw.update(c.open_time_ms, c.high, c.low, c.close, c.volume)
                for c in candles
            ]
        return out

    def active_markers(self) -> list[ChartMarker]:
        candles = self.active_candles()
        raw = self._markers.get((self.active_symbol, self.active_timeframe))
        if not candles or not raw:
            return []
        index_by_close = {c.close_time_ms: idx for idx, c in enumerate(candles)}
        markers: list[ChartMarker] = []
        for ts_ms, price, side in raw:
            idx = index_by_close.get(ts_ms)
            if idx is not None:
                markers.append(ChartMarker(index=idx, price=price, side=side))
        return markers

    def countdown_text(self, now_local_ms: int | None = None) -> str:
        candles = self.active_candles()
        if not candles:
            return "--:--"
        now_ms = (time.time_ns() // 1_000_000) if now_local_ms is None else now_local_ms
        rem_ms = candle_countdown_ms(
            close_time_ms=candles[-1].close_time_ms,
            now_local_ms=now_ms,
            clock_offset_ms=self.latency.clock_offset_ms,
        )
        total_s = rem_ms // 1000
        hours, rem_s = divmod(total_s, 3600)
        mins, secs = divmod(rem_s, 60)
        if hours > 0:
            return f"{hours:02d}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"

    def _add_alert(
        self,
        symbol: str,
        timeframe: str,
        label: str,
        detail: str,
        stage: SignalStage,
        side: Side | None,
    ) -> None:
        entry = AlertEntry(
            time_str=datetime.now().strftime("%H:%M:%S"),
            symbol=symbol,
            timeframe=timeframe,
            label=label,
            detail=detail,
            stage=stage,
            side=side,
        )
        self.alerts.appendleft(entry)
        self.alert_added.emit(entry)

    def on_event(self, event: object, *, generation: int | None = None) -> None:
        if isinstance(event, FeedStatusChanged):
            self.feed_status = event.status
            self.feed_detail = event.detail
            self.state_changed.emit()
            return

        if isinstance(event, LatencyUpdated):
            self.latency = event.snapshot
            self.state_changed.emit()
            return

        if isinstance(event, PositionPriceTick):
            self.watchlist_prices[event.symbol.upper()] = event.price
            self.state_changed.emit()
            return

        if isinstance(event, CandleUpdated):
            c = event.candle
            key = (c.symbol.upper(), c.timeframe)
            buf = self._candles.setdefault(key, deque(maxlen=self._max_candles))
            if buf and buf[-1].open_time_ms == c.open_time_ms:
                buf[-1] = c
            elif not buf or c.open_time_ms > buf[-1].open_time_ms:
                buf.append(c)
            self.watchlist_prices[c.symbol.upper()] = c.close
            if key == (self.active_symbol, self.active_timeframe):
                self.candles_changed.emit()
            self.state_changed.emit()
            return

        if isinstance(event, StrategyContextUpdated):
            if generation is not None and generation < self.context_generation:
                return
            if (
                event.symbol.upper() == self.active_symbol
                and event.timeframe == self.active_timeframe
                and event.group_id == self.active_group_id
            ):
                prev_ctx = self.strategy_context
                self.strategy_context = event
                if event.is_candle_closed or prev_ctx is None or prev_ctx.overlays != event.overlays:
                    self.candles_changed.emit()
                self.state_changed.emit()
            return

        if isinstance(event, SignalEvaluated):
            sig = event.signal
            self.watchlist_stages[sig.symbol.upper()] = (sig.stage, sig.side)
            if sig.symbol.upper() == self.active_symbol and sig.timeframe == self.active_timeframe:
                self.signal = sig
            self.state_changed.emit()
            return

        if isinstance(event, SignalPreparing):
            sig = event.signal
            self.watchlist_stages[sig.symbol.upper()] = (sig.stage, sig.side)
            if sig.symbol.upper() == self.active_symbol and sig.timeframe == self.active_timeframe:
                self.signal = sig
            side_txt = "COMPRA" if sig.side is Side.BUY else "VENTA"
            self._add_alert(
                sig.symbol,
                sig.timeframe,
                f"PREPARANDO {side_txt}",
                f"{sig.confluences}/{sig.max_confluences} · {sig.reason}",
                SignalStage.PREPARING,
                sig.side,
            )
            self.state_changed.emit()
            return

        if isinstance(event, SignalConfirmed):
            sig = event.signal
            self.watchlist_stages[sig.symbol.upper()] = (sig.stage, sig.side)
            key = (sig.symbol.upper(), sig.timeframe)
            if sig.side is not None:
                m_buf = self._markers.setdefault(key, deque(maxlen=50))
                m_buf.append((sig.timestamp_ms, sig.price, sig.side))
            if key == (self.active_symbol, self.active_timeframe):
                self.signal = sig
                self.candles_changed.emit()
            side_txt = "COMPRA" if sig.side is Side.BUY else "VENTA"
            self._add_alert(
                sig.symbol,
                sig.timeframe,
                f"CONFIRMADA {side_txt}",
                f"{sig.confluences}/{sig.max_confluences} @ {sig.price:,.2f}",
                SignalStage.CONFIRMED,
                sig.side,
            )
            self.state_changed.emit()
            return

        if isinstance(event, SignalCleared):
            if event.symbol.upper() == self.active_symbol and event.timeframe == self.active_timeframe:
                self.signal = None
            self.watchlist_stages[event.symbol.upper()] = (SignalStage.NEUTRAL, None)
            self._add_alert(
                event.symbol,
                event.timeframe,
                "NEUTRAL",
                "Preparación disuelta",
                SignalStage.NEUTRAL,
                None,
            )
            self.candles_changed.emit()
            self.state_changed.emit()
            return

        if isinstance(event, TradeRecorded):
            if normalize_origin(event.trade.origin) in ("gym", "self_study", "backtest"):
                return
            sym = event.trade.symbol.upper()
            self._planned_levels.pop((sym, event.trade.side), None)
            if event.trade.closed_at is None:
                self._open_positions[sym] = event.trade
            if sym == self.active_symbol:
                self.active_position = self._open_positions.get(sym)
                self.candles_changed.emit()
                self.state_changed.emit()
            return

        if isinstance(event, TradeLevelsUpdated):
            if normalize_origin(event.trade.origin) in ("gym", "self_study", "backtest"):
                return
            sym = event.trade.symbol.upper()
            if event.trade.closed_at is None:
                self._open_positions[sym] = event.trade
            if sym == self.active_symbol:
                self.active_position = self._open_positions.get(sym)
                self.candles_changed.emit()
                self.state_changed.emit()
            return

        if isinstance(event, TradeClosed):
            if normalize_origin(event.trade.origin) in ("gym", "self_study", "backtest"):
                return
            sym = event.trade.symbol.upper()
            existing = self._open_positions.get(sym)
            if existing is not None and existing.trade_id == event.trade.trade_id:
                self._open_positions.pop(sym, None)
            if sym == self.active_symbol:
                self.active_position = self._open_positions.get(sym)
                self.candles_changed.emit()
                self.state_changed.emit()
            return

        if isinstance(event, SignalScoredEvent):
            if (
                event.symbol.upper() == self.active_symbol
                and event.timeframe == self.active_timeframe
                and isinstance(event.score, SignalScore)
            ):
                self.last_signal_score = event.score
                self.state_changed.emit()
            return

        if isinstance(event, DriftStatusUpdated):
            if (
                event.symbol.upper() == self.active_symbol
                and event.timeframe == self.active_timeframe
                and isinstance(event.drift, DriftStatus)
            ):
                self.drift_status = event.drift
                if event.drift.state == "DRIFT_DETECTED":
                    self._add_alert(
                        event.symbol,
                        event.timeframe,
                        "DRIFT DETECTADO",
                        event.drift.reason,
                        SignalStage.NEUTRAL,
                        None,
                    )
                self.state_changed.emit()
            return

        if isinstance(event, AutoPilotStateChanged):
            self.autopilot_enabled = event.enabled
            self.autopilot_braked = event.braked
            self.autopilot_reason = event.reason
            self.autopilot_consecutive_losses = event.consecutive_losses
            if not event.enabled or event.braked:
                self.autopilot_switch_progress = None
            if event.braked:
                self._add_alert(
                    self.active_symbol,
                    self.active_timeframe,
                    "AUTO FRENADO",
                    event.reason,
                    SignalStage.NEUTRAL,
                    None,
                )
            self.state_changed.emit()
            return

        if isinstance(event, AutoPilotSwitchProgress):
            if event.symbol.upper() == self.active_symbol and event.timeframe == self.active_timeframe:
                self.autopilot_switch_progress = event if event.target_group_id else None
                self.state_changed.emit()
            return

        if isinstance(event, AutoPilotGroupSwitched):
            self.autopilot_switch_progress = None
            display_name = event.new_group_name or event.new_group_id
            self._add_alert(
                event.symbol,
                event.timeframe,
                f"AUTO CAMBIO · {display_name}",
                event.reason,
                SignalStage.PREPARING,
                None,
            )
            self.status_message.emit(f"AUTO CAMBIO · {display_name} — {event.reason}")
            self.state_changed.emit()
            return

        if isinstance(event, AutoPilotAssetSwitched):
            self.autopilot_switch_progress = None
            self._add_alert(
                event.new_symbol,
                event.timeframe,
                f"AUTO PAR · {event.previous_symbol} → {event.new_symbol}",
                event.reason,
                SignalStage.PREPARING,
                None,
            )
            self.status_message.emit(
                f"AUTO PAR · {event.previous_symbol} → {event.new_symbol} — {event.reason}"
            )
            self.state_changed.emit()
            return

        if isinstance(event, AutoPilotSignalSkipped):
            cat = getattr(event, "category", "cap")
            if cat == "friction":
                lbl = "AUTO FRICCIÓN"
            elif cat == "correlation":
                lbl = "AUTO CORRELACIÓN"
            elif cat == "cooldown":
                lbl = "AUTO COOLDOWN"
            elif cat == "mtf":
                lbl = "AUTO MTF"
            elif cat == "broker":
                lbl = "AUTO BROKER"
            else:
                lbl = f"AUTO CUPO ({event.open_count}/{event.max_open})"
            self._add_alert(
                event.symbol,
                event.timeframe,
                lbl,
                event.reason,
                SignalStage.NEUTRAL,
                None,
            )
            self.state_changed.emit()
            return

        if isinstance(event, ChartistThoughtUpdated):
            if (
                event.symbol.upper() == self.active_symbol
                and event.timeframe == self.active_timeframe
            ):
                self.chartist_thought = event
                self.state_changed.emit()
            return

        if isinstance(event, ChartistNotice):
            stage = (
                SignalStage.CONFIRMED
                if event.kind in ("promoted", "executed", "advisory")
                else (SignalStage.PREPARING if event.kind == "shadow" else SignalStage.NEUTRAL)
            )
            self._add_alert(
                event.symbol,
                event.timeframe,
                f"[Auxiliar Chartista] {event.pattern_id}",
                event.message,
                stage,
                event.side,
            )
            if event.kind in ("promoted", "demoted", "executed", "advisory"):
                self.status_message.emit(event.message)
            self.state_changed.emit()
            return

        if isinstance(event, ShadowTradeResolved):
            sh = event.shadow_trade
            sym_s = getattr(sh, "symbol", self.active_symbol)
            tf_s = getattr(sh, "timeframe", self.active_timeframe)
            hit_s = getattr(sh, "hit_level", "")
            r_s = getattr(sh, "r_multiple", 0.0) or 0.0
            self._add_alert(
                str(sym_s),
                str(tf_s),
                f"SOMBRA RESUELTA ({hit_s})",
                f"Señal filtrada habría terminado en {r_s:+.2f}R.",
                SignalStage.NEUTRAL,
                None,
            )
            self.state_changed.emit()
