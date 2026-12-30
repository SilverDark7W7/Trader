"""Caso de uso: Modo Gimnasio (Replay interactivo vela por vela sin look-ahead)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from trader.application.journal_service import JournalService
from trader.domain.engine.rules import EngineParams
from trader.domain.events import (
    SignalConfirmed,
    SignalEvaluated,
    SignalPreparing,
    StrategyContextUpdated,
)
from trader.domain.journal.levels import HitLevel, check_sl_tp_hit, compute_sl_from_atr, compute_tp_from_rr
from trader.domain.models import Candle, MarketType, Side, SignalSnapshot, SignalStage, TradeRecord
from trader.domain.strategies.composer import StrategyComposer
from trader.ports.storage import StorageRepository


@dataclass(frozen=True, slots=True)
class GymPassNote:
    timestamp_ms: int
    price: float
    reason: str


@dataclass(frozen=True, slots=True)
class GymStepResult:
    candle: Candle | None
    signal: SignalSnapshot | None
    context: StrategyContextUpdated | None
    closed_trade: TradeRecord | None
    hit_level: str | None
    remaining_bars: int
    finished: bool


@dataclass(frozen=True, slots=True)
class GymSessionSummary:
    symbol: str
    timeframe: str
    group_id: str
    total_trades: int
    wins: int
    losses: int
    total_r: float
    avg_r: float
    passes_count: int
    avg_mae_r: float
    avg_mfe_r: float


class GymService:
    """Ejecuta práctica vela por vela sobre velas cacheadas con origin='gym' estricto."""

    def __init__(
        self,
        repo: StorageRepository,
        journal: JournalService,
        engine_params: EngineParams | None = None,
    ) -> None:
        self._repo = repo
        self._journal = journal
        self._params = engine_params or EngineParams()

        self._symbol: str = ""
        self._timeframe: str = ""
        self._group_id: str = "impulso_rapido"
        self._market: MarketType = MarketType.CRYPTO
        self._all_candles: list[Candle] = []
        self._cursor: int = 0
        self._composer: StrategyComposer | None = None
        self._last_signal: SignalSnapshot | None = None
        self._last_context: StrategyContextUpdated | None = None

        self._open_trade: TradeRecord | None = None
        self._worst_price: float = 0.0
        self._best_price: float = 0.0
        self._session_trades: list[TradeRecord] = []
        self._passes: list[GymPassNote] = []

    @property
    def active(self) -> bool:
        return bool(self._all_candles) and self._composer is not None

    @property
    def open_trade(self) -> TradeRecord | None:
        return self._open_trade

    @property
    def last_signal(self) -> SignalSnapshot | None:
        return self._last_signal

    @property
    def last_context(self) -> StrategyContextUpdated | None:
        return self._last_context

    @property
    def remaining_bars(self) -> int:
        return max(0, len(self._all_candles) - self._cursor)

    def visible_candles(self, max_bars: int = 220) -> list[Candle]:
        """Devuelve estrictamente las velas reveladas hasta el cursor (velas futuras ocultas)."""
        start = max(0, self._cursor - max_bars)
        return list(self._all_candles[start : self._cursor])

    def current_candle(self) -> Candle | None:
        if 0 < self._cursor <= len(self._all_candles):
            return self._all_candles[self._cursor - 1]
        return None

    def reset_session(self) -> None:
        """Reinicia por completo la sesión en memoria del Modo Gimnasio."""
        self._symbol = ""
        self._timeframe = ""
        self._all_candles = []
        self._cursor = 0
        self._composer = None
        self._last_signal = None
        self._last_context = None
        self._open_trade = None
        self._worst_price = 0.0
        self._best_price = 0.0
        self._session_trades = []
        self._passes = []

    def start_session(
        self,
        *,
        symbol: str,
        timeframe: str,
        group_id: str = "impulso_rapido",
        warmup_bars: int = 60,
        candles: Sequence[Candle] | None = None,
    ) -> int:
        """Inicia una sesión limpia de práctica ocultando todas las velas posteriores al warmup."""
        raw = (
            list(candles)
            if candles is not None
            else self._repo.load_candles(symbol.upper(), timeframe)
        )
        closed = sorted((c for c in raw if c.is_closed), key=lambda c: c.open_time_ms)
        if len(closed) < 25:
            raise ValueError(
                f"Se necesitan al menos 25 velas cerradas en caché para {symbol.upper()} {timeframe} "
                f"(disponibles: {len(closed)})."
            )

        self._symbol = closed[0].symbol.upper()
        self._timeframe = closed[0].timeframe
        self._market = closed[0].market
        self._group_id = group_id
        self._all_candles = closed
        self._open_trade = None
        self._worst_price = 0.0
        self._best_price = 0.0
        self._session_trades = []
        self._passes = []
        self._last_signal = None
        self._last_context = None

        warm = min(max(20, int(warmup_bars)), max(20, len(closed) - 10))
        self._composer = StrategyComposer(
            symbol=self._symbol,
            timeframe=self._timeframe,
            group_id=self._group_id,
            engine_params=self._params,
            history_capacity=max(500, warm + 100),
        )
        self._composer.warmup(closed[:warm])
        self._cursor = warm
        # Evaluar última vela del warmup para mostrar estado inicial del mentor
        if warm > 0:
            self._process_events(self._composer.on_candle(closed[warm - 1]))
        return len(closed) - self._cursor

    def _process_events(self, events: Sequence[object]) -> None:
        for ev in events:
            if isinstance(ev, StrategyContextUpdated):
                self._last_context = ev
            elif isinstance(ev, (SignalConfirmed, SignalPreparing, SignalEvaluated)):
                self._last_signal = ev.signal

    def set_active_group(self, group_id: str) -> None:
        """Cambia la estrategia activa al instante re-evaluando SOLO las velas ya reveladas (0 look-ahead)."""
        if not group_id or group_id == self._group_id:
            return
        self._group_id = group_id
        if not self.active or self._cursor <= 0:
            return
        revealed = self._all_candles[: self._cursor]
        self._composer = StrategyComposer(
            symbol=self._symbol,
            timeframe=self._timeframe,
            group_id=self._group_id,
            engine_params=self._params,
            history_capacity=max(500, len(revealed) + 100),
        )
        self._last_signal = None
        self._last_context = None
        if len(revealed) > 1:
            self._composer.warmup(revealed[:-1])
        self._process_events(self._composer.on_candle(revealed[-1]))

    def step_one(self) -> GymStepResult:
        """Avanza exactamente 1 vela cerrada, evalúa SL/TP (MAE/MFE) y actualiza señal."""
        if not self.active or self._cursor >= len(self._all_candles):
            return GymStepResult(
                candle=self.current_candle(),
                signal=self._last_signal,
                context=self._last_context,
                closed_trade=None,
                hit_level=None,
                remaining_bars=0,
                finished=True,
            )

        candle = self._all_candles[self._cursor]
        self._cursor += 1

        closed_trade: TradeRecord | None = None
        hit_level: str | None = None

        # 1. Actualizar MAE/MFE y comprobar toque SL/TP en la vela revelada
        if self._open_trade is not None:
            t = self._open_trade
            if t.side is Side.BUY:
                self._worst_price = min(self._worst_price, candle.low)
                self._best_price = max(self._best_price, candle.high)
            else:
                self._worst_price = max(self._worst_price, candle.high)
                self._best_price = min(self._best_price, candle.low)

            hit = check_sl_tp_hit(
                side=t.side,
                stop_loss=t.stop_loss,
                take_profit=t.take_profit,
                price=candle.close,
                high=candle.high,
                low=candle.low,
            )
            if hit is not None:
                hit_level = hit.value
                exit_p = t.stop_loss if hit is HitLevel.SL else t.take_profit
                closed_at = datetime.fromtimestamp(candle.close_time_ms / 1000.0, tz=UTC)
                closed_trade = self._journal.close_trade(
                    t.trade_id,
                    exit_price=exit_p,
                    closed_at=closed_at,
                    worst_price=self._worst_price,
                    best_price=self._best_price,
                )
                self._session_trades.append(closed_trade)
                self._open_trade = None

        # 2. Evaluar vela cerrada en el mismo StrategyComposer de producción
        assert self._composer is not None
        self._process_events(self._composer.on_candle(candle))

        return GymStepResult(
            candle=candle,
            signal=self._last_signal,
            context=self._last_context,
            closed_trade=closed_trade,
            hit_level=hit_level,
            remaining_bars=self.remaining_bars,
            finished=self._cursor >= len(self._all_candles),
        )

    def skip_to_next_signal(self, *, max_steps: int = 300) -> GymStepResult:
        """Avanza rápido hasta detectar PREPARANDO/CONFIRMADA o cierre de posición."""
        last = GymStepResult(
            candle=self.current_candle(),
            signal=self._last_signal,
            context=self._last_context,
            closed_trade=None,
            hit_level=None,
            remaining_bars=self.remaining_bars,
            finished=self._cursor >= len(self._all_candles),
        )
        for _ in range(max(1, max_steps)):
            if self._cursor >= len(self._all_candles):
                break
            last = self.step_one()
            if last.closed_trade is not None:
                break
            if last.signal is not None and last.signal.stage in (
                SignalStage.PREPARING,
                SignalStage.CONFIRMED,
            ):
                break
            if last.finished:
                break
        return last

    def enter_trade(
        self,
        side: Side,
        *,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        rr_risk: float = 1.0,
        rr_reward: float = 2.0,
        sl_atr_mult: float = 1.5,
    ) -> TradeRecord:
        """Abre una operación de práctica estrictamente con origin='gym'."""
        candle = self.current_candle()
        if candle is None:
            raise RuntimeError("No hay una sesión de Gimnasio activa.")
        if self._open_trade is not None:
            raise RuntimeError("Ya tienes una operación abierta en el Gimnasio; ciérrala primero.")

        entry = candle.close
        ind = dict(self._last_signal.indicators) if self._last_signal is not None else {}
        atr = float(ind.get("atr", 0.0))
        sl = (
            stop_loss
            if stop_loss is not None and stop_loss > 0.0
            else compute_sl_from_atr(side, entry, atr, sl_atr_mult)
        )
        tp = (
            take_profit
            if take_profit is not None and take_profit > 0.0
            else compute_tp_from_rr(side, entry, sl, rr_risk, rr_reward)
        )
        ind.setdefault("original_sl", sl)
        ctx = self._last_context
        opened_at = datetime.fromtimestamp(candle.close_time_ms / 1000.0, tz=UTC)
        trade = self._journal.open_trade(
            market=self._market,
            symbol=self._symbol,
            timeframe=self._timeframe,
            side=side,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            origin="gym",
            opened_at=opened_at,
            indicators_snapshot=ind,
            strategy_group_id=self._group_id,
            regime=ctx.regime if ctx is not None else "",
            mtf_trend=ctx.mtf_direction if ctx is not None else "",
            mtf_aligned=ctx.mtf_aligned if ctx is not None else None,
        )
        self._open_trade = trade
        self._worst_price = entry
        self._best_price = entry
        return trade

    def close_open_trade(self) -> TradeRecord | None:
        """Cierra manualmente la operación abierta en el Gimnasio al precio actual del replay."""
        candle = self.current_candle()
        if self._open_trade is None or candle is None:
            return None
        t = self._open_trade
        closed_at = datetime.fromtimestamp(candle.close_time_ms / 1000.0, tz=UTC)
        closed = self._journal.close_trade(
            t.trade_id,
            exit_price=candle.close,
            closed_at=closed_at,
            worst_price=self._worst_price,
            best_price=self._best_price,
        )
        self._session_trades.append(closed)
        self._open_trade = None
        return closed

    def update_open_trade_levels(
        self,
        *,
        stop_loss: float,
        take_profit: float,
        lock_sl_widening: bool = False,
    ) -> TradeRecord | None:
        """Actualiza SL y TP de la operación abierta en el Gimnasio."""
        if self._open_trade is None:
            return None
        updated, _note = self._journal.update_trade_levels(
            self._open_trade.trade_id,
            stop_loss=stop_loss,
            take_profit=take_profit,
            lock_sl_widening=lock_sl_widening,
        )
        self._open_trade = updated
        return updated

    def pass_signal(self, reason: str) -> GymPassNote:
        """Anota que el usuario decidió dejar pasar una oportunidad y el motivo."""
        candle = self.current_candle()
        note = GymPassNote(
            timestamp_ms=candle.close_time_ms if candle is not None else 0,
            price=candle.close if candle is not None else 0.0,
            reason=reason.strip() or "Sin confluencia suficiente",
        )
        self._passes.append(note)
        return note

    def session_summary(self) -> GymSessionSummary:
        total = len(self._session_trades)
        wins = sum(1 for t in self._session_trades if (t.r_multiple or 0.0) > 0.0)
        losses = sum(1 for t in self._session_trades if (t.r_multiple or 0.0) < 0.0)
        total_r = sum(float(t.r_multiple or 0.0) for t in self._session_trades)
        avg_r = (total_r / total) if total > 0 else 0.0
        maes = [float(t.mae_r) for t in self._session_trades if t.mae_r is not None]
        mfes = [float(t.mfe_r) for t in self._session_trades if t.mfe_r is not None]
        return GymSessionSummary(
            symbol=self._symbol,
            timeframe=self._timeframe,
            group_id=self._group_id,
            total_trades=total,
            wins=wins,
            losses=losses,
            total_r=total_r,
            avg_r=avg_r,
            passes_count=len(self._passes),
            avg_mae_r=(sum(maes) / len(maes)) if maes else 0.0,
            avg_mfe_r=(sum(mfes) / len(mfes)) if mfes else 0.0,
        )
