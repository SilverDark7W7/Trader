"""Ejecutor de Auto-Estudio en subproceso spawn aislado (0% contención GIL, solo lectura SQLite)."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sqlite3
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from trader.domain.backtest.models import BacktestConfig
from trader.domain.engine.rules import EngineParams
from trader.domain.models import Candle, MarketType
from trader.domain.strategies.playbooks import CORE_GROUP_IDS
from trader.domain.study.walk_forward import (
    DEFAULT_STUDY_VARIANTS,
    StudyVariant,
    WalkForwardEvaluator,
    WalkForwardReport,
)


def _lower_process_priority() -> None:
    """Reduce la prioridad de CPU del subproceso para no competir con Qt ni con el feed live."""
    try:
        if os.name == "posix":
            os.nice(10)
        elif sys.platform == "win32":  # pragma: no cover - solo Windows
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            below_normal = 0x00004000
            ctypes.windll.kernel32.SetPriorityClass(handle, below_normal)
    except Exception:
        pass


def _load_candles_readonly(
    db_path_str: str,
    symbol: str,
    timeframe: str,
    max_candles: int,
) -> list[Candle]:
    """Lee únicamente velas ya cacheadas en SQLite en modo solo lectura (0 llamadas de red)."""
    path = Path(db_path_str)
    if not path.exists():
        return []
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        if max_candles > 0:
            rows = list(
                reversed(
                    conn.execute(
                        """
                        SELECT market, symbol, timeframe, open_time_ms, close_time_ms,
                               open, high, low, close, volume, is_closed
                        FROM candles
                        WHERE symbol = ? AND timeframe = ? AND is_closed = 1
                        ORDER BY open_time_ms DESC
                        LIMIT ?
                        """,
                        (symbol.upper(), timeframe, int(max_candles)),
                    ).fetchall()
                )
            )
        else:
            rows = conn.execute(
                """
                SELECT market, symbol, timeframe, open_time_ms, close_time_ms,
                       open, high, low, close, volume, is_closed
                FROM candles
                WHERE symbol = ? AND timeframe = ? AND is_closed = 1
                ORDER BY open_time_ms ASC
                """,
                (symbol.upper(), timeframe),
            ).fetchall()
    finally:
        conn.close()

    return [
        Candle(
            market=MarketType(str(r[0])),
            symbol=str(r[1]),
            timeframe=str(r[2]),
            open_time_ms=int(r[3]),
            close_time_ms=int(r[4]),
            open=float(r[5]),
            high=float(r[6]),
            low=float(r[7]),
            close=float(r[8]),
            volume=float(r[9]),
            is_closed=bool(r[10]),
        )
        for r in rows
    ]


def _study_subprocess_entry(
    out_queue: Any,
    db_path_str: str,
    symbol: str,
    timeframe: str,
    market_value: str | None,
    group_ids: tuple[str, ...],
    engine_params: EngineParams,
    backtest_config: BacktestConfig,
    variants: tuple[StudyVariant, ...],
    max_candles: int,
    min_study_trades: int,
    min_oos_trades: int,
    broker_profile: str = "crypto_futures",
) -> None:
    """Punto de entrada picklable del subproceso spawn (cero Qt, cero red, solo lectura SQLite)."""
    _lower_process_priority()
    try:
        out_queue.put(("progress", 2, f"Leyendo caché local de {symbol} {timeframe}..."))
        candles = _load_candles_readonly(db_path_str, symbol, timeframe, max_candles)
        if not candles:
            out_queue.put(
                (
                    "error",
                    f"No hay velas cacheadas en SQLite para {symbol} {timeframe}. "
                    "Abre el par primero o ejecuta 'uv run trader study --sync'.",
                )
            )
            return

        def _emit_progress(pct: int, msg: str) -> None:
            out_queue.put(("progress", max(2, min(99, pct)), msg))

        evaluator = WalkForwardEvaluator()
        report = evaluator.evaluate(
            candles,
            market=MarketType(market_value) if market_value else None,
            group_ids=group_ids,
            engine_params=engine_params,
            backtest_config=backtest_config,
            variants=variants,
            min_study_trades=min_study_trades,
            min_oos_trades=min_oos_trades,
            broker_profile=broker_profile,
            on_progress=_emit_progress,
        )
        out_queue.put(("done", report))
    except BaseException as exc:  # pragma: no cover - protección subproceso
        out_queue.put(("error", str(exc)))


class SpawnStudyHandle:
    """Manejador no bloqueante de un subproceso spawn de Auto-Estudio (poll + cancel)."""

    def __init__(self, process: Any, out_queue: Any) -> None:
        self._process = process
        self._queue = out_queue
        self._finished = False

    @property
    def is_running(self) -> bool:
        return (not self._finished) and bool(self._process.is_alive())

    def poll(self) -> list[tuple[str, Any]]:
        """Drena mensajes pendientes sin bloquear el hilo Qt."""
        messages: list[tuple[str, Any]] = []
        while True:
            try:
                msg = self._queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            messages.append(msg)
            if msg and msg[0] in ("done", "error"):
                self._finished = True
                self.cleanup()
        if not self._finished and not self._process.is_alive():
            self._finished = True
            self.cleanup()
        return messages

    def cancel(self) -> None:
        """Cancela limpiamente el subproceso de estudio sin afectar el proceso principal."""
        self._finished = True
        try:
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2.0)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(timeout=1.0)
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        try:
            if self._process.exitcode is not None or not self._process.is_alive():
                self._process.join(timeout=0.5)
        except Exception:
            pass
        try:
            self._queue.close()
        except Exception:
            pass


class SpawnStudyRunner:
    """Lanza el Auto-Estudio en un subproceso `spawn` aislado (Linux y Windows)."""

    def start(
        self,
        *,
        db_path: Path,
        symbol: str,
        timeframe: str,
        market: MarketType | None = None,
        group_ids: Sequence[str] = CORE_GROUP_IDS,
        engine_params: EngineParams | None = None,
        backtest_config: BacktestConfig | None = None,
        variants: Sequence[StudyVariant] = DEFAULT_STUDY_VARIANTS,
        max_candles: int = 8000,
        min_study_trades: int = 25,
        min_oos_trades: int = 8,
        broker_profile: str = "crypto_futures",
    ) -> SpawnStudyHandle:
        ctx = mp.get_context("spawn")
        out_q = ctx.Queue()
        proc = ctx.Process(
            target=_study_subprocess_entry,
            name=f"trader-study-{symbol.upper()}-{timeframe}",
            args=(
                out_q,
                str(db_path),
                symbol.upper(),
                timeframe,
                market.value if market is not None else None,
                tuple(group_ids),
                engine_params or EngineParams(),
                backtest_config or BacktestConfig(),
                tuple(variants),
                int(max_candles),
                int(min_study_trades),
                int(min_oos_trades),
                str(broker_profile),
            ),
            daemon=True,
        )
        proc.start()
        return SpawnStudyHandle(proc, out_q)

    def run_sync(
        self,
        *,
        db_path: Path,
        symbol: str,
        timeframe: str,
        market: MarketType | None = None,
        group_ids: Sequence[str] = CORE_GROUP_IDS,
        engine_params: EngineParams | None = None,
        backtest_config: BacktestConfig | None = None,
        variants: Sequence[StudyVariant] = DEFAULT_STUDY_VARIANTS,
        max_candles: int = 8000,
        min_study_trades: int = 25,
        min_oos_trades: int = 8,
        broker_profile: str = "crypto_futures",
        on_progress: Callable[[int, str], None] | None = None,
        timeout_s: float = 180.0,
    ) -> WalkForwardReport:
        handle = self.start(
            db_path=db_path,
            symbol=symbol,
            timeframe=timeframe,
            market=market,
            group_ids=group_ids,
            engine_params=engine_params,
            backtest_config=backtest_config,
            variants=variants,
            max_candles=max_candles,
            min_study_trades=min_study_trades,
            min_oos_trades=min_oos_trades,
            broker_profile=broker_profile,
        )
        import time

        deadline = time.monotonic() + timeout_s
        try:
            while time.monotonic() < deadline:
                for msg in handle.poll():
                    kind = msg[0]
                    if kind == "progress" and on_progress is not None:
                        on_progress(int(msg[1]), str(msg[2]))
                    elif kind == "done":
                        return msg[1]
                    elif kind == "error":
                        raise RuntimeError(str(msg[1]))
                if not handle.is_running:
                    break
                time.sleep(0.05)
            raise TimeoutError("El subproceso de Auto-Estudio agotó el tiempo máximo.")
        finally:
            handle.cancel()
