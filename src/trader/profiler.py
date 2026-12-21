"""Perfilado extremo a extremo de latencia local y estabilidad de memoria."""

from __future__ import annotations

import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import orjson

from trader.adapters.bus.memory import InMemoryEventBus
from trader.adapters.feeds.binance import parse_ws_kline_message
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.domain.engine.rules import EngineParams
from trader.domain.engine.signal_engine import SignalEngine
from trader.domain.events import CandleUpdated
from trader.domain.models import Candle, MarketType, Side, TradeRecord


@dataclass(frozen=True, slots=True)
class ProfileReport:
    iterations: int
    parse_avg_us: float
    engine_avg_us: float
    bus_avg_us: float
    sqlite_write_avg_us: float
    total_local_avg_us: float
    memory_delta_kb: float


def run_end_to_end_profile(
    iterations: int = 5_000,
    params: EngineParams | None = None,
) -> ProfileReport:
    """Mide parseo orjson -> SignalEngine O(1) -> EventBus -> SQLite WAL y delta RAM."""
    engine = SignalEngine("BTCUSDT", "1m", params=params or EngineParams())
    bus = InMemoryEventBus()
    received = 0

    def sink(_evt: object) -> None:
        nonlocal received
        received += 1

    bus.subscribe(CandleUpdated, sink)

    rng = np.random.default_rng(123)
    changes = rng.normal(0.0, 1.2, size=iterations + 200)
    price = 45_000.0
    base_ms = 1_700_000_000_000

    warmup: list[Candle] = []
    for i in range(200):
        nxt = max(1.0, price + float(changes[i]))
        warmup.append(
            Candle(
                market=MarketType.CRYPTO,
                symbol="BTCUSDT",
                timeframe="1m",
                open_time_ms=base_ms + i * 60_000,
                close_time_ms=base_ms + i * 60_000 + 59_999,
                open=price,
                high=max(price, nxt) + 0.5,
                low=min(price, nxt) - 0.5,
                close=nxt,
                volume=10.0,
                is_closed=True,
            )
        )
        price = nxt
    engine.warmup(warmup)

    raw_samples: list[bytes] = []
    for i in range(iterations):
        idx = 200 + i
        nxt = max(1.0, price + float(changes[idx]))
        open_ms = base_ms + idx * 60_000
        raw_samples.append(
            orjson.dumps(
                {
                    "stream": "btcusdt@kline_1m",
                    "data": {
                        "e": "kline",
                        "E": open_ms + 59_000,
                        "s": "BTCUSDT",
                        "k": {
                            "t": open_ms,
                            "T": open_ms + 59_999,
                            "s": "BTCUSDT",
                            "i": "1m",
                            "o": f"{price:.2f}",
                            "c": f"{nxt:.2f}",
                            "h": f"{max(price, nxt) + 0.5:.2f}",
                            "l": f"{min(price, nxt) - 0.5:.2f}",
                            "v": "15.0",
                            "x": True,
                        },
                    },
                }
            )
        )
        price = nxt

    tracemalloc.start()
    mem_before, _ = tracemalloc.get_traced_memory()

    parse_t = 0.0
    engine_t = 0.0
    bus_t = 0.0

    for raw in raw_samples:
        t0 = time.perf_counter()
        tick = parse_ws_kline_message(raw, received_local_ms=base_ms)
        t1 = time.perf_counter()
        assert tick is not None
        engine.on_candle(tick.candle)
        t2 = time.perf_counter()
        bus.publish(CandleUpdated(candle=tick.candle, received_at_ms=tick.received_local_ms))
        t3 = time.perf_counter()

        parse_t += t1 - t0
        engine_t += t2 - t1
        bus_t += t3 - t2

    mem_after, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Medir escritura SQLite WAL sobre 100 transacciones de trades
    sqlite_writes = 100
    with tempfile.TemporaryDirectory() as tmpdir:
        with SqliteStorageRepository(Path(tmpdir) / "profile.db") as repo:
            t_db0 = time.perf_counter()
            for i in range(sqlite_writes):
                repo.save_trade(
                    TradeRecord(
                        trade_id=f"prof_{i}",
                        market=MarketType.CRYPTO,
                        symbol="BTCUSDT",
                        timeframe="1m",
                        side=Side.BUY,
                        origin="profile",
                        opened_at=datetime(2026, 12, 21, 10, 0, tzinfo=UTC),
                        entry_price=45_000.0,
                        stop_loss=44_900.0,
                        take_profit=45_200.0,
                    )
                )
            t_db1 = time.perf_counter()

    parse_us = (parse_t / iterations) * 1_000_000.0
    engine_us = (engine_t / iterations) * 1_000_000.0
    bus_us = (bus_t / iterations) * 1_000_000.0
    sqlite_us = ((t_db1 - t_db0) / sqlite_writes) * 1_000_000.0
    total_us = parse_us + engine_us + bus_us
    mem_delta_kb = (mem_after - mem_before) / 1024.0

    return ProfileReport(
        iterations=iterations,
        parse_avg_us=parse_us,
        engine_avg_us=engine_us,
        bus_avg_us=bus_us,
        sqlite_write_avg_us=sqlite_us,
        total_local_avg_us=total_us,
        memory_delta_kb=mem_delta_kb,
    )
