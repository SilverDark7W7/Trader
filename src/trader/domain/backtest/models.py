"""Modelos inmutables de configuración, trades simulados y métricas de backtesting."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from trader.domain.engine.rules import EngineParams
from trader.domain.models import Side


class ExitReason(StrEnum):
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    OPPOSITE_SIGNAL = "opposite_signal"
    TIME_STOP = "time_stop"
    END_OF_DATA = "end_of_data"


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    risk_per_trade_pct: float = 1.0
    commission_bps: float = 10.0
    spread_bps: float = 2.0
    max_hold_candles: int = 48
    close_on_opposite_signal: bool = True
    warmup_candles: int = 200

    def __post_init__(self) -> None:
        if self.initial_capital <= 0.0:
            raise ValueError("initial_capital debe ser > 0.")
        if not (0.0 < self.risk_per_trade_pct <= 50.0):
            raise ValueError("risk_per_trade_pct debe estar en (0, 50].")
        if self.commission_bps < 0.0:
            raise ValueError("commission_bps no puede ser negativo.")
        if self.spread_bps < 0.0:
            raise ValueError("spread_bps no puede ser negativo.")
        if self.max_hold_candles < 0:
            raise ValueError("max_hold_candles no puede ser negativo.")
        if self.warmup_candles < 1:
            raise ValueError("warmup_candles debe ser >= 1.")


@dataclass(frozen=True, slots=True)
class SimulatedTrade:
    trade_id: int
    symbol: str
    timeframe: str
    side: Side
    entry_time_ms: int
    exit_time_ms: int
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    quantity: float
    risk_amount: float
    gross_pnl: float
    fees: float
    net_pnl: float
    r_multiple: float
    bars_held: int
    exit_reason: ExitReason
    mae_atr: float = 0.0
    mfe_atr: float = 0.0
    mae_r: float = 0.0
    mfe_r: float = 0.0
    regime: str = ""
    session: str = ""
    hour_utc: int = 0


@dataclass(frozen=True, slots=True)
class BacktestMetrics:
    total_trades: int
    wins: int
    losses: int
    breakeven: int
    win_rate_pct: float
    gross_profit: float
    gross_loss: float
    net_pnl: float
    net_return_pct: float
    profit_factor: float
    expectancy_r: float
    avg_win_r: float
    avg_loss_r: float
    max_drawdown_pct: float
    max_drawdown_abs: float
    total_fees: float
    final_capital: float
    exit_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BacktestResult:
    symbol: str
    timeframe: str
    candles_evaluated: int
    warmup_used: int
    start_ms: int
    end_ms: int
    config: BacktestConfig
    engine_params: EngineParams
    metrics: BacktestMetrics
    trades: tuple[SimulatedTrade, ...]
    equity_curve: tuple[float, ...]
