"""Pruebas unitarias puras del dominio del Diario de Trading y Anti-Tilt."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from trader.domain.journal.metrics import (
    aggregate_error_counts,
    calculate_trade_outcome,
    compute_daily_review,
    evaluate_anti_tilt,
)
from trader.domain.models import DayVerdict, MarketType, Side, TradeRecord


def _trade(
    tid: str,
    pnl: float,
    r_mult: float,
    score: int = 5,
    tags: tuple[str, ...] = (),
    hour: int = 10,
) -> TradeRecord:
    return TradeRecord(
        trade_id=tid,
        market=MarketType.CRYPTO,
        symbol="BTCUSDT",
        timeframe="5m",
        side=Side.BUY,
        origin="manual",
        opened_at=datetime(2026, 12, 21, hour, 0, tzinfo=UTC),
        closed_at=datetime(2026, 12, 21, hour, 15, tzinfo=UTC),
        entry_price=45_000.0,
        stop_loss=44_900.0,
        take_profit=45_200.0,
        exit_price=45_200.0 if pnl > 0 else 44_900.0,
        pnl=pnl,
        r_multiple=r_mult,
        execution_score=score,
        error_tags=tags,
    )


def test_calculate_trade_outcome_buy_and_sell() -> None:
    pnl_b, r_b = calculate_trade_outcome(Side.BUY, 100.0, 95.0, 110.0, risk_amount=50.0)
    assert r_b == pytest.approx(2.0)
    assert pnl_b == pytest.approx(100.0)

    pnl_s, r_s = calculate_trade_outcome(Side.SELL, 100.0, 105.0, 105.0, risk_amount=50.0)
    assert r_s == pytest.approx(-1.0)
    assert pnl_s == pytest.approx(-50.0)


def test_compute_daily_review_verdicts_and_errors() -> None:
    day = date(2026, 12, 21)

    # Excelente: alta disciplina + PnL positivo
    rev_exc = compute_daily_review(day, [_trade("1", 200.0, 2.0, 5), _trade("2", -100.0, -1.0, 4)])
    assert rev_exc.verdict is DayVerdict.EXCELLENT
    assert rev_exc.plan_adherence_pct == pytest.approx(100.0)
    assert rev_exc.win_rate == pytest.approx(50.0)
    assert rev_exc.avg_r == pytest.approx(0.5)

    # Bueno por disciplina aunque cierre ligeramente negativo
    rev_good = compute_daily_review(day, [_trade("1", -100.0, -1.0, 5), _trade("2", -50.0, -0.5, 4)])
    assert rev_good.verdict is DayVerdict.GOOD
    assert rev_good.plan_adherence_pct == pytest.approx(100.0)

    # Malo: baja disciplina y pérdidas
    rev_bad = compute_daily_review(
        day,
        [
            _trade("1", -100.0, -1.0, 2, ("FOMO",)),
            _trade("2", -100.0, -1.0, 1, ("FOMO", "Moví el SL")),
        ],
    )
    assert rev_bad.verdict is DayVerdict.BAD
    assert rev_bad.plan_adherence_pct == pytest.approx(0.0)
    assert rev_bad.top_errors == (("FOMO", 2), ("Moví el SL", 1))
    assert aggregate_error_counts([_trade("1", -10.0, -0.1, 2, ("FOMO",))]) == (("FOMO", 1),)


def test_evaluate_anti_tilt_losses_and_emotional_tags() -> None:
    # 3 pérdidas seguidas disparan alerta
    losses = [
        _trade("1", -100.0, -1.0, hour=9),
        _trade("2", -100.0, -1.0, hour=10),
        _trade("3", -100.0, -1.0, hour=11),
    ]
    alert = evaluate_anti_tilt(losses, consecutive_losses_limit=3)
    assert alert is not None
    assert alert.consecutive_losses == 3

    # Ganancia al final corta racha y sin tags emocionales no dispara
    recovered = [*losses[:2], _trade("3", 200.0, 2.0, hour=11)]
    assert evaluate_anti_tilt(recovered, consecutive_losses_limit=3) is None

    # 2 operaciones con FOMO / Sobreoperar disparan alerta aunque no haya 3 pérdidas
    tilt_trades = [
        _trade("1", 50.0, 0.5, score=2, tags=("FOMO",), hour=9),
        _trade("2", -50.0, -0.5, score=2, tags=("Sobreoperar",), hour=10),
    ]
    alert_tags = evaluate_anti_tilt(tilt_trades, consecutive_losses_limit=3)
    assert alert_tags is not None
    assert set(alert_tags.session_flags) == {"FOMO", "Sobreoperar"}
