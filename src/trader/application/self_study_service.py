"""Caso de uso: orquesta el Auto-Estudio Walk-Forward y persiste fichas en learned_insights."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from trader.domain.backtest.models import BacktestConfig
from trader.domain.engine.rules import EngineParams
from trader.domain.journal.context import LearnedInsight
from trader.domain.models import MarketType
from trader.domain.strategies.playbooks import CORE_GROUP_IDS
from trader.domain.study.walk_forward import (
    DEFAULT_STUDY_VARIANTS,
    StudyVariant,
    WalkForwardReport,
)
from trader.ports.storage import StorageRepository


class StudyHandleProtocol(Protocol):
    @property
    def is_running(self) -> bool: ...
    def poll(self) -> list[tuple[str, Any]]: ...
    def cancel(self) -> None: ...


class StudyRunnerProtocol(Protocol):
    def start(self, **kwargs: Any) -> StudyHandleProtocol: ...
    def run_sync(self, **kwargs: Any) -> WalkForwardReport: ...


class SelfStudyService:
    """Ejecuta Auto-Estudio aislado, guarda fichas vía StorageRepository y consulta badges."""

    def __init__(
        self,
        repo: StorageRepository,
        runner: StudyRunnerProtocol,
        db_path: Path,
    ) -> None:
        self._repo = repo
        self._runner = runner
        self._db_path = db_path

    def start_background(
        self,
        *,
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
    ) -> StudyHandleProtocol:
        return self._runner.start(
            db_path=self._db_path,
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

    def run_and_persist(
        self,
        *,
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
    ) -> WalkForwardReport:
        report = self._runner.run_sync(
            db_path=self._db_path,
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
            on_progress=on_progress,
        )
        self.persist_report(report)
        return report

    def persist_report(self, report: WalkForwardReport) -> int:
        if report.insights:
            self._repo.save_learned_insights(report.insights)
        return len(report.insights)

    def list_insights(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        verdict: str | None = None,
    ) -> list[LearnedInsight]:
        return self._repo.list_learned_insights(
            symbol=symbol,
            timeframe=timeframe,
            verdict=verdict,
        )

    def validated_badge_for(
        self,
        symbol: str,
        timeframe: str,
        strategy_group_id: str,
    ) -> str | None:
        """Devuelve insignia corta informativa si el grupo fue VALIDADO por Auto-Estudio."""
        rows = self._repo.list_learned_insights(
            symbol=symbol,
            timeframe=timeframe,
            strategy_group_id=strategy_group_id,
            verdict="VALIDADO",
        )
        if not rows:
            return None
        global_row = next((r for r in rows if r.session == "ALL" and r.regime == "ALL"), rows[0])
        seg_row = next((r for r in rows if r.session != "ALL"), None)
        if seg_row is not None:
            return f"Validado por Auto-Estudio: {seg_row.bayesian_r:+.2f}R en {seg_row.session}"
        return f"Validado por Auto-Estudio: {global_row.bayesian_r:+.2f}R OOS"
