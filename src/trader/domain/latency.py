"""Cálculo puro de desfase de reloj, latencia de red/app y detección de feed congelado."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from trader.domain.models import (
    LatencySnapshot,
    LatencyStatus,
    MarketTick,
    classify_latency,
)


def estimate_clock_offset_ms(
    local_send_ms: int,
    server_time_ms: int,
    local_recv_ms: int,
) -> float:
    """Estima (reloj_exchange - reloj_local) usando el punto medio del RTT."""
    return server_time_ms - (local_send_ms + local_recv_ms) / 2.0


def network_latency_ms(
    event_time_ms: int,
    received_local_ms: int,
    clock_offset_ms: float,
) -> float:
    """Estima la latencia de red/internet compensando el desfase de reloj."""
    return max(0.0, received_local_ms + clock_offset_ms - event_time_ms)


def candle_countdown_ms(
    close_time_ms: int,
    now_local_ms: int,
    clock_offset_ms: float,
) -> int:
    """Milisegundos restantes hasta el cierre de la vela (close = open + intervalo - 1)."""
    return max(0, int(close_time_ms + 1 - (now_local_ms + clock_offset_ms)))


@dataclass(frozen=True, slots=True)
class LatencyStats:
    samples: int
    p50_network_ms: float
    p95_network_ms: float
    max_network_ms: float
    avg_app_ms: float


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    idx = int(round(rank))
    idx = max(0, min(len(sorted_values) - 1, idx))
    return sorted_values[idx]


class LatencyTracker:
    """Mantiene una ventana móvil de latencias y detecta feeds congelados (stale)."""

    def __init__(
        self,
        ok_ms: float = 150.0,
        warn_ms: float = 400.0,
        stale_limit_s: float = 3.0,
        window: int = 300,
    ) -> None:
        self._ok_ms = ok_ms
        self._warn_ms = warn_ms
        self._stale_limit_s = stale_limit_s
        self._network_samples: deque[float] = deque(maxlen=window)
        self._app_samples: deque[float] = deque(maxlen=window)
        self._last_received_local_ms: int | None = None
        self._last_symbol: str = ""
        self._last_clock_offset_ms: float = 0.0
        self._stale_reported: bool = False

    def record(self, tick: MarketTick, clock_offset_ms: float) -> LatencySnapshot:
        """Registra un tick entrante y devuelve su snapshot de latencia clasificado.

        Si el proveedor suministra ``measured_network_ms`` (p. ej. RTT real de ping
        en feeds cuyo timestamp se redondea al inicio del minuto), se usa ese valor
        para el semáforo de red sin confundirlo con la edad normal de la vela.
        """
        if tick.measured_network_ms is not None:
            net_ms = max(0.0, tick.measured_network_ms)
        else:
            net_ms = network_latency_ms(
                event_time_ms=tick.event_time_ms,
                received_local_ms=tick.received_local_ms,
                clock_offset_ms=clock_offset_ms,
            )
        candle_age_ms = max(
            0.0,
            tick.received_local_ms + clock_offset_ms - tick.candle.open_time_ms,
        )
        app_ms = max(0.0, tick.app_ms)
        status = classify_latency(
            network_ms=net_ms,
            app_ms=app_ms,
            stale_seconds=0.0,
            ok_ms=self._ok_ms,
            warn_ms=self._warn_ms,
            stale_limit_s=self._stale_limit_s,
        )

        self._network_samples.append(net_ms)
        self._app_samples.append(app_ms)
        self._last_received_local_ms = tick.received_local_ms
        self._last_symbol = tick.candle.symbol
        self._last_clock_offset_ms = clock_offset_ms
        self._stale_reported = False

        return LatencySnapshot(
            symbol=tick.candle.symbol,
            network_ms=net_ms,
            app_ms=app_ms,
            clock_offset_ms=clock_offset_ms,
            stale_seconds=0.0,
            status=status,
            candle_age_ms=candle_age_ms,
        )

    def check_stale(self, now_local_ms: int) -> LatencySnapshot | None:
        """Emite un snapshot CRITICAL una sola vez por episodio de feed congelado."""
        if self._last_received_local_ms is None or self._stale_reported:
            return None
        stale_seconds = (now_local_ms - self._last_received_local_ms) / 1000.0
        if stale_seconds <= self._stale_limit_s:
            return None

        self._stale_reported = True
        last_net = self._network_samples[-1] if self._network_samples else 0.0
        last_app = self._app_samples[-1] if self._app_samples else 0.0
        return LatencySnapshot(
            symbol=self._last_symbol,
            network_ms=last_net,
            app_ms=last_app,
            clock_offset_ms=self._last_clock_offset_ms,
            stale_seconds=stale_seconds,
            status=LatencyStatus.CRITICAL,
        )

    def stats(self) -> LatencyStats:
        """Calcula percentiles de red y promedio de procesamiento local."""
        if not self._network_samples:
            return LatencyStats(
                samples=0,
                p50_network_ms=0.0,
                p95_network_ms=0.0,
                max_network_ms=0.0,
                avg_app_ms=0.0,
            )
        sorted_net = sorted(self._network_samples)
        avg_app = sum(self._app_samples) / len(self._app_samples)
        return LatencyStats(
            samples=len(sorted_net),
            p50_network_ms=_percentile(sorted_net, 50.0),
            p95_network_ms=_percentile(sorted_net, 95.0),
            max_network_ms=sorted_net[-1],
            avg_app_ms=avg_app,
        )
