"""Utilidades de temporalidades intradía/horarias (1m a 12h, sin días) y remuestreo OHLCV."""

from __future__ import annotations

from collections.abc import Sequence

from trader.domain.models import Candle

INTRADAY_TIMEFRAMES: tuple[str, ...] = (
    "1m",
    "2m",
    "3m",
    "5m",
    "10m",
    "15m",
    "30m",
    "45m",
    "1h",
    "2h",
    "3h",
    "4h",
    "6h",
    "8h",
    "12h",
)

QUICK_TIMEFRAMES: tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h")


def timeframe_display_label(timeframe: str) -> str:
    """Etiqueta legible para el selector estilo broker (ej. '4h · 4 horas')."""
    tf = timeframe.strip().lower()
    if tf.endswith("m") and tf[:-1].isdigit():
        val = int(tf[:-1])
        unit = "minuto" if val == 1 else "minutos"
        return f"{tf} · {val} {unit}"
    if tf.endswith("h") and tf[:-1].isdigit():
        val = int(tf[:-1])
        unit = "hora" if val == 1 else "horas"
        return f"{tf} · {val} {unit}"
    return timeframe

MTF_HIGHER_TIMEFRAME: dict[str, str] = {
    "1m": "15m",
    "2m": "15m",
    "3m": "15m",
    "5m": "1h",
    "10m": "1h",
    "15m": "4h",
    "30m": "4h",
    "45m": "4h",
    "1h": "4h",
    "2h": "6h",
    "3h": "12h",
    "4h": "12h",
    "6h": "1d",
    "8h": "1d",
    "12h": "1d",
}


def higher_timeframe_for(timeframe: str) -> str:
    """Devuelve la temporalidad superior causal (MTF) recomendada para operar `timeframe`."""
    return MTF_HIGHER_TIMEFRAME.get(timeframe, "4h")

TIMEFRAME_INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "2m": 120_000,
    "3m": 180_000,
    "5m": 300_000,
    "10m": 600_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "45m": 2_700_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "3h": 10_800_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


def resample_candles(
    candles: Sequence[Candle],
    target_timeframe: str,
    target_interval_ms: int,
) -> list[Candle]:
    """Agrupa velas ordenadas cronológicamente en cubetas exactas de `target_interval_ms`."""
    if not candles:
        return []
    result: list[Candle] = []
    cur_bucket: int | None = None
    o = h = l = c = v = 0.0
    last_src_closed = False
    last_src_close_ms = 0
    market = candles[0].market
    symbol = candles[0].symbol

    def _flush(bucket_start: int, forced_closed: bool) -> None:
        bucket_end = bucket_start + target_interval_ms - 1
        is_closed = forced_closed or (last_src_closed and last_src_close_ms >= bucket_end)
        result.append(
            Candle(
                market=market,
                symbol=symbol,
                timeframe=target_timeframe,
                open_time_ms=bucket_start,
                close_time_ms=bucket_end,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=v,
                is_closed=is_closed,
            )
        )

    for src in candles:
        bucket = (src.open_time_ms // target_interval_ms) * target_interval_ms
        if cur_bucket is None:
            cur_bucket = bucket
            o, h, l, c, v = src.open, src.high, src.low, src.close, src.volume
            last_src_closed = src.is_closed
            last_src_close_ms = src.close_time_ms
        elif bucket == cur_bucket:
            h = max(h, src.high)
            l = min(l, src.low)
            c = src.close
            v += src.volume
            last_src_closed = src.is_closed
            last_src_close_ms = src.close_time_ms
        elif bucket > cur_bucket:
            _flush(cur_bucket, forced_closed=True)
            cur_bucket = bucket
            o, h, l, c, v = src.open, src.high, src.low, src.close, src.volume
            last_src_closed = src.is_closed
            last_src_close_ms = src.close_time_ms

    if cur_bucket is not None:
        _flush(cur_bucket, forced_closed=False)
    return result


class CandleResampler:
    """Agrega ticks/velas base en vivo hacia una temporalidad derivada sin look-ahead."""

    def __init__(self, target_timeframe: str, target_interval_ms: int) -> None:
        self.target_timeframe = target_timeframe
        self.target_interval_ms = target_interval_ms
        self._bucket: int | None = None
        self._open = 0.0
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self._volume_base = 0.0
        self._sub_volumes: dict[int, float] = {}
        self._market = None
        self._symbol = ""

    def on_candle(self, src: Candle) -> list[Candle]:
        bucket = (src.open_time_ms // self.target_interval_ms) * self.target_interval_ms
        bucket_end = bucket + self.target_interval_ms - 1
        out: list[Candle] = []

        if self._bucket is None:
            self._bucket = bucket
            self._market = src.market
            self._symbol = src.symbol
            self._open = src.open
            self._high = src.high
            self._low = src.low
            self._close = src.close
            self._sub_volumes = {src.open_time_ms: src.volume}
        elif bucket > self._bucket:
            prev_end = self._bucket + self.target_interval_ms - 1
            out.append(
                Candle(
                    market=self._market or src.market,
                    symbol=self._symbol or src.symbol,
                    timeframe=self.target_timeframe,
                    open_time_ms=self._bucket,
                    close_time_ms=prev_end,
                    open=self._open,
                    high=self._high,
                    low=self._low,
                    close=self._close,
                    volume=sum(self._sub_volumes.values()),
                    is_closed=True,
                )
            )
            self._bucket = bucket
            self._open = src.open
            self._high = src.high
            self._low = src.low
            self._close = src.close
            self._sub_volumes = {src.open_time_ms: src.volume}
        elif bucket == self._bucket:
            self._high = max(self._high, src.high)
            self._low = min(self._low, src.low)
            self._close = src.close
            self._sub_volumes[src.open_time_ms] = src.volume
        else:
            return []

        is_closed = src.is_closed and src.close_time_ms >= bucket_end
        out.append(
            Candle(
                market=self._market or src.market,
                symbol=self._symbol or src.symbol,
                timeframe=self.target_timeframe,
                open_time_ms=self._bucket,
                close_time_ms=bucket_end,
                open=self._open,
                high=self._high,
                low=self._low,
                close=self._close,
                volume=sum(self._sub_volumes.values()),
                is_closed=is_closed,
            )
        )
        return out
