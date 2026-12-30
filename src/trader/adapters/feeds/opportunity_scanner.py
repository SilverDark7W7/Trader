"""Escáner ligero en segundo plano para rotar a un activo más operable en Auto (Solo Paper).

- 0 WebSockets adicionales y 0 llamadas al hilo UI (corre en un hilo daemon bajo demanda).
- Cripto: consulta REST ligera de las últimas ~60 velas cerradas en Binance (temporalidad fija).
- Forex: usa exclusivamente Yahoo Finance gratis (0 consumo de cuota Twelve Data).
"""

from __future__ import annotations

import logging
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

import orjson

from trader.adapters.feeds.binance import (
    _BINANCE_RESAMPLED,
    SUPPORTED_TIMEFRAMES,
    parse_rest_kline,
    wall_clock_ms,
)
from trader.adapters.feeds.resampling import resample_candles
from trader.adapters.feeds.yahoo_forex import (
    YAHOO_INTERVALS,
    _YAHOO_RESAMPLED,
    parse_yahoo_chart_candles,
    to_yahoo_forex_ticker,
)
from trader.domain.learning.scanner import (
    AssetOpportunity,
    AssetRotationDecision,
    evaluate_asset_rotation,
    score_asset_opportunity,
)
from trader.domain.models import Candle, MarketType

DEFAULT_CRYPTO_SCAN_POOL: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
)

DEFAULT_FOREX_SCAN_POOL: tuple[str, ...] = (
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "XAUUSD",
    "AUDUSD",
)


def build_candidate_pool(
    *,
    market: MarketType,
    current_symbol: str,
    watchlist: Sequence[str] = (),
    favorites: Sequence[str] = (),
    max_candidates: int = 8,
) -> list[str]:
    """Construye lista acotada y sin duplicados (par actual primero, favoritos, watchlist, pool líquido)."""
    defaults = DEFAULT_CRYPTO_SCAN_POOL if market is MarketType.CRYPTO else DEFAULT_FOREX_SCAN_POOL
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in (current_symbol, *favorites, *watchlist, *defaults):
        sym = str(raw).strip().upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        ordered.append(sym)
        if len(ordered) >= max(2, int(max_candidates)):
            break
    return ordered


def _fetch_binance_recent_candles_sync(
    rest_base_url: str,
    symbol: str,
    timeframe: str,
    limit: int = 60,
) -> list[Candle]:
    base = rest_base_url.rstrip("/")
    sym = symbol.upper()
    if timeframe in _BINANCE_RESAMPLED:
        src_tf, factor, dst_ms = _BINANCE_RESAMPLED[timeframe]
        req_limit = min(500, limit * factor + factor)
        interval = src_tf
    elif timeframe in SUPPORTED_TIMEFRAMES:
        req_limit = min(500, limit)
        interval = timeframe
        dst_ms = 0
    else:
        return []

    qs = urllib.parse.urlencode({"symbol": sym, "interval": interval, "limit": req_limit})
    url = f"{base}/api/v3/klines?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "Trader/0.1"})
    with urllib.request.urlopen(req, timeout=6) as resp:
        rows: Any = orjson.loads(resp.read())
    if not isinstance(rows, list):
        return []
    now_ms = wall_clock_ms()
    parsed = [
        parse_rest_kline(r, sym, interval, now_ms)
        for r in rows
        if isinstance(r, list) and len(r) >= 7
    ]
    if timeframe in _BINANCE_RESAMPLED and dst_ms > 0:
        return resample_candles(parsed, timeframe, dst_ms)
    return parsed


def _fetch_yahoo_recent_candles_sync(
    symbol: str,
    timeframe: str,
) -> list[Candle]:
    if timeframe in _YAHOO_RESAMPLED:
        src_tf, _factor, dst_ms = _YAHOO_RESAMPLED[timeframe]
        if src_tf not in YAHOO_INTERVALS:
            return []
        y_int, y_rng, y_ms = YAHOO_INTERVALS[src_tf]
        parse_tf = src_tf
    elif timeframe in YAHOO_INTERVALS:
        y_int, y_rng, y_ms = YAHOO_INTERVALS[timeframe]
        parse_tf = timeframe
        dst_ms = 0
    else:
        return []

    ticker = urllib.parse.quote(to_yahoo_forex_ticker(symbol))
    qs = urllib.parse.urlencode({"interval": y_int, "range": y_rng})
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=6) as resp:
        payload: Any = orjson.loads(resp.read())
    if not isinstance(payload, dict):
        return []
    candles = parse_yahoo_chart_candles(payload, symbol, parse_tf, y_ms)
    if timeframe in _YAHOO_RESAMPLED and dst_ms > 0:
        return resample_candles(candles, timeframe, dst_ms)
    return candles


def scan_best_asset_opportunity(
    *,
    market: MarketType,
    current_symbol: str,
    timeframe: str,
    open_symbols: frozenset[str],
    max_open_positions: int,
    binance_rest_base_url: str,
    watchlist: Sequence[str] = (),
    favorites: Sequence[str] = (),
    max_candidates: int = 8,
    min_score_margin: float = 12.0,
    min_target_score: float = 48.0,
    candles_fetcher: Callable[[MarketType, str, str], Sequence[Candle]] | None = None,
) -> AssetRotationDecision:
    """Evalúa el pool acotado del mismo mercado y decide si conviene rotar a otro par."""
    log = logging.getLogger("trader")
    pool = build_candidate_pool(
        market=market,
        current_symbol=current_symbol,
        watchlist=watchlist,
        favorites=favorites,
        max_candidates=max_candidates,
    )

    def _default_fetch(mkt: MarketType, sym: str, tf: str) -> Sequence[Candle]:
        if mkt is MarketType.CRYPTO:
            return _fetch_binance_recent_candles_sync(binance_rest_base_url, sym, tf, limit=60)
        return _fetch_yahoo_recent_candles_sync(sym, tf)

    fetcher = candles_fetcher or _default_fetch
    opportunities: list[AssetOpportunity] = []
    for sym in pool:
        try:
            candles = fetcher(market, sym, timeframe)
        except Exception as exc:
            log.debug("OpportunityScanner omitió %s %s: %s", sym, timeframe, exc)
            continue
        op = score_asset_opportunity(
            symbol=sym,
            market=market,
            timeframe=timeframe,
            candles=candles,
        )
        if op is not None:
            opportunities.append(op)

    return evaluate_asset_rotation(
        current_symbol=current_symbol,
        opportunities=opportunities,
        open_symbols=open_symbols,
        max_open_positions=max_open_positions,
        min_score_margin=min_score_margin,
        min_target_score=min_target_score,
    )
