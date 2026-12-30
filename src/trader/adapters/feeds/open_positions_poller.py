"""Vigilante ligero de precios para operaciones abiertas en pares distintos al gráfico activo."""

from __future__ import annotations

import logging
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence

import orjson

from trader.domain.events import PositionPriceTick
from trader.domain.models import MarketType, TradeRecord


def fetch_binance_batch_prices(rest_base_url: str, symbols: Sequence[str]) -> dict[str, float]:
    """Consulta en 1 sola petición ligera los precios actuales de varios pares Binance."""
    clean = sorted({s.upper() for s in symbols if s})
    if not clean:
        return {}
    encoded = urllib.parse.quote(orjson.dumps(clean).decode("utf-8"))
    url = f"{rest_base_url.rstrip('/')}/api/v3/ticker/price?symbols={encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "Trader/0.1"})
    with urllib.request.urlopen(req, timeout=6) as resp:
        data = orjson.loads(resp.read())
    out: dict[str, float] = {}
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "symbol" in item and "price" in item:
                out[str(item["symbol"]).upper()] = float(item["price"])
    return out


class OpenPositionsPricePoller:
    """Vigila en segundo plano solo los pares con posiciones abiertas que no están en el gráfico activo.

    - 0 peticiones y 0% CPU cuando no hay posiciones abiertas en otros pares.
    - Para Cripto: 1 sola petición batch cada 2.5 s (sin consumir cuota ni afectar FPS).
    - Para Forex: usa Yahoo Finance gratis cada 15 s (0 cuota Twelve Data).
    """

    def __init__(
        self,
        *,
        get_open_trades: Callable[[], list[TradeRecord]],
        get_active_symbol: Callable[[], str],
        publish: Callable[[object], None],
        binance_rest_base_url: str,
        poll_interval_s: float = 2.5,
        forex_interval_s: float = 15.0,
    ) -> None:
        self._get_open_trades = get_open_trades
        self._get_active_symbol = get_active_symbol
        self._publish = publish
        self._binance_base = binance_rest_base_url
        self._poll_s = max(1.0, float(poll_interval_s))
        self._forex_s = max(5.0, float(forex_interval_s))
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_forex_poll: float = 0.0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="trader-open-pos-poller",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def _run(self) -> None:
        log = logging.getLogger("trader")
        while not self._stop_evt.wait(self._poll_s):
            try:
                active_sym = self._get_active_symbol().upper()
                open_trades = self._get_open_trades()
                crypto_syms: list[str] = []
                forex_syms: list[str] = []
                for t in open_trades:
                    sym = t.symbol.upper()
                    if sym == active_sym:
                        continue
                    if t.market is MarketType.CRYPTO:
                        crypto_syms.append(sym)
                    else:
                        forex_syms.append(sym)

                now_ms = time.time_ns() // 1_000_000
                if crypto_syms:
                    prices = fetch_binance_batch_prices(self._binance_base, crypto_syms)
                    for sym, price in prices.items():
                        if price > 0.0:
                            self._publish(
                                PositionPriceTick(
                                    symbol=sym,
                                    price=price,
                                    high=price,
                                    low=price,
                                    timestamp_ms=now_ms,
                                )
                            )

                if forex_syms and (time.monotonic() - self._last_forex_poll) >= self._forex_s:
                    self._last_forex_poll = time.monotonic()
                    from trader.adapters.feeds.yahoo_forex import to_yahoo_ticker

                    for sym in sorted(set(forex_syms)):
                        try:
                            ticker = urllib.parse.quote(to_yahoo_ticker(sym))
                            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1m&range=1d"
                            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                            with urllib.request.urlopen(req, timeout=6) as resp:
                                payload = orjson.loads(resp.read())
                            meta = payload["chart"]["result"][0]["meta"]
                            price = float(meta.get("regularMarketPrice", 0.0))
                            if price > 0.0:
                                self._publish(
                                    PositionPriceTick(
                                        symbol=sym,
                                        price=price,
                                        high=price,
                                        low=price,
                                        timestamp_ms=now_ms,
                                    )
                                )
                        except Exception as exc:
                            log.debug("Poller Forex %s omitido: %s", sym, exc)
            except Exception as exc:
                log.debug("Poller posiciones abiertas: %s", exc)
