"""Proveedor público y ligero de contexto de Binance Futures (sin API key, 0 bloqueo en hot path).

Consulta en segundo plano (cada 60–120s o al cambiar de par en AUTO PAR):
- `GET /fapi/v1/premiumIndex?symbol=...`         -> `lastFundingRate`
- `GET /fapi/v1/openInterest?symbol=...`         -> `openInterest` (+ delta % frente a lecturas previas)
- `GET /futures/data/takerlongshortRatio?...`    -> `taker_buy_ratio` en [0, 1]

En Forex, modo offline, rate-limit o tests sin red: devuelve `None` silenciosamente.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.request
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from trader.domain.models import FuturesContextSnapshot

logger = logging.getLogger("trader")

BINANCE_FUTURES_BASE_URL = "https://fapi.binance.com"


def _is_crypto_futures_symbol(symbol: str) -> bool:
    sym = symbol.upper().strip()
    return len(sym) > 4 and sym.endswith(("USDT", "BUSD", "USDC", "FDUSD"))


def parse_premium_index_funding(payload: Any) -> float | None:
    """Extrae `lastFundingRate` desde `/fapi/v1/premiumIndex`."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("lastFundingRate")
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def parse_open_interest(payload: Any) -> float | None:
    """Extrae `openInterest` desde `/fapi/v1/openInterest`."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("openInterest")
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
        return val if val >= 0.0 else None
    except (TypeError, ValueError):
        return None


def parse_taker_buy_ratio(payload: Any) -> float | None:
    """Extrae `taker_buy_ratio` en [0, 1] desde `/futures/data/takerlongshortRatio` o klines."""
    if isinstance(payload, list) and payload:
        entry = payload[-1]
        if isinstance(entry, dict):
            # Formato Binance takerlongshortRatio: buyVol / sellVol o buySellRatio
            try:
                buy_vol = float(entry.get("buyVol", 0.0) or 0.0)
                sell_vol = float(entry.get("sellVol", 0.0) or 0.0)
                if buy_vol + sell_vol > 0.0:
                    return max(0.0, min(1.0, buy_vol / (buy_vol + sell_vol)))
            except (TypeError, ValueError):
                pass
            try:
                bsr = float(entry.get("buySellRatio", 0.0) or 0.0)
                if bsr > 0.0:
                    return max(0.0, min(1.0, bsr / (1.0 + bsr)))
            except (TypeError, ValueError):
                pass
        elif isinstance(entry, list) and len(entry) >= 10:
            # Fallback kline Binance: [5]=volume, [9]=taker_buy_base_asset_volume
            try:
                vol = float(entry[5])
                tbv = float(entry[9])
                if vol > 0.0:
                    return max(0.0, min(1.0, tbv / vol))
            except (TypeError, ValueError):
                pass
    elif isinstance(payload, dict):
        try:
            vol = float(payload.get("volume", 0.0) or 0.0)
            tbv = float(payload.get("taker_buy_base_asset_volume", 0.0) or 0.0)
            if vol > 0.0:
                return max(0.0, min(1.0, tbv / vol))
        except (TypeError, ValueError):
            pass
    return None


def compute_oi_change_pct(history: Sequence[float]) -> float | None:
    """Calcula cambio porcentual del Open Interest respecto a la primera lectura de la ventana corta."""
    if len(history) < 2:
        return None
    base = float(history[0])
    latest = float(history[-1])
    if base <= 0.0:
        return None
    return round(((latest - base) / base) * 100.0, 4)


def parse_futures_context_snapshot(
    symbol: str,
    *,
    premium_payload: Any = None,
    oi_payload: Any = None,
    taker_payload: Any = None,
    oi_history: Sequence[float] = (),
    now: datetime | None = None,
) -> FuturesContextSnapshot:
    """Construye un `FuturesContextSnapshot` puro desde respuestas JSON públicas."""
    funding = parse_premium_index_funding(premium_payload)
    oi = parse_open_interest(oi_payload)
    taker_ratio = parse_taker_buy_ratio(taker_payload)
    hist_list = list(oi_history)
    if oi is not None and (not hist_list or hist_list[-1] != oi):
        hist_list.append(oi)
    oi_chg = compute_oi_change_pct(hist_list)
    return FuturesContextSnapshot(
        symbol=symbol.upper().strip(),
        funding_rate=funding,
        open_interest=oi,
        oi_change_pct=oi_chg,
        taker_buy_ratio=taker_ratio,
        updated_at=now or datetime.now(tz=UTC),
    )


class BinanceFuturesContextProvider:
    """Caché en memoria con refresco periódico en hilo daemon (0 bloqueo en ticks)."""

    def __init__(
        self,
        *,
        base_url: str = BINANCE_FUTURES_BASE_URL,
        refresh_interval_s: float = 90.0,
        timeout_s: float = 2.5,
        oi_window: int = 8,
        enabled: bool = True,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._refresh_interval_s = max(30.0, float(refresh_interval_s))
        self._timeout_s = max(0.5, min(3.0, float(timeout_s)))
        self._oi_window = max(4, min(16, int(oi_window)))
        self.enabled = bool(enabled)

        self._lock = threading.RLock()
        self._cache: dict[str, FuturesContextSnapshot] = {}
        self._oi_history: dict[str, deque[float]] = {}
        self._tracked_symbols: set[str] = set()
        self._in_flight: set[str] = set()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def get_cached_context(self, symbol: str) -> FuturesContextSnapshot | None:
        """Lectura O(1) en memoria (< 0.1 µs, cero red, cero bloqueo)."""
        if not self.enabled:
            return None
        sym = symbol.upper().strip()
        if not _is_crypto_futures_symbol(sym):
            return None
        with self._lock:
            return self._cache.get(sym)

    def inject_snapshot(self, snapshot: FuturesContextSnapshot) -> None:
        """Inyecta una lectura cacheada determinística (ideal para tests sin red)."""
        sym = snapshot.symbol.upper().strip()
        with self._lock:
            self._cache[sym] = snapshot
            if snapshot.open_interest is not None:
                hist = self._oi_history.setdefault(sym, deque(maxlen=self._oi_window))
                hist.append(snapshot.open_interest)

    def track_symbol(self, symbol: str) -> None:
        """Añade un símbolo Cripto al refresco de fondo y dispara refresco inicial no bloqueante."""
        sym = symbol.upper().strip()
        if not self.enabled or not _is_crypto_futures_symbol(sym):
            return
        should_trigger = False
        with self._lock:
            if sym not in self._tracked_symbols:
                self._tracked_symbols.add(sym)
                should_trigger = sym not in self._cache
            elif sym not in self._cache:
                should_trigger = True
        if should_trigger:
            self.refresh_symbol_async(sym)

    def start(self) -> None:
        """Arranca el hilo daemon de refresco periódico (seguro de invocar varias veces)."""
        if not self.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="trader-futures-context",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                symbols = sorted(self._tracked_symbols)
            for sym in symbols:
                if self._stop_event.is_set():
                    break
                if self.enabled:
                    self.refresh_symbol_sync(sym)
            self._stop_event.wait(self._refresh_interval_s)

    def refresh_symbol_async(self, symbol: str) -> None:
        """Refresca un símbolo puntual en segundo plano sin bloquear el hilo llamador."""
        sym = symbol.upper().strip()
        if not self.enabled or not _is_crypto_futures_symbol(sym):
            return
        with self._lock:
            if sym in self._in_flight:
                return
            self._in_flight.add(sym)

        def _worker() -> None:
            try:
                self.refresh_symbol_sync(sym)
            finally:
                with self._lock:
                    self._in_flight.discard(sym)

        threading.Thread(
            target=_worker,
            name=f"trader-futures-{sym}",
            daemon=True,
        ).start()

    def _fetch_json(self, path_and_query: str) -> Any:
        url = f"{self._base_url}{path_and_query}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Trader-FuturesContext/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw = resp.read()
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return None

    def refresh_symbol_sync(self, symbol: str) -> FuturesContextSnapshot | None:
        """Consulta síncrona segura (timeout corto); devuelve None si falla o está offline."""
        sym = symbol.upper().strip()
        if not self.enabled or not _is_crypto_futures_symbol(sym):
            return None

        prem = self._fetch_json(f"/fapi/v1/premiumIndex?symbol={sym}")
        oi_raw = self._fetch_json(f"/fapi/v1/openInterest?symbol={sym}")
        taker_raw = self._fetch_json(
            f"/futures/data/takerlongshortRatio?symbol={sym}&period=15m&limit=2"
        )
        if taker_raw is None:
            # Fallback a la última kline cerrada de Futures (contiene taker_buy_base_asset_volume)
            taker_raw = self._fetch_json(f"/fapi/v1/klines?symbol={sym}&interval=15m&limit=2")
            if isinstance(taker_raw, list) and len(taker_raw) >= 2:
                taker_raw = [taker_raw[-2]]  # vela cerrada más reciente (0 repaint)

        if prem is None and oi_raw is None and taker_raw is None:
            return None

        with self._lock:
            hist = self._oi_history.setdefault(sym, deque(maxlen=self._oi_window))
            oi_val = parse_open_interest(oi_raw)
            if oi_val is not None:
                hist.append(oi_val)
            snap = parse_futures_context_snapshot(
                sym,
                premium_payload=prem,
                oi_payload=oi_raw,
                taker_payload=taker_raw,
                oi_history=list(hist),
            )
            self._cache[sym] = snap
            return snap
