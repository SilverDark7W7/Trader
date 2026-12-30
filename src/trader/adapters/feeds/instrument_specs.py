"""Proveedor de caché de InstrumentSpec real desde endpoints públicos de Binance (sin API key).

0 impacto en hot path: las consultas `get_spec(...)` son lookup O(1) en memoria sobre diccionario
cacheado + fallback determinístico por símbolo/mercado si está offline o en tests.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.request
from pathlib import Path
from typing import Any

from trader.domain.models import MarketType
from trader.domain.trading.broker_rules import InstrumentSpec, default_instrument_spec

logger = logging.getLogger("trader")

BINANCE_FUTURES_REST_BASE = "https://fapi.binance.com"


def parse_binance_exchange_info_specs(
    payload: dict[str, Any],
    *,
    market: MarketType = MarketType.CRYPTO,
) -> dict[str, InstrumentSpec]:
    """Extrae tickSize, stepSize, minQty y minNotional de /exchangeInfo (Spot o Futures)."""
    out: dict[str, InstrumentSpec] = {}
    symbols = payload.get("symbols")
    if not isinstance(symbols, list):
        return out

    for entry in symbols:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("status", "")).upper() != "TRADING":
            continue
        sym = str(entry.get("symbol", "")).upper().strip()
        if not sym:
            continue
        filters = entry.get("filters")
        if not isinstance(filters, list):
            continue

        tick_size = 0.0
        step_size = 0.0
        min_qty = 0.0
        min_notional = 5.0

        for flt in filters:
            if not isinstance(flt, dict):
                continue
            ftype = str(flt.get("filterType", "")).upper()
            if ftype == "PRICE_FILTER":
                try:
                    tick_size = float(flt.get("tickSize", 0.0) or 0.0)
                except (TypeError, ValueError):
                    pass
            elif ftype == "LOT_SIZE":
                try:
                    step_size = float(flt.get("stepSize", 0.0) or 0.0)
                    min_qty = float(flt.get("minQty", 0.0) or 0.0)
                except (TypeError, ValueError):
                    pass
            elif ftype in ("NOTIONAL", "MIN_NOTIONAL"):
                try:
                    raw_n = flt.get("minNotional") or flt.get("notional") or 0.0
                    val = float(raw_n)
                    if val > 0.0:
                        min_notional = val
                except (TypeError, ValueError):
                    pass

        if tick_size > 0.0 and step_size > 0.0:
            out[sym] = InstrumentSpec(
                symbol=sym,
                market=market,
                tick_size=tick_size,
                step_size=step_size,
                min_qty=max(min_qty, step_size),
                min_notional_usd=min_notional,
            )
    return out


class BinanceInstrumentSpecProvider:
    """Caché ligera en memoria + disco de InstrumentSpec desde Binance público (Spot/Futures)."""

    def __init__(
        self,
        *,
        binance_spot_base_url: str = "https://api.binance.com",
        binance_futures_base_url: str = BINANCE_FUTURES_REST_BASE,
        cache_path: Path | None = None,
        timeout_s: float = 6.0,
    ) -> None:
        self._spot_base = binance_spot_base_url.rstrip("/")
        self._futures_base = binance_futures_base_url.rstrip("/")
        self._cache_path = cache_path
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        # (bucket_key, symbol) -> InstrumentSpec; bucket_key = "futures" | "spot"
        self._specs: dict[tuple[str, str], InstrumentSpec] = {}
        self._in_flight: set[str] = set()
        if self._cache_path is not None:
            self._load_disk_cache()

    @staticmethod
    def _bucket_for(profile: str) -> str:
        return "spot" if (profile or "").strip().lower() == "crypto_spot" else "futures"

    def _load_disk_cache(self) -> None:
        if self._cache_path is None or not self._cache_path.exists():
            return
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            loaded: dict[tuple[str, str], InstrumentSpec] = {}
            for bucket, items in raw.items():
                if bucket not in ("spot", "futures") or not isinstance(items, dict):
                    continue
                for sym, rec in items.items():
                    if not isinstance(rec, dict):
                        continue
                    loaded[(bucket, str(sym).upper())] = InstrumentSpec(
                        symbol=str(sym).upper(),
                        market=MarketType.CRYPTO,
                        tick_size=float(rec["tick_size"]),
                        step_size=float(rec["step_size"]),
                        min_qty=float(rec["min_qty"]),
                        min_notional_usd=float(rec["min_notional_usd"]),
                    )
            with self._lock:
                self._specs.update(loaded)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _save_disk_cache(self) -> None:
        if self._cache_path is None:
            return
        with self._lock:
            payload: dict[str, dict[str, dict[str, float]]] = {"spot": {}, "futures": {}}
            for (bucket, sym), sp in self._specs.items():
                payload.setdefault(bucket, {})[sym] = {
                    "tick_size": sp.tick_size,
                    "step_size": sp.step_size,
                    "min_qty": sp.min_qty,
                    "min_notional_usd": sp.min_notional_usd,
                }
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass

    def inject_specs(self, specs: dict[str, InstrumentSpec], *, profile: str = "crypto_futures") -> None:
        """Inyecta especificaciones en caché (útil para tests offline y precarga)."""
        bucket = self._bucket_for(profile)
        with self._lock:
            for sym, sp in specs.items():
                self._specs[(bucket, sym.upper())] = sp

    def get_spec(
        self,
        symbol: str,
        market: MarketType,
        *,
        profile: str = "crypto_futures",
        reference_price: float = 0.0,
        min_notional_override: float | None = None,
    ) -> InstrumentSpec:
        """Consulta O(1) en memoria con fallback determinístico seguro si no está cacheado."""
        sym = symbol.upper().strip()
        if market is MarketType.CRYPTO:
            bucket = self._bucket_for(profile)
            with self._lock:
                cached = self._specs.get((bucket, sym))
            if cached is not None:
                if min_notional_override is not None and min_notional_override > cached.min_notional_usd:
                    return InstrumentSpec(
                        symbol=cached.symbol,
                        market=cached.market,
                        tick_size=cached.tick_size,
                        step_size=cached.step_size,
                        min_qty=cached.min_qty,
                        min_notional_usd=float(min_notional_override),
                    )
                return cached
        return default_instrument_spec(
            sym,
            market,
            reference_price=reference_price,
            min_notional_override=min_notional_override,
        )

    def refresh_sync(self, *, profile: str = "crypto_futures") -> int:
        """Descarga /exchangeInfo público de Binance (Spot o Futures) sin API key y actualiza caché."""
        bucket = self._bucket_for(profile)
        url = (
            f"{self._spot_base}/api/v3/exchangeInfo"
            if bucket == "spot"
            else f"{self._futures_base}/fapi/v1/exchangeInfo"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Trader/1.0"})
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        parsed = parse_binance_exchange_info_specs(raw, market=MarketType.CRYPTO)
        if not parsed:
            return 0
        with self._lock:
            for sym, sp in parsed.items():
                self._specs[(bucket, sym)] = sp
        self._save_disk_cache()
        return len(parsed)

    def refresh_async(self, *, profile: str = "crypto_futures") -> None:
        """Dispara refresco de exchangeInfo en hilo daemon (0 bloqueo en Qt ni hot path)."""
        bucket = self._bucket_for(profile)
        with self._lock:
            if bucket in self._in_flight:
                return
            self._in_flight.add(bucket)

        def _run() -> None:
            try:
                count = self.refresh_sync(profile=profile)
                logger.info("InstrumentSpec cache (%s) actualizado: %d símbolos.", bucket, count)
            except Exception as exc:
                logger.debug("No se pudo refrescar exchangeInfo (%s); usando fallback local: %s", bucket, exc)
            finally:
                with self._lock:
                    self._in_flight.discard(bucket)

        threading.Thread(
            target=_run,
            name=f"trader-specs-{bucket}",
            daemon=True,
        ).start()
