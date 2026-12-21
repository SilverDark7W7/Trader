"""Catálogo dinámico de activos (Cripto Binance + Forex/Metales) y búsqueda inteligente."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from trader.adapters.feeds.binance import HttpGetJson, _default_http_get_json
from trader.domain.models import MarketType


@dataclass(frozen=True, slots=True)
class AssetInfo:
    symbol: str
    market: MarketType
    display_name: str
    keywords: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        tag = "Cripto" if self.market is MarketType.CRYPTO else "Forex"
        return f"{self.symbol} · {self.display_name} ({tag})"


FOREX_CATALOG: tuple[AssetInfo, ...] = (
    AssetInfo("EURUSD", MarketType.FOREX, "Euro / Dólar", ("euro", "dolar", "eur/usd", "forex")),
    AssetInfo("GBPUSD", MarketType.FOREX, "Libra / Dólar", ("libra", "dolar", "gbp/usd", "forex")),
    AssetInfo("USDJPY", MarketType.FOREX, "Dólar / Yen", ("yen", "japon", "usd/jpy", "forex")),
    AssetInfo("USDCHF", MarketType.FOREX, "Dólar / Franco Suizo", ("franco", "suizo", "usd/chf")),
    AssetInfo("AUDUSD", MarketType.FOREX, "Dólar Australiano / USD", ("aud", "australiano")),
    AssetInfo("USDCAD", MarketType.FOREX, "Dólar / Dólar Canadiense", ("cad", "canadiense")),
    AssetInfo("NZDUSD", MarketType.FOREX, "Dólar Neozelandés / USD", ("nzd", "zelanda")),
    AssetInfo("EURGBP", MarketType.FOREX, "Euro / Libra", ("euro", "libra", "eur/gbp")),
    AssetInfo("EURJPY", MarketType.FOREX, "Euro / Yen", ("euro", "yen", "eur/jpy")),
    AssetInfo("GBPJPY", MarketType.FOREX, "Libra / Yen", ("libra", "yen", "gbp/jpy")),
    AssetInfo("EURCHF", MarketType.FOREX, "Euro / Franco Suizo", ("euro", "franco")),
    AssetInfo("XAUUSD", MarketType.FOREX, "Oro / Dólar", ("oro", "gold", "metal", "xau")),
    AssetInfo("XAGUSD", MarketType.FOREX, "Plata / Dólar", ("plata", "silver", "metal", "xag")),
)

DEFAULT_CRYPTO_CATALOG: tuple[AssetInfo, ...] = (
    AssetInfo("BTCUSDT", MarketType.CRYPTO, "Bitcoin", ("bitcoin", "btc", "cripto")),
    AssetInfo("ETHUSDT", MarketType.CRYPTO, "Ethereum", ("ethereum", "eth", "cripto")),
    AssetInfo("SOLUSDT", MarketType.CRYPTO, "Solana", ("solana", "sol", "cripto")),
    AssetInfo("BNBUSDT", MarketType.CRYPTO, "BNB", ("binance", "bnb", "cripto")),
    AssetInfo("XRPUSDT", MarketType.CRYPTO, "XRP Ripple", ("ripple", "xrp", "cripto")),
    AssetInfo("ADAUSDT", MarketType.CRYPTO, "Cardano", ("cardano", "ada", "cripto")),
    AssetInfo("DOGEUSDT", MarketType.CRYPTO, "Dogecoin", ("doge", "dogecoin", "cripto")),
    AssetInfo("AVAXUSDT", MarketType.CRYPTO, "Avalanche", ("avalanche", "avax", "cripto")),
    AssetInfo("LINKUSDT", MarketType.CRYPTO, "Chainlink", ("chainlink", "link", "cripto")),
    AssetInfo("DOTUSDT", MarketType.CRYPTO, "Polkadot", ("polkadot", "dot", "cripto")),
    AssetInfo("LTCUSDT", MarketType.CRYPTO, "Litecoin", ("litecoin", "ltc", "cripto")),
    AssetInfo("TRXUSDT", MarketType.CRYPTO, "TRON", ("tron", "trx", "cripto")),
    AssetInfo("SUIUSDT", MarketType.CRYPTO, "Sui", ("sui", "cripto")),
    AssetInfo("PEPEUSDT", MarketType.CRYPTO, "Pepe", ("pepe", "cripto")),
)

_FOREX_CURRENCIES = frozenset({"EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD", "MXN", "XAU", "XAG"})


def default_catalog() -> list[AssetInfo]:
    """Catálogo inicial inmediato disponible incluso sin internet."""
    return [*DEFAULT_CRYPTO_CATALOG, *FOREX_CATALOG]


def parse_binance_exchange_info(payload: dict[str, Any]) -> list[AssetInfo]:
    """Extrae pares USDT activos (status=TRADING) de GET /api/v3/exchangeInfo."""
    known_names = {a.symbol: a.display_name for a in DEFAULT_CRYPTO_CATALOG}
    symbols = payload.get("symbols") or []
    out: list[AssetInfo] = []
    seen: set[str] = set()
    for item in symbols:
        if not isinstance(item, dict):
            continue
        if item.get("status") != "TRADING" or item.get("quoteAsset") != "USDT":
            continue
        sym = str(item.get("symbol", "")).upper()
        base = str(item.get("baseAsset", "")).upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        display = known_names.get(sym, f"{base} / USDT")
        out.append(AssetInfo(sym, MarketType.CRYPTO, display, (base.lower(), "cripto", "binance")))
    # Priorizar los populares primero y luego orden alfabético
    popular_order = {a.symbol: i for i, a in enumerate(DEFAULT_CRYPTO_CATALOG)}
    out.sort(key=lambda a: (popular_order.get(a.symbol, 9999), a.symbol))
    return out


async def fetch_binance_usdt_catalog(
    rest_base_url: str = "https://api.binance.com",
    *,
    http_get_json: HttpGetJson | None = None,
) -> list[AssetInfo]:
    """Descarga en vivo el catálogo completo de pares USDT activos en Binance."""
    fetcher = http_get_json or _default_http_get_json
    url = f"{rest_base_url.rstrip('/')}/api/v3/exchangeInfo"
    payload = await fetcher(url, None)
    parsed = parse_binance_exchange_info(payload)
    return parsed if parsed else list(DEFAULT_CRYPTO_CATALOG)


def fetch_full_catalog_sync(rest_base_url: str = "https://api.binance.com") -> list[AssetInfo]:
    """Helper síncrono para hilo secundario: combina Binance en vivo + Forex/Metales."""
    try:
        crypto = asyncio.run(fetch_binance_usdt_catalog(rest_base_url))
    except Exception:
        crypto = list(DEFAULT_CRYPTO_CATALOG)
    return [*crypto, *FOREX_CATALOG]


def search_assets(
    catalog: Sequence[AssetInfo],
    query: str,
    *,
    market_filter: MarketType | None = None,
    limit: int = 40,
) -> list[AssetInfo]:
    """Busca activos por símbolo, nombre o palabra clave (en español o inglés)."""
    q = query.strip().lower().replace("/", "")
    pool = [a for a in catalog if market_filter is None or a.market is market_filter]
    if not q:
        return pool[:limit]

    exact: list[AssetInfo] = []
    prefix: list[AssetInfo] = []
    contains: list[AssetInfo] = []

    for asset in pool:
        sym_l = asset.symbol.lower()
        name_l = asset.display_name.lower()
        kw_match = any(q in k for k in asset.keywords)
        if sym_l == q or sym_l == f"{q}usdt":
            exact.append(asset)
        elif sym_l.startswith(q) or name_l.startswith(q):
            prefix.append(asset)
        elif q in sym_l or q in name_l or kw_match:
            contains.append(asset)

    return [*exact, *prefix, *contains][:limit]


def resolve_custom_symbol(
    raw: str,
    catalog: Sequence[AssetInfo] = (),
    preferred_market: MarketType | None = None,
) -> AssetInfo | None:
    """Resuelve texto libre a un AssetInfo (encuentra en catálogo o deduce Cripto/Forex)."""
    cleaned = raw.strip().upper().replace(" ", "")
    if not cleaned:
        return None
    compact = cleaned.replace("/", "")

    for asset in catalog:
        if asset.symbol.upper() == compact:
            return asset
    if not compact.endswith("USDT"):
        for asset in catalog:
            if asset.symbol.upper() == f"{compact}USDT":
                return asset

    # Detectar si parece par Forex de 6 letras (ej. EURUSD, USDMXN)
    if len(compact) == 6 and compact[:3] in _FOREX_CURRENCIES and compact[3:] in _FOREX_CURRENCIES:
        return AssetInfo(compact, MarketType.FOREX, f"{compact[:3]} / {compact[3:]}")

    if preferred_market is MarketType.FOREX:
        return AssetInfo(compact, MarketType.FOREX, compact)

    # Por defecto en Cripto agregamos USDT si el usuario escribió solo 'SOL' o 'WIF'
    sym = compact if compact.endswith(("USDT", "USDC", "BUSD", "BTC", "ETH")) else f"{compact}USDT"
    return AssetInfo(sym, MarketType.CRYPTO, f"{sym} (personalizado)")
