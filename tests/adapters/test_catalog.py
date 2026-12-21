"""Pruebas del catálogo dinámico de activos, resolución libre, metales y favoritos SQLite."""

from __future__ import annotations

from pathlib import Path

from trader.adapters.feeds.catalog import (
    default_catalog,
    parse_binance_exchange_info,
    resolve_custom_symbol,
    search_assets,
)
from trader.adapters.feeds.yahoo_forex import to_yahoo_forex_ticker
from trader.adapters.storage.sqlite import SqliteStorageRepository
from trader.domain.models import MarketType


def test_search_assets_by_symbol_name_and_spanish_keywords() -> None:
    catalog = default_catalog()

    sol = search_assets(catalog, "sol")
    assert sol and sol[0].symbol == "SOLUSDT"

    oro = search_assets(catalog, "oro")
    assert any(a.symbol == "XAUUSD" and a.market is MarketType.FOREX for a in oro)

    yen = search_assets(catalog, "yen", market_filter=MarketType.FOREX)
    assert any(a.symbol == "USDJPY" for a in yen)
    assert all(a.market is MarketType.FOREX for a in yen)


def test_resolve_custom_symbol_crypto_and_forex() -> None:
    catalog = default_catalog()

    a1 = resolve_custom_symbol("wif", catalog)
    assert a1 is not None and a1.symbol == "WIFUSDT" and a1.market is MarketType.CRYPTO

    a2 = resolve_custom_symbol("usd/mxn", catalog)
    assert a2 is not None and a2.symbol == "USDMXN" and a2.market is MarketType.FOREX

    a3 = resolve_custom_symbol("SOL", catalog)
    assert a3 is not None and a3.symbol == "SOLUSDT" and a3.market is MarketType.CRYPTO


def test_parse_binance_exchange_info_filters_active_usdt() -> None:
    payload = {
        "symbols": [
            {"symbol": "BTCUSDT", "baseAsset": "BTC", "quoteAsset": "USDT", "status": "TRADING"},
            {"symbol": "WIFUSDT", "baseAsset": "WIF", "quoteAsset": "USDT", "status": "TRADING"},
            {"symbol": "OLDUSDT", "baseAsset": "OLD", "quoteAsset": "USDT", "status": "BREAK"},
            {"symbol": "ETHBTC", "baseAsset": "ETH", "quoteAsset": "BTC", "status": "TRADING"},
        ]
    }
    parsed = parse_binance_exchange_info(payload)
    assert [a.symbol for a in parsed] == ["BTCUSDT", "WIFUSDT"]


def test_yahoo_special_metal_tickers() -> None:
    assert to_yahoo_forex_ticker("XAUUSD") == "GC=F"
    assert to_yahoo_forex_ticker("XAGUSD") == "SI=F"
    assert to_yahoo_forex_ticker("USDJPY") == "USDJPY=X"


def test_sqlite_favorites_persist_across_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "favs.db"
    items = [("SOLUSDT", "crypto"), ("XAUUSD", "forex"), ("EURUSD", "forex")]

    with SqliteStorageRepository(db_path) as repo:
        repo.save_favorites(items)

    with SqliteStorageRepository(db_path) as reopened:
        assert reopened.load_favorites() == items
