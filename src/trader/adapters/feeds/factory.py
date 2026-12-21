"""Fábrica de conectores MarketFeed para alternar Cripto y Forex sin tocar domain/."""

from __future__ import annotations

from trader.adapters.feeds.binance import BinanceFeed, StatusCallback
from trader.adapters.feeds.mt5 import Mt5ForexFeed
from trader.adapters.feeds.twelvedata import TwelveDataForexFeed, load_env_value
from trader.adapters.feeds.yahoo_forex import YahooForexFeed
from trader.config import Settings
from trader.domain.models import MarketType
from trader.ports.feed import MarketFeed


def create_market_feed(
    market: MarketType,
    settings: Settings,
    *,
    on_status: StatusCallback | None = None,
    force_drop_after_s: float | None = None,
) -> MarketFeed:
    """Devuelve el adaptador MarketFeed correspondiente al mercado elegido."""
    if market is MarketType.CRYPTO:
        bcfg = settings.feeds.binance
        return BinanceFeed(
            rest_base_url=bcfg.rest_base_url,
            ws_base_url=bcfg.ws_base_url,
            backoff_base_s=bcfg.backoff_base_seconds,
            backoff_cap_s=bcfg.backoff_max_seconds,
            on_status=on_status,
            force_drop_after_s=force_drop_after_s,
        )

    fcfg = settings.feeds.forex
    provider = fcfg.provider.lower()
    if provider == "mt5":
        return Mt5ForexFeed()
    if provider == "twelvedata" and load_env_value("TWELVEDATA_API_KEY"):
        return TwelveDataForexFeed(
            rest_base_url=fcfg.rest_base_url,
            ws_base_url=fcfg.ws_base_url,
            backoff_base_s=settings.feeds.binance.backoff_base_seconds,
            backoff_cap_s=settings.feeds.binance.backoff_max_seconds,
            on_status=on_status,
        )
    # Fallback gratuito sin API key para que Forex (EURUSD/GBPUSD) funcione de inmediato
    return YahooForexFeed(on_status=on_status)
