"""Reglas puras de ejecución y validación de órdenes simuladas (dominio sin I/O)."""

from trader.domain.trading.broker_rules import (
    BROKER_PROFILES,
    BrokerAccountRules,
    BrokerProfileSpec,
    InstrumentSpec,
    OrderValidationResult,
    SizedOrder,
    default_instrument_spec,
    profile_spec_for,
    round_sl_to_tick,
    validate_and_size_order,
)

__all__ = [
    "BROKER_PROFILES",
    "BrokerAccountRules",
    "BrokerProfileSpec",
    "InstrumentSpec",
    "OrderValidationResult",
    "SizedOrder",
    "default_instrument_spec",
    "profile_spec_for",
    "round_sl_to_tick",
    "validate_and_size_order",
]
