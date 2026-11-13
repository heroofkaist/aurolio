"""Versioned price-card loading and validation."""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .usage import PriceCard

_RATE_KEYS = {
    "uncached_input",
    "cache_write_5m",
    "cache_write_1h",
    "cache_read",
    "output",
}


def load_price_card(
    path: Path,
    *,
    expected_provider: str | None = None,
    expected_model: str | None = None,
) -> PriceCard:
    """Load a versioned price card with decimal-string USD/MTok rates."""
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("price card must be a JSON object")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise ValueError("unsupported price-card schema_version")

    rates = payload.get("rates_usd_per_million")
    if not isinstance(rates, dict):
        raise TypeError("rates_usd_per_million must be an object")
    if set(rates) != _RATE_KEYS:
        raise ValueError("price card must include exactly the five supported token rates")
    converted: dict[str, Decimal] = {}
    for key, value in rates.items():
        if not isinstance(value, str):
            raise TypeError(f"rates_usd_per_million.{key} must be a decimal string")
        try:
            converted[key] = Decimal(value)
        except InvalidOperation as error:
            raise ValueError(f"rates_usd_per_million.{key} is not a valid decimal") from error

    card = PriceCard(
        provider=payload["provider"],
        model=payload["model"],
        service_variant=payload["service_variant"],
        effective_date=payload["effective_date"],
        source_url=payload["source_url"],
        uncached_input_usd_per_million=converted["uncached_input"],
        cache_write_5m_usd_per_million=converted["cache_write_5m"],
        cache_write_1h_usd_per_million=converted["cache_write_1h"],
        cache_read_usd_per_million=converted["cache_read"],
        output_usd_per_million=converted["output"],
        pricing_version=payload["pricing_version"],
    )
    if expected_provider is not None and card.provider != expected_provider:
        raise ValueError(f"price card provider {card.provider!r} does not match {expected_provider!r}")
    if expected_model is not None and card.model != expected_model:
        raise ValueError(f"price card model {card.model!r} does not match {expected_model!r}")
    return card
