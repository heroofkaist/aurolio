"""Provider-reported token usage and explicit list-price cost estimates."""
from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import Decimal, localcontext

MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class TokenUsage:
    uncached_input_tokens: int
    cache_write_5m_tokens: int
    cache_write_1h_tokens: int
    cache_read_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field.name} must be a non-negative integer")


@dataclass(frozen=True)
class PriceCard:
    provider: str
    model: str
    service_variant: str
    effective_date: str
    source_url: str
    uncached_input_usd_per_million: Decimal
    cache_write_5m_usd_per_million: Decimal
    cache_write_1h_usd_per_million: Decimal
    cache_read_usd_per_million: Decimal
    output_usd_per_million: Decimal

    def __post_init__(self) -> None:
        for name in ("provider", "model", "service_variant", "effective_date", "source_url"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")

        for field in fields(self):
            if not field.name.endswith("_usd_per_million"):
                continue
            rate = getattr(self, field.name)
            if not isinstance(rate, Decimal):
                raise TypeError(f"{field.name} must be a Decimal")
            if not rate.is_finite() or rate < 0:
                raise ValueError(f"{field.name} must be a finite non-negative Decimal")


def estimate_cost_usd(usage: TokenUsage, prices: PriceCard) -> Decimal:
    """Estimate list-price USD from explicit provider usage and price-card rates."""
    categories = (
        (usage.uncached_input_tokens, prices.uncached_input_usd_per_million),
        (usage.cache_write_5m_tokens, prices.cache_write_5m_usd_per_million),
        (usage.cache_write_1h_tokens, prices.cache_write_1h_usd_per_million),
        (usage.cache_read_tokens, prices.cache_read_usd_per_million),
        (usage.output_tokens, prices.output_usd_per_million),
    )
    nonzero = [(count, rate) for count, rate in categories if count and rate]
    if not nonzero:
        return Decimal(0)

    min_exponent = min(rate.as_tuple().exponent for _, rate in nonzero)
    max_adjusted = max(
        len(str(count)) - 1 + rate.adjusted()
        for count, rate in nonzero
    )
    precision = max(28, max_adjusted - min_exponent + len(str(len(nonzero))) + 2)

    with localcontext() as context:
        context.prec = precision
        token_cost = sum(
            (Decimal(count) * rate for count, rate in nonzero),
            Decimal(0),
        )
        return token_cost / MILLION
