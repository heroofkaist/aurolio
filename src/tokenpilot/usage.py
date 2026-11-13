"""Provider-reported token usage and explicit list-price cost estimates."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from decimal import Decimal, localcontext
from typing import Any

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
    pricing_version: str = "unversioned"

    def __post_init__(self) -> None:
        for name in (
            "provider",
            "model",
            "service_variant",
            "effective_date",
            "source_url",
            "pricing_version",
        ):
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


@dataclass(frozen=True)
class AnthropicUsageObservation:
    uncached_input_tokens: int
    output_tokens: int
    cache_read_tokens: int | None
    cache_write_5m_tokens: int | None
    cache_write_1h_tokens: int | None
    cache_state: str
    missing_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("uncached_input_tokens", "output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in (
            "cache_read_tokens",
            "cache_write_5m_tokens",
            "cache_write_1h_tokens",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if self.cache_state not in {"disabled", "cold", "warm", "unknown"}:
            raise ValueError("cache_state must be disabled, cold, warm, or unknown")

    @property
    def complete(self) -> bool:
        return all(
            value is not None
            for value in (
                self.cache_read_tokens,
                self.cache_write_5m_tokens,
                self.cache_write_1h_tokens,
            )
        )

    def to_token_usage(self) -> TokenUsage | None:
        cache_read = self.cache_read_tokens
        write_5m = self.cache_write_5m_tokens
        write_1h = self.cache_write_1h_tokens
        if cache_read is None or write_5m is None or write_1h is None:
            return None
        return TokenUsage(
            uncached_input_tokens=self.uncached_input_tokens,
            cache_write_5m_tokens=write_5m,
            cache_write_1h_tokens=write_1h,
            cache_read_tokens=cache_read,
            output_tokens=self.output_tokens,
        )


def _usage_mapping(usage: Mapping[str, Any] | object) -> Mapping[str, Any]:
    if isinstance(usage, Mapping):
        return usage
    model_dump = getattr(usage, "model_dump", None)
    if not callable(model_dump):
        raise TypeError("usage must be a mapping or an SDK model with model_dump()")
    result = model_dump(exclude_none=True)
    if not isinstance(result, Mapping):
        raise TypeError("SDK usage model did not serialize to a mapping")
    return result


def _optional_count(mapping: Mapping[str, Any], key: str) -> int | None:
    if key not in mapping or mapping[key] is None:
        return None
    value = mapping[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def parse_anthropic_usage(
    usage: Mapping[str, Any] | object,
    *,
    cache_enabled: bool,
    cache_ttl: str | None = None,
) -> AnthropicUsageObservation:
    """Normalize documented Anthropic usage fields without assuming missing cache counts are zero."""
    data = _usage_mapping(usage)
    input_tokens = _optional_count(data, "input_tokens")
    output_tokens = _optional_count(data, "output_tokens")
    if input_tokens is None or output_tokens is None:
        raise ValueError("usage must include input_tokens and output_tokens")

    if cache_ttl not in {None, "5m", "1h"}:
        raise ValueError("cache_ttl must be None, '5m', or '1h'")

    cache_read = _optional_count(data, "cache_read_input_tokens")
    aggregate = _optional_count(data, "cache_creation_input_tokens")
    nested_raw = data.get("cache_creation")
    if nested_raw is not None and not isinstance(nested_raw, Mapping):
        raise ValueError("cache_creation must be a mapping when present")
    nested: Mapping[str, Any] = nested_raw if isinstance(nested_raw, Mapping) else {}
    write_5m = _optional_count(nested, "ephemeral_5m_input_tokens")
    write_1h = _optional_count(nested, "ephemeral_1h_input_tokens")

    if not cache_enabled:
        if any(value not in {None, 0} for value in (cache_read, aggregate, write_5m, write_1h)):
            raise ValueError("response reports cache usage when request caching was disabled")
        return AnthropicUsageObservation(
            input_tokens, output_tokens, 0, 0, 0, "disabled"
        )

    missing_fields: list[str] = []
    if cache_read is None:
        missing_fields.append("cache_read_input_tokens")

    if write_5m is not None and write_1h is not None:
        if aggregate is not None and aggregate != write_5m + write_1h:
            raise ValueError("cache_creation_input_tokens does not match TTL breakdown")
    elif cache_ttl is not None and (write_5m is not None or write_1h is not None):
        if cache_ttl == "5m":
            if write_1h not in {None, 0}:
                raise ValueError("1-hour cache usage conflicts with the configured 5-minute TTL")
            if write_5m is None:
                if aggregate is None:
                    missing_fields.append("cache_creation.ephemeral_5m_input_tokens")
                else:
                    write_5m = aggregate
            write_1h = 0
        else:
            if write_5m not in {None, 0}:
                raise ValueError("5-minute cache usage conflicts with the configured 1-hour TTL")
            if write_1h is None:
                if aggregate is None:
                    missing_fields.append("cache_creation.ephemeral_1h_input_tokens")
                else:
                    write_1h = aggregate
            write_5m = 0
        if aggregate is not None:
            known_total = (write_5m or 0) + (write_1h or 0)
            if write_5m is not None and write_1h is not None and aggregate != known_total:
                raise ValueError("cache_creation_input_tokens does not match the configured TTL")
    elif write_5m is None and write_1h is None and aggregate is not None and cache_ttl is not None:
        if cache_ttl == "5m":
            write_5m, write_1h = aggregate, 0
        else:
            write_5m, write_1h = 0, aggregate
    else:
        if write_5m is None:
            missing_fields.append("cache_creation.ephemeral_5m_input_tokens")
        if write_1h is None:
            missing_fields.append("cache_creation.ephemeral_1h_input_tokens")

    if (
        write_5m is not None
        and write_1h is not None
        and aggregate is not None
        and aggregate != write_5m + write_1h
    ):
        raise ValueError("cache_creation_input_tokens does not match TTL breakdown")

    if cache_read is not None and cache_read > 0:
        cache_state = "warm"
    elif cache_read is not None and write_5m is not None and write_1h is not None:
        cache_state = "cold"
    else:
        cache_state = "unknown"

    return AnthropicUsageObservation(
        input_tokens,
        output_tokens,
        cache_read,
        write_5m,
        write_1h,
        cache_state,
        tuple(dict.fromkeys(missing_fields)),
    )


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
