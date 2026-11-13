import unittest
from decimal import Decimal

from tokenpilot.usage import PriceCard, TokenUsage, estimate_cost_usd


def make_prices(**overrides):
    fields = {
        "provider": "example",
        "model": "example-model",
        "service_variant": "direct-api",
        "effective_date": "2026-11-13",
        "source_url": "https://example.com/pricing",
        "uncached_input_usd_per_million": Decimal(1),
        "cache_write_5m_usd_per_million": Decimal(2),
        "cache_write_1h_usd_per_million": Decimal(3),
        "cache_read_usd_per_million": Decimal(4),
        "output_usd_per_million": Decimal(5),
    }
    fields.update(overrides)
    return PriceCard(**fields)


class UsageAccountingTests(unittest.TestCase):
    def test_usage_rejects_negative_or_non_integer_counts(self):
        fields = {
            "uncached_input_tokens": 0,
            "cache_write_5m_tokens": 0,
            "cache_write_1h_tokens": 0,
            "cache_read_tokens": 0,
            "output_tokens": 0,
        }
        for field, invalid in (
            ("uncached_input_tokens", -1),
            ("output_tokens", 1.5),
            ("cache_read_tokens", True),
        ):
            with (
                self.subTest(field=field, invalid=invalid),
                self.assertRaises(ValueError),
            ):
                TokenUsage(**{**fields, field: invalid})

    def test_price_card_rejects_negative_rates(self):
        with self.assertRaises(ValueError):
            make_prices(cache_read_usd_per_million=Decimal("-0.01"))

    def test_cost_prices_each_usage_category_separately(self):
        usage = TokenUsage(
            uncached_input_tokens=1,
            cache_write_5m_tokens=2,
            cache_write_1h_tokens=3,
            cache_read_tokens=4,
            output_tokens=5,
        )

        self.assertEqual(estimate_cost_usd(usage, make_prices()), Decimal("0.000055"))

    def test_cost_uses_decimal_for_large_token_counts(self):
        usage = TokenUsage(
            uncached_input_tokens=10**80,
            cache_write_5m_tokens=0,
            cache_write_1h_tokens=0,
            cache_read_tokens=0,
            output_tokens=0,
        )

        self.assertEqual(
            estimate_cost_usd(usage, make_prices(uncached_input_usd_per_million=Decimal(1))),
            Decimal("1E+74"),
        )

    def test_zero_usage_costs_zero(self):
        usage = TokenUsage(
            uncached_input_tokens=0,
            cache_write_5m_tokens=0,
            cache_write_1h_tokens=0,
            cache_read_tokens=0,
            output_tokens=0,
        )

        self.assertEqual(estimate_cost_usd(usage, make_prices()), Decimal(0))


if __name__ == "__main__":
    unittest.main()
