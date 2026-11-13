import json
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

from tokenpilot.pricing import load_price_card
from tokenpilot.usage import (
    AnthropicUsageObservation,
    TokenUsage,
    estimate_cost_usd,
    parse_anthropic_usage,
)


ROOT = Path(__file__).resolve().parents[1]
PRICE_FILE = ROOT / "config" / "pricing" / "anthropic-direct-2026-11-13.json"


class AnthropicUsageTests(unittest.TestCase):
    def test_normal_usage_without_cache_counts_is_complete_when_cache_is_disabled(self):
        usage = parse_anthropic_usage(
            {"input_tokens": 12, "output_tokens": 7},
            cache_enabled=False,
        )

        self.assertIsInstance(usage, AnthropicUsageObservation)
        self.assertEqual(
            usage.to_token_usage(),
            TokenUsage(
                uncached_input_tokens=12,
                cache_write_5m_tokens=0,
                cache_write_1h_tokens=0,
                cache_read_tokens=0,
                output_tokens=7,
            ),
        )
        self.assertTrue(usage.complete)
        self.assertEqual(usage.cache_state, "disabled")

    def test_cache_read_and_ttl_breakdown_map_to_separate_categories(self):
        usage = parse_anthropic_usage(
            {
                "input_tokens": 12,
                "output_tokens": 7,
                "cache_read_input_tokens": 11,
                "cache_creation_input_tokens": 30,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 13,
                    "ephemeral_1h_input_tokens": 17,
                },
            },
            cache_enabled=True,
        )

        self.assertEqual(
            usage.to_token_usage(),
            TokenUsage(12, 13, 17, 11, 7),
        )
        self.assertEqual(usage.cache_state, "warm")

    def test_aggregate_cache_creation_uses_configured_single_ttl(self):
        usage = parse_anthropic_usage(
            {
                "input_tokens": 12,
                "output_tokens": 7,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 4,
            },
            cache_enabled=True,
            cache_ttl="5m",
        )

        self.assertEqual(usage.to_token_usage(), TokenUsage(12, 4, 0, 0, 7))
        self.assertEqual(usage.cache_state, "cold")

    def test_cache_enabled_missing_counters_marks_cost_incomplete(self):
        usage = parse_anthropic_usage(
            {"input_tokens": 12, "output_tokens": 7},
            cache_enabled=True,
        )

        self.assertFalse(usage.complete)
        self.assertIsNone(usage.to_token_usage())
        self.assertIn("cache_read_input_tokens", usage.missing_fields)
        self.assertEqual(usage.cache_state, "unknown")

    def test_cache_creation_aggregate_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_anthropic_usage(
                {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 5,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 2,
                        "ephemeral_1h_input_tokens": 2,
                    },
                },
                cache_enabled=True,
            )

    def test_invalid_or_missing_required_token_counts_are_rejected(self):
        for value in (True, -1, 1.5, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_anthropic_usage(
                    {"input_tokens": value, "output_tokens": 1},
                    cache_enabled=False,
                )

        with self.assertRaises(ValueError):
            parse_anthropic_usage({"output_tokens": 1}, cache_enabled=False)

    def test_versioned_price_card_produces_exact_decimal_cost(self):
        prices = load_price_card(
            PRICE_FILE,
            expected_provider="anthropic",
            expected_model="claude-haiku-4-5",
        )
        usage = TokenUsage(1000, 100, 200, 300, 400)

        self.assertEqual(prices.pricing_version, "2026-11-13")
        self.assertEqual(estimate_cost_usd(usage, prices), Decimal("0.003555"))

    def test_price_card_model_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            load_price_card(PRICE_FILE, expected_model="claude-opus-4-1")

    def test_unsupported_price_card_schema_is_rejected(self):
        payload = {
            "schema_version": 2,
            "provider": "anthropic",
            "model": "claude-haiku-4-5",
            "service_variant": "direct-api-standard",
            "effective_date": "2026-11-13",
            "pricing_version": "2026-11-13",
            "source_url": "https://example.invalid/pricing",
            "rates_usd_per_million": {
                "uncached_input": "1.00",
                "cache_write_5m": "1.25",
                "cache_write_1h": "2.00",
                "cache_read": "0.10",
                "output": "5.00",
            },
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "prices.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_price_card(path)


if __name__ == "__main__":
    unittest.main()
