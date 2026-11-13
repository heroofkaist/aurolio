import unittest
from decimal import Decimal
from pathlib import Path

from tokenpilot.budget import (
    BudgetLimitExceeded,
    ExperimentBudgetGuard,
    ExperimentLimits,
)
from tokenpilot.pricing import load_price_card
from tokenpilot.usage import PriceCard, TokenUsage

ROOT = Path(__file__).resolve().parents[1]
PRICES = load_price_card(
    ROOT / "config" / "pricing" / "anthropic-direct-2026-11-13.json",
    expected_provider="anthropic",
    expected_model="claude-haiku-4-5",
)


def make_limits(**overrides):
    values = {
        "budget_usd": Decimal("0.50"),
        "max_requests": 4,
        "max_input_tokens": 4096,
        "max_output_tokens": 512,
        "max_retries": 0,
        "max_duration_seconds": 120,
    }
    values.update(overrides)
    return ExperimentLimits(**values)


class ExperimentBudgetGuardTests(unittest.TestCase):
    def test_token_count_request_reserves_conservative_input_exposure(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)

        reservation = guard.reserve_token_count()
        guard.complete_token_count(reservation)

        self.assertEqual(reservation.reserved_usd, Decimal("0.008192"))
        self.assertEqual(guard.to_dict()["requests_used"], 1)
        self.assertEqual(guard.to_dict()["reserved_list_price_usd"], "0.008192")
        self.assertFalse(guard.stopped)

    def test_token_count_completion_rejects_a_message_reservation(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)
        reservation = guard.reserve_message(1000)

        with self.assertRaises(ValueError):
            guard.complete_token_count(reservation)

    def test_stopping_before_send_releases_reservation_and_request_slot(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)
        reservation = guard.reserve_token_count()

        guard.stop_unsent(reservation, "token_count_unavailable")

        report = guard.to_dict()
        self.assertEqual(report["requests_used"], 0)
        self.assertEqual(report["reserved_list_price_usd"], "0")
        self.assertEqual(report["unknown_billing_requests"], 0)
        self.assertEqual(report["stop_reason"], "token_count_unavailable")

    def test_message_reservation_uses_twice_preflight_input_and_max_output(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)

        reservation = guard.reserve_message(1000)

        self.assertEqual(reservation.reserved_usd, Decimal("0.00456"))
        self.assertEqual(guard.to_dict()["requests_used"], 1)

    def test_request_limit_counts_token_count_and_message_calls_together(self):
        guard = ExperimentBudgetGuard(
            make_limits(max_requests=1), PRICES, clock=lambda: 10.0
        )
        count_reservation = guard.reserve_token_count()
        guard.complete_token_count(count_reservation)

        with self.assertRaises(BudgetLimitExceeded):
            guard.reserve_message(10)

        self.assertTrue(guard.stopped)
        self.assertEqual(guard.to_dict()["stop_reason"], "request_limit")
        self.assertEqual(guard.to_dict()["requests_used"], 1)

    def test_budget_rejects_unaffordable_reservation_before_counting_request(self):
        guard = ExperimentBudgetGuard(
            make_limits(budget_usd=Decimal("0.001")), PRICES, clock=lambda: 10.0
        )

        with self.assertRaises(BudgetLimitExceeded):
            guard.reserve_message(1000)

        self.assertEqual(guard.to_dict()["requests_used"], 0)
        self.assertEqual(guard.to_dict()["stop_reason"], "budget_limit")

    def test_unknown_message_billing_retains_reservation_and_stops(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)
        reservation = guard.reserve_message(1000)

        guard.stop_unknown(reservation, "timeout")

        self.assertTrue(guard.stopped)
        self.assertEqual(guard.to_dict()["reserved_list_price_usd"], "0.00456")
        self.assertEqual(guard.to_dict()["stop_reason"], "unknown_billing:timeout")

    def test_known_usage_settles_reservation_to_provider_usage_cost(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)
        reservation = guard.reserve_message(1000)

        guard.settle_message(
            reservation,
            TokenUsage(1000, 0, 0, 0, 10),
        )

        report = guard.to_dict()
        self.assertEqual(report["estimated_list_price_usd"], "0.00105")
        self.assertEqual(report["reserved_list_price_usd"], "0")
        self.assertFalse(guard.stopped)

    def test_actual_input_above_reserved_headroom_stops_future_requests(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)
        reservation = guard.reserve_message(1000)

        guard.settle_message(
            reservation,
            TokenUsage(3000, 0, 0, 0, 512),
        )

        self.assertTrue(guard.stopped)
        self.assertEqual(guard.to_dict()["stop_reason"], "reservation_exceeded")
        self.assertEqual(guard.to_dict()["estimated_list_price_usd"], "0.00556")

    def test_actual_usage_above_per_request_cap_stops_even_when_reserved(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)
        reservation = guard.reserve_message(4096)

        guard.settle_message(
            reservation,
            TokenUsage(4097, 0, 0, 0, 512),
        )

        self.assertTrue(guard.stopped)
        self.assertEqual(guard.to_dict()["stop_reason"], "token_limit_exceeded")

    def test_deadline_is_checked_before_reserving_another_request(self):
        now = [10.0]
        guard = ExperimentBudgetGuard(
            make_limits(max_duration_seconds=5), PRICES, clock=lambda: now[0]
        )
        now[0] = 15.0

        with self.assertRaises(BudgetLimitExceeded):
            guard.reserve_token_count()

        self.assertEqual(guard.to_dict()["stop_reason"], "duration_limit")
        self.assertEqual(guard.to_dict()["requests_used"], 0)

    def test_deadline_can_be_checked_between_local_tool_calls(self):
        now = [10.0]
        guard = ExperimentBudgetGuard(
            make_limits(max_duration_seconds=5), PRICES, clock=lambda: now[0]
        )
        guard.check_deadline()
        now[0] = 15.0

        with self.assertRaises(BudgetLimitExceeded):
            guard.check_deadline()

        self.assertEqual(guard.to_dict()["stop_reason"], "duration_limit")

    def test_invalid_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            make_limits(max_requests=0)
        with self.assertRaises(ValueError):
            make_limits(max_input_tokens=True)
        with self.assertRaises(ValueError):
            make_limits(budget_usd=Decimal("-0.01"))

    def test_component_tracking_and_release(self):
        guard = ExperimentBudgetGuard(make_limits(max_requests=5), PRICES, clock=lambda: 10.0)
        res_count = guard.reserve_token_count(component="researcher")
        guard.complete_token_count(res_count)
        res_msg = guard.reserve_message(100, component="researcher")

        self.assertEqual(guard.requests_by_component["researcher"], 2)
        self.assertEqual(guard.requests_by_component["agent"], 0)
        self.assertEqual(guard.to_dict()["requests_by_component"], {"researcher": 2, "agent": 0})

        guard.stop_unsent(res_msg, "context_too_large")
        self.assertEqual(guard.requests_by_component["researcher"], 1)
        self.assertEqual(guard.to_dict()["requests_by_component"]["researcher"], 1)

    def test_shared_guard_enforces_experiment_wide_request_limit_across_components(self):
        guard = ExperimentBudgetGuard(make_limits(max_requests=2), PRICES, clock=lambda: 10.0)
        agent_res = guard.reserve_message(50, component="agent")
        guard.settle_message(agent_res, TokenUsage(50, 0, 0, 0, 10))

        res_count = guard.reserve_token_count(component="researcher")
        guard.complete_token_count(res_count)

        self.assertEqual(guard.to_dict()["requests_used"], 2)
        with self.assertRaises(BudgetLimitExceeded) as ctx:
            guard.reserve_message(50, component="researcher")
        self.assertEqual(ctx.exception.reason, "request_limit")

        with self.assertRaises(BudgetLimitExceeded) as ctx_agent:
            guard.reserve_message(50, component="agent")
        self.assertEqual(ctx_agent.exception.reason, "request_limit")

    def test_shared_guard_unknown_billing_stops_all_components(self):
        guard = ExperimentBudgetGuard(make_limits(), PRICES, clock=lambda: 10.0)
        agent_res = guard.reserve_message(100, component="agent")
        guard.stop_unknown(agent_res, "timeout")

        self.assertTrue(guard.stopped)
        with self.assertRaises(BudgetLimitExceeded):
            guard.reserve_token_count(component="researcher")
        with self.assertRaises(BudgetLimitExceeded):
            guard.reserve_message(100, component="researcher")

    def test_remaining_budget_usd_property(self):
        guard = ExperimentBudgetGuard(make_limits(budget_usd=Decimal("1.00")), PRICES, clock=lambda: 10.0)
        self.assertEqual(guard.remaining_budget_usd, Decimal("1.00"))
        res = guard.reserve_message(1000, component="researcher")
        self.assertLess(guard.remaining_budget_usd, Decimal("1.00"))
        guard.settle_message(res, TokenUsage(1000, 0, 0, 0, 100))
        self.assertLess(guard.remaining_budget_usd, Decimal("1.00"))
        self.assertGreater(guard.remaining_budget_usd, Decimal("0.90"))

    def test_shared_guard_handles_different_model_prices_for_agent_and_researcher(self):
        agent_prices = PriceCard(
            provider="anthropic",
            model="claude-3-5-sonnet",
            service_variant="direct",
            effective_date="2026-11-13",
            source_url="https://example.invalid",
            uncached_input_usd_per_million=Decimal("3.00"),
            cache_write_5m_usd_per_million=Decimal("3.75"),
            cache_write_1h_usd_per_million=Decimal("6.00"),
            cache_read_usd_per_million=Decimal("0.30"),
            output_usd_per_million=Decimal("15.00"),
            pricing_version="v1",
        )
        researcher_prices = PriceCard(
            provider="anthropic",
            model="claude-haiku-4-5",
            service_variant="direct",
            effective_date="2026-11-13",
            source_url="https://example.invalid",
            uncached_input_usd_per_million=Decimal("1.00"),
            cache_write_5m_usd_per_million=Decimal("1.25"),
            cache_write_1h_usd_per_million=Decimal("2.00"),
            cache_read_usd_per_million=Decimal("0.10"),
            output_usd_per_million=Decimal("5.00"),
            pricing_version="v1",
        )
        guard = ExperimentBudgetGuard(
            make_limits(max_requests=4, budget_usd=Decimal("1.00")),
            agent_prices,
            component_prices={
                "agent": agent_prices,
                "researcher": researcher_prices,
            },
            clock=lambda: 10.0,
        )

        # 1. Researcher token count: uses researcher prices ($1/M)
        res_count = guard.reserve_token_count(component="researcher")
        # 2 * 4096 = 8192 tokens @ $1.00/M = 0.008192
        self.assertEqual(res_count.reserved_usd, Decimal("0.008192"))
        guard.complete_token_count(res_count)

        # 2. Researcher message: uses researcher prices ($1/M input, $5/M output)
        res_res_msg = guard.reserve_message(1000, component="researcher")
        # input: 2000 @ $1.00/M = 0.002, output: 512 @ $5.00/M = 0.00256 -> 0.00456
        self.assertEqual(res_res_msg.reserved_usd, Decimal("0.00456"))
        guard.settle_message(res_res_msg, TokenUsage(1000, 0, 0, 0, 100))
        # actual: 1000 @ $1.00/M = 0.001, 100 @ $5.00/M = 0.0005 -> 0.0015
        expected_res_cost = Decimal("0.0015")
        self.assertEqual(guard.estimated_list_price_by_component["researcher"], expected_res_cost)

        # 3. Agent message: uses agent prices ($3/M input, $15/M output)
        res_agent_msg = guard.reserve_message(1000, component="agent")
        # input: 2000 @ $3.00/M = 0.006, output: 512 @ $15.00/M = 0.00768 -> 0.01368
        self.assertEqual(res_agent_msg.reserved_usd, Decimal("0.01368"))
        guard.settle_message(res_agent_msg, TokenUsage(1000, 0, 0, 0, 100))
        # actual: 1000 @ $3.00/M = 0.003, 100 @ $15.00/M = 0.0015 -> 0.0045
        expected_agent_cost = Decimal("0.0045")
        self.assertEqual(guard.estimated_list_price_by_component["agent"], expected_agent_cost)

        # Total cost is sum of components without double counting
        total_cost = expected_res_cost + expected_agent_cost
        report = guard.to_dict()
        self.assertEqual(report["estimated_list_price_usd"], str(total_cost))
        self.assertEqual(report["requests_used"], 3)
        self.assertEqual(report["requests_by_component"], {"agent": 1, "researcher": 2})
        self.assertEqual(
            report["estimated_list_price_by_component"],
            {"agent": "0.0045", "researcher": "0.0015"},
        )


if __name__ == "__main__":
    unittest.main()
