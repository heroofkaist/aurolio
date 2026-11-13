import contextlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tokenpilot.anthropic_agent import (
    AgentAttempt,
    AgentRun,
    AnthropicAgentConfig,
    AnthropicMessagesAgent,
)
from tokenpilot.budget import ExperimentBudgetGuard, ExperimentLimits
from tokenpilot.cli import main
from tokenpilot.costs import OptimizationCostLedger
from tokenpilot.experiment import (
    EXACT_MATCH_GRADER,
    ExperimentConfig,
    load_experiment_config,
    run_experiment,
    run_smoke,
)
from tokenpilot.pricing import load_price_card
from tokenpilot.snapshots import EnvironmentSnapshot
from tokenpilot.usage import (
    AnthropicUsageObservation,
    TokenUsage,
    estimate_cost_usd,
)

ROOT = Path(__file__).resolve().parents[1]
PRICES = load_price_card(ROOT / "config" / "pricing" / "anthropic-direct-2026-11-13.json")


class EnvironmentSnapshotTests(unittest.TestCase):
    def test_snapshot_materializes_equivalent_read_only_copies_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            corpus = root / "source"
            corpus.mkdir()
            (corpus / "guide.md").write_text("topic: guide\nanswer: safe\n", encoding="utf-8")
            snapshot = EnvironmentSnapshot.capture(corpus)
            standard = snapshot.materialize(root / "standard")
            optimized = snapshot.materialize(root / "optimized")

            self.assertEqual(snapshot.content_hash, EnvironmentSnapshot.capture(standard).content_hash)
            self.assertEqual(snapshot.content_hash, EnvironmentSnapshot.capture(optimized).content_hash)
            self.assertFalse(standard.joinpath("guide.md").stat().st_mode & 0o222)
            self.assertTrue(snapshot.verify(standard))

            standard.joinpath("guide.md").chmod(0o644)
            standard.joinpath("guide.md").write_text("changed", encoding="utf-8")
            self.assertFalse(snapshot.verify(standard))


class OptimizationCostLedgerTests(unittest.TestCase):
    def test_unknown_api_cost_and_local_rate_never_become_zero(self):
        ledger = OptimizationCostLedger()
        ledger.record_local("environment_initialization", 100.0, None)
        ledger.mark_not_applicable("indexing", "no index for this arm")
        ledger.record_api_attempt(
            "optimization_agent",
            usage=None,
            prices=PRICES,
            outcome="timeout",
            duration_ms=50.0,
            timed_out=True,
        )
        ledger.mark_not_applicable("validation", "not run")
        ledger.mark_not_applicable("ongoing", "not run")

        self.assertFalse(ledger.complete)
        self.assertIsNone(ledger.total_usd)
        self.assertEqual(ledger.attempts, 1)
        self.assertEqual(ledger.failures, 1)
        self.assertEqual(ledger.timeouts, 1)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        (self.corpus / "alpha.md").write_text(
            "topic: alpha\nanswer: safe\n", encoding="utf-8"
        )
        (self.corpus / "beta.md").write_text(
            "topic: beta\nanswer: safe\n", encoding="utf-8"
        )
        self.tasks_path = self.root / "tasks.json"
        self.tasks_path.write_text(
            json.dumps(
                [
                    {"id": "task-alpha", "question": "alpha", "expected": "safe"},
                    {"id": "task-beta", "question": "beta", "expected": "safe"},
                ]
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_config(self, *, cache_condition="disabled", local_rate=Decimal("2.00")):
        cache_enabled = cache_condition != "disabled"
        return ExperimentConfig(
            corpus_path=self.corpus,
            tasks_path=self.tasks_path,
            price_card=PRICES,
            agent_config=AnthropicAgentConfig(
                model="claude-haiku-4-5",
                max_tokens=128,
                system_prompt="Use the provided tools to answer.",
                cache_enabled=cache_enabled,
                cache_ttl="5m" if cache_enabled else None,
                max_turns=4,
                max_retries=1,
            ),
            task_ids=("task-alpha", "task-beta"),
            grader_version="exact-match-v1",
            cache_condition=cache_condition,
            expected_reuse_runs=4,
            local_compute_usd_per_hour=local_rate,
        )

    def make_budget_guard(self, **overrides):
        values = {
            "budget_usd": Decimal("0.50"),
            "max_requests": 4,
            "max_input_tokens": 4096,
            "max_output_tokens": 512,
            "max_retries": 0,
            "max_duration_seconds": 120,
        }
        values.update(overrides)
        return ExperimentBudgetGuard(
            ExperimentLimits(**values),
            PRICES,
            clock=lambda: 10.0,
        )

    def make_factory(
        self, *, degrade_optimized=False, cache_mismatch=False, cache_state=None
    ):
        received_configs = []
        observed_contents = []
        prompts = []

        class FakeAgent:
            def __init__(self, executor, optimized):
                self.executor = executor
                self.optimized = optimized

            def run(self, task_id, prompt):
                prompts.append((self.optimized, task_id, prompt))
                files = self.executor.execute("search_files", {"query": prompt})["files"]
                content = self.executor.execute("read_file", {"filename": files[0]})["content"]
                observed_contents.append(content)
                state = cache_state or (
                    ("warm" if not self.optimized else "cold")
                    if cache_mismatch
                    else "disabled"
                )
                usage = TokenUsage(
                    uncached_input_tokens=10 if not self.optimized else 5,
                    cache_write_5m_tokens=1 if state == "cold" else 0,
                    cache_write_1h_tokens=0,
                    cache_read_tokens=1 if state == "warm" else 0,
                    output_tokens=1,
                )
                observation = AnthropicUsageObservation(
                    usage.uncached_input_tokens,
                    usage.output_tokens,
                    usage.cache_read_tokens,
                    usage.cache_write_5m_tokens,
                    usage.cache_write_1h_tokens,
                    state,
                )
                attempt = AgentAttempt(
                    attempt_number=1,
                    outcome="success",
                    duration_ms=1.0,
                    error_type=None,
                    status_code=None,
                    timed_out=False,
                    request_id="msg_fake",
                    model="claude-haiku-4-5",
                    stop_reason="end_turn",
                    usage=usage,
                    usage_observation=observation,
                    estimated_cost_usd=estimate_cost_usd(usage, PRICES),
                )
                answer = "wrong" if self.optimized and degrade_optimized else "safe"
                return AgentRun(
                    task_id=task_id,
                    answer=answer,
                    attempts=(attempt,),
                    tool_calls=2,
                    elapsed_ms=10.0,
                    error_code=None,
                    tool_time_ms=2.0,
                )

        def factory(agent_config, price_card, tools):
            received_configs.append((agent_config, price_card))
            matching_files = tools.execute("search_files", {"query": "alpha"})["files"]
            optimized = len(matching_files) == 1
            return FakeAgent(tools, optimized)

        return factory, received_configs, observed_contents, prompts

    def test_arms_use_same_snapshot_settings_tasks_and_hide_expected_answers(self):
        config = self.make_config()
        factory, received, contents, prompts = self.make_factory()
        report = run_experiment(config, factory, EXACT_MATCH_GRADER)

        self.assertEqual(report.standard.snapshot_hash, report.optimized.snapshot_hash)
        self.assertEqual(report.task_ids, config.task_ids)
        self.assertEqual(report.standard.task_count, 2)
        self.assertEqual(report.optimized.task_count, 2)
        self.assertTrue(all(settings[0] == config.agent_config for settings in received))
        self.assertTrue(all(price == PRICES for _, price in received))
        self.assertEqual(len(prompts), 4)
        self.assertTrue(all("answer:" not in content for content in contents))
        self.assertEqual(report.standard.successes, report.optimized.successes)
        self.assertTrue(report.net_savings_eligible)
        self.assertIsNotNone(report.standard_lifecycle_ledger.total_usd)
        self.assertIsNotNone(report.optimization_ledger.total_usd)
        self.assertIn("ongoing", report.optimization_ledger.to_dict()["categories"])
        report_data = report.to_dict()
        self.assertEqual(report_data["optimized"]["tasks"][0]["usage"]["output_tokens"], 1)
        self.assertEqual(
            report_data["optimized"]["tasks"][0]["attempt_details"][0]["is_retry"],
            False,
        )
        self.assertEqual(report_data["pricing"]["pricing_version"], PRICES.pricing_version)
        self.assertIsNotNone(report_data["incremental_optimization_overhead_usd"])
        expected_net = (
            report.execution_only_savings_usd
            - (
                report.optimized_lifecycle_cost_usd
                - report.standard_lifecycle_cost_usd
            )
            / config.expected_reuse_runs
        ) / len(config.task_ids)
        self.assertEqual(report.amortized_net_savings_per_task_usd, expected_net)

    def test_failed_agent_initialization_does_not_skip_tasks(self):
        config = self.make_config()
        factory_calls = []

        def broken_factory(agent_config, price_card, tools):
            factory_calls.append((agent_config, price_card, tools))
            raise RuntimeError("offline test failure")

        report = run_experiment(config, broken_factory, EXACT_MATCH_GRADER)

        self.assertEqual(len(factory_calls), 4)
        self.assertEqual(report.standard.task_count, 2)
        self.assertEqual(report.optimized.task_count, 2)
        self.assertEqual(report.standard.successes, 0)
        self.assertFalse(report.net_savings_eligible)

    def test_index_build_failure_keeps_both_task_sets_in_the_report(self):
        (self.corpus / "alpha.md").write_text("answer: safe\n", encoding="utf-8")
        config = self.make_config()
        factory, _, _, _ = self.make_factory()

        report = run_experiment(config, factory, EXACT_MATCH_GRADER)

        self.assertEqual(report.standard.task_count, 2)
        self.assertEqual(report.optimized.task_count, 2)
        self.assertEqual(report.standard.successes, 2)
        self.assertEqual(report.optimized.successes, 0)
        self.assertTrue(all(outcome.error_code == "index_build_error" for outcome in report.optimized.outcomes))
        self.assertTrue(
            all(outcome.execution_status == "not_run" for outcome in report.optimized.outcomes)
        )
        self.assertIn("index_build_failure", report.contamination_sources)

    def test_disabled_cache_usage_invalidates_savings(self):
        config = self.make_config(cache_condition="disabled")
        factory, _, _, _ = self.make_factory(cache_mismatch=True)

        report = run_experiment(config, factory, EXACT_MATCH_GRADER)

        self.assertFalse(report.net_savings_eligible)
        self.assertIn("cache_usage_when_disabled", report.contamination_sources)

    def test_savings_ineligible_when_optimized_arm_has_lower_success(self):
        config = self.make_config()
        factory, _, _, _ = self.make_factory(degrade_optimized=True)
        report = run_experiment(config, factory, EXACT_MATCH_GRADER)

        self.assertIsNotNone(report.execution_only_savings_usd)
        self.assertFalse(report.net_savings_eligible)
        self.assertIsNone(report.amortized_net_savings_per_task_usd)

    def test_missing_local_compute_rate_makes_net_savings_unavailable(self):
        config = self.make_config(local_rate=None)
        factory, _, _, _ = self.make_factory()
        report = run_experiment(config, factory, EXACT_MATCH_GRADER)

        self.assertIsNotNone(report.execution_only_savings_usd)
        self.assertFalse(report.net_savings_eligible)
        self.assertIsNone(report.amortized_net_savings_per_task_usd)

    def test_unmatched_cache_state_makes_savings_ineligible(self):
        config = self.make_config(cache_condition="warm")
        factory, _, _, _ = self.make_factory(cache_mismatch=True)
        report = run_experiment(config, factory, EXACT_MATCH_GRADER)

        self.assertFalse(report.net_savings_eligible)
        self.assertIsNone(report.amortized_net_savings_per_task_usd)
        self.assertIn("cache_state_mismatch", report.contamination_sources)

    def test_cold_cache_condition_rejects_warm_provider_state(self):
        config = self.make_config(cache_condition="cold")
        factory, _, _, _ = self.make_factory(cache_state="warm")

        report = run_experiment(config, factory, EXACT_MATCH_GRADER)

        self.assertFalse(report.net_savings_eligible)
        self.assertIn("cache_condition_mismatch", report.contamination_sources)

    def test_cache_enabled_configuration_must_match_condition(self):
        config = self.make_config()
        disabled = AnthropicAgentConfig(
            model=config.agent_config.model,
            max_tokens=config.agent_config.max_tokens,
            system_prompt=config.agent_config.system_prompt,
        )

        with self.assertRaises(ValueError):
            replace(config, agent_config=disabled, cache_condition="cold")

    def test_versioned_config_dry_run_and_confirmation_guard_make_no_live_request(self):
        config_path = ROOT / "config" / "experiments" / "synthetic-two-arm.json"
        config = load_experiment_config(config_path, project_root=ROOT)
        self.assertEqual(config.agent_config.model, "claude-haiku-4-5")
        self.assertEqual(config.trial_count, 2)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["experiment", "--config", str(config_path), "--dry-run"])
        self.assertIn('"paid_api_requests_executed": false', output.getvalue())
        self.assertIn('"trial_count": 2', output.getvalue())

        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "must-not-be-used"}),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            main(["experiment", "--config", str(config_path)])

    def test_live_cli_rejects_missing_limits_before_constructing_client(self):
        config_path = ROOT / "config" / "experiments" / "synthetic-two-arm.json"
        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "offline-test-key"}),
            patch("tokenpilot.cli.create_live_client") as create_client,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            main(
                [
                    "experiment",
                    "--config",
                    str(config_path),
                    "--confirm-paid",
                ]
            )

        create_client.assert_not_called()

    def test_anthropic_smoke_config_is_single_task_cache_disabled_and_bounded(self):
        config_path = ROOT / "config" / "experiments" / "anthropic-smoke.json"
        config = load_experiment_config(config_path, project_root=ROOT)

        self.assertEqual(len(config.task_ids), 1)
        self.assertEqual(config.cache_condition, "disabled")
        self.assertFalse(config.agent_config.cache_enabled)
        self.assertTrue(config.telemetry_enabled)
        self.assertEqual(config.agent_config.max_retries, 0)
        self.assertEqual(config.safety_limits.budget_usd, Decimal("0.50"))
        self.assertEqual(config.safety_limits.max_requests, 4)
        self.assertEqual(config.safety_limits.max_output_tokens, 512)
        self.assertEqual(config.safety_limits.max_duration_seconds, 120)

    def test_experiment_config_can_opt_in_to_tool_output_compaction(self):
        source = json.loads(
            (ROOT / "config" / "experiments" / "synthetic-two-arm.json").read_text(
                encoding="utf-8"
            )
        )
        source["agent"]["compact_tool_outputs"] = True
        config_path = self.root / "compact-experiment.json"
        config_path.write_text(json.dumps(source), encoding="utf-8")

        config = load_experiment_config(config_path, project_root=ROOT)

        self.assertTrue(config.agent_config.compact_tool_outputs)

    def test_smoke_cli_preview_is_offline_and_live_mode_requires_confirmation(self):
        config_path = ROOT / "config" / "experiments" / "anthropic-smoke.json"
        preview = io.StringIO()
        with (
            patch("tokenpilot.cli.create_live_client") as create_client,
            contextlib.redirect_stdout(preview),
        ):
            main(["smoke", "--config", str(config_path), "--dry-run"])
        self.assertIn('"experiment": "anthropic-smoke"', preview.getvalue())
        self.assertIn('"paid_api_requests_executed": false', preview.getvalue())
        self.assertIn('"config_sha256":', preview.getvalue())
        self.assertIn('"system_prompt_sha256":', preview.getvalue())
        self.assertNotIn("Answer the question using only", preview.getvalue())
        create_client.assert_not_called()

        errors = io.StringIO()
        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "offline-test-key"}),
            patch("tokenpilot.cli.create_live_client") as create_client,
            contextlib.redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            main(["smoke", "--config", str(config_path)])
        self.assertIn("--confirm-paid", errors.getvalue())
        create_client.assert_not_called()

    def test_smoke_report_requires_tool_use_complete_usage_and_serializes(self):
        config = load_experiment_config(
            ROOT / "config" / "experiments" / "anthropic-smoke.json",
            project_root=ROOT,
        )
        config = replace(
            config,
            agent_config=replace(config.agent_config, compact_tool_outputs=True),
        )
        class FakeMessages:
            def __init__(self):
                self.requests = []
                self.count_requests = []
                self.responses = [
                    SimpleNamespace(
                        id="msg_tool",
                        model="claude-haiku-4-5",
                        content=[
                            {
                                "type": "tool_use",
                                "id": "tool-1",
                                "name": "list_files",
                                "input": {},
                            }
                        ],
                        stop_reason="tool_use",
                        usage={"input_tokens": 20, "output_tokens": 3},
                    ),
                    SimpleNamespace(
                        id="msg_final",
                        model="claude-haiku-4-5",
                        content=[{"type": "text", "text": "10 MiB"}],
                        stop_reason="end_turn",
                        usage={"input_tokens": 30, "output_tokens": 4},
                    ),
                ]

            def count_tokens(self, **request):
                self.count_requests.append(request)
                return SimpleNamespace(input_tokens=100 + len(self.count_requests))

            def create(self, **request):
                self.requests.append(request)
                return self.responses.pop(0)

        fake_messages = FakeMessages()
        client = SimpleNamespace(messages=fake_messages)
        guard = self.make_budget_guard()

        def factory(agent_config, price_card, tools):
            return AnthropicMessagesAgent(
                agent_config,
                price_card,
                tools,
                client=client,
                budget_guard=guard,
            )

        result = run_smoke(
            config,
            factory,
            EXACT_MATCH_GRADER,
            budget_guard=guard,
        )

        self.assertTrue(result["validation"]["passed"], result)
        self.assertTrue(result["validation"]["tool_executed"])
        self.assertTrue(result["validation"]["usage_complete"])
        self.assertTrue(result["validation"]["cost_estimated"])
        self.assertTrue(result["validation"]["errors_handled"])
        self.assertEqual(result["task"]["tasks"][0]["tool_calls"], 1)
        self.assertEqual(len(fake_messages.count_requests), 2)
        self.assertEqual(len(fake_messages.requests), 2)
        self.assertEqual(guard.to_dict()["requests_used"], 4)
        self.assertEqual(result["task"]["tool_events"][0]["tool_name"], "list_files")
        self.assertGreater(
            result["task"]["tool_output_compaction"]["bytes_saved"],
            0,
        )
        self.assertNotIn("10 MiB", json.dumps(result["task"]["tool_events"]))
        self.assertEqual(json.loads(json.dumps(result))["actual_provider_billing_usd"], None)

    def test_experiment_report_serializes_only_sanitized_opt_in_tool_telemetry(self):
        config = replace(self.make_config(), telemetry_enabled=True)
        factory, _, _, _ = self.make_factory()

        report = run_experiment(
            config,
            factory,
            EXACT_MATCH_GRADER,
        )
        report_data = report.to_dict()
        standard = report_data["standard"]

        self.assertTrue(report_data["telemetry_enabled"])
        self.assertGreater(standard["telemetry"]["tool_events"], 0)
        self.assertGreater(standard["telemetry"]["files_read"], 0)
        self.assertTrue(
            all(
                len(event["arguments_sha256"]) == 64
                for event in standard["tool_events"]
            )
        )
        self.assertNotIn("answer:", json.dumps(standard["tool_events"]))
        self.assertNotIn("safe", json.dumps(standard["tool_events"]))

    def test_report_labels_list_price_and_serializes_shared_budget_guard(self):
        config = self.make_config()
        factory, _, _, _ = self.make_factory()
        guard = self.make_budget_guard()

        report = run_experiment(
            config,
            factory,
            EXACT_MATCH_GRADER,
            budget_guard=guard,
        )
        serialized = report.to_dict()

        self.assertEqual(serialized["billing_basis"], "estimated_list_price")
        self.assertIsNone(serialized["actual_provider_billing_usd"])
        self.assertEqual(serialized["budget"]["budget_usd"], "0.50")
        self.assertEqual(serialized["budget"]["requests_used"], 0)

    def test_pre_stopped_guard_marks_each_task_not_run_in_both_arms(self):
        config = self.make_config()
        factory, _, _, _ = self.make_factory()
        guard = self.make_budget_guard()
        reservation = guard.reserve_token_count()
        guard.stop_unknown(reservation, "preexisting")

        report = run_experiment(
            config,
            factory,
            EXACT_MATCH_GRADER,
            budget_guard=guard,
        )

        for arm in (report.standard, report.optimized):
            self.assertEqual(arm.task_count, 2)
            self.assertEqual(
                [outcome.execution_status for outcome in arm.outcomes],
                ["not_run", "not_run"],
            )
        self.assertFalse(report.net_savings_eligible)

    def test_safety_limits_require_the_matching_guard_before_any_agent_creation(self):
        guard = self.make_budget_guard(max_retries=1)
        config = replace(self.make_config(), safety_limits=guard.limits)
        factory_calls = []

        def factory(*args):
            factory_calls.append(args)
            raise AssertionError("guard validation must happen before agent creation")

        with self.assertRaisesRegex(ValueError, "matching budget_guard"):
            run_experiment(
                config,
                factory,
                EXACT_MATCH_GRADER,
            )

        self.assertEqual(factory_calls, [])

    def test_configured_grader_version_must_match_the_grader_used(self):
        config = self.make_config()
        factory, _, _, _ = self.make_factory()

        def custom_grader(answer, expected):
            return answer == expected

        custom_grader.version = "different-grader-v2"
        with self.assertRaisesRegex(ValueError, "grader version"):
            run_experiment(config, factory, custom_grader)

    def test_multiple_trials_alternate_arm_order_and_keep_trial_outcomes_separate(self):
        config = replace(self.make_config(), trial_count=2, telemetry_enabled=True)
        factory, _, _, prompts = self.make_factory()

        report = run_experiment(config, factory, EXACT_MATCH_GRADER)
        serialized = report.to_dict()

        self.assertEqual(report.standard.task_count, 4)
        self.assertEqual(report.optimized.task_count, 4)
        self.assertEqual(
            serialized["trials"],
            [
                {"trial_index": 1, "order": ["standard", "optimized"]},
                {"trial_index": 2, "order": ["optimized", "standard"]},
            ],
        )
        self.assertEqual(
            [arm for arm, _, _ in prompts],
            [False, False, True, True, True, True, False, False],
        )
        self.assertEqual(
            [task["trial_index"] for task in serialized["standard"]["tasks"]],
            [1, 1, 2, 2],
        )
        event_ids = [
            event["event_id"]
            for arm in (serialized["standard"], serialized["optimized"])
            for event in arm["tool_events"]
        ]
        self.assertEqual(len(event_ids), len(set(event_ids)))


if __name__ == "__main__":
    unittest.main()
