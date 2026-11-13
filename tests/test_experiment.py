import contextlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from tokenpilot.anthropic_agent import AgentAttempt, AgentRun, AnthropicAgentConfig
from tokenpilot.cli import main
from tokenpilot.costs import OptimizationCostLedger
from tokenpilot.experiment import (
    ExperimentConfig,
    load_experiment_config,
    run_experiment,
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
        report = run_experiment(config, factory, lambda answer, expected: answer == expected)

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

        report = run_experiment(config, broken_factory, lambda answer, expected: True)

        self.assertEqual(len(factory_calls), 4)
        self.assertEqual(report.standard.task_count, 2)
        self.assertEqual(report.optimized.task_count, 2)
        self.assertEqual(report.standard.successes, 0)
        self.assertFalse(report.net_savings_eligible)

    def test_index_build_failure_keeps_both_task_sets_in_the_report(self):
        (self.corpus / "alpha.md").write_text("answer: safe\n", encoding="utf-8")
        config = self.make_config()
        factory, _, _, _ = self.make_factory()

        report = run_experiment(config, factory, lambda answer, expected: answer == expected)

        self.assertEqual(report.standard.task_count, 2)
        self.assertEqual(report.optimized.task_count, 2)
        self.assertEqual(report.standard.successes, 2)
        self.assertEqual(report.optimized.successes, 0)
        self.assertTrue(all(outcome.error_code == "index_build_error" for outcome in report.optimized.outcomes))
        self.assertIn("index_build_failure", report.contamination_sources)

    def test_disabled_cache_usage_invalidates_savings(self):
        config = self.make_config(cache_condition="disabled")
        factory, _, _, _ = self.make_factory(cache_mismatch=True)

        report = run_experiment(config, factory, lambda answer, expected: answer == expected)

        self.assertFalse(report.net_savings_eligible)
        self.assertIn("cache_usage_when_disabled", report.contamination_sources)

    def test_savings_ineligible_when_optimized_arm_has_lower_success(self):
        config = self.make_config()
        factory, _, _, _ = self.make_factory(degrade_optimized=True)
        report = run_experiment(config, factory, lambda answer, expected: answer == expected)

        self.assertIsNotNone(report.execution_only_savings_usd)
        self.assertFalse(report.net_savings_eligible)
        self.assertIsNone(report.amortized_net_savings_per_task_usd)

    def test_missing_local_compute_rate_makes_net_savings_unavailable(self):
        config = self.make_config(local_rate=None)
        factory, _, _, _ = self.make_factory()
        report = run_experiment(config, factory, lambda answer, expected: answer == expected)

        self.assertIsNotNone(report.execution_only_savings_usd)
        self.assertFalse(report.net_savings_eligible)
        self.assertIsNone(report.amortized_net_savings_per_task_usd)

    def test_unmatched_cache_state_makes_savings_ineligible(self):
        config = self.make_config(cache_condition="warm")
        factory, _, _, _ = self.make_factory(cache_mismatch=True)
        report = run_experiment(config, factory, lambda answer, expected: answer == expected)

        self.assertFalse(report.net_savings_eligible)
        self.assertIsNone(report.amortized_net_savings_per_task_usd)
        self.assertIn("cache_state_mismatch", report.contamination_sources)

    def test_cold_cache_condition_rejects_warm_provider_state(self):
        config = self.make_config(cache_condition="cold")
        factory, _, _, _ = self.make_factory(cache_state="warm")

        report = run_experiment(config, factory, lambda answer, expected: answer == expected)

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

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["experiment", "--config", str(config_path), "--dry-run"])
        self.assertIn('"paid_api_requests_executed": false', output.getvalue())

        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "must-not-be-used"}),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            main(["experiment", "--config", str(config_path)])


if __name__ == "__main__":
    unittest.main()
