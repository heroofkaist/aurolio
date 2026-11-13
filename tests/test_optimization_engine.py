import json
import time
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from tokenpilot.optimization.engine import load_optimization_config, run_optimization

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "optimization" / "offline.json"


class OptimizationEngineTests(unittest.TestCase):
    def test_offline_run_selects_only_quality_preserving_validation_improvements(self):
        config = load_optimization_config(CONFIG, project_root=ROOT)
        report = run_optimization(config)

        self.assertEqual(report["measurement_type"], "offline_proxy")
        self.assertTrue(report["simulated"])
        self.assertFalse(report["paid_api_requests_executed"])
        self.assertIsNone(report["actual_provider_billing_usd"])
        self.assertIsNone(report["estimated_api_cost_usd"])
        self.assertIn("recorded deterministic fixture-agent tool execution", report["training_trace"]["event_source"])
        self.assertEqual(report["training_trace"]["tool_names"], ["read_file", "search_files"])
        self.assertEqual(
            set(report["training_task_ids"])
            & set(report["validation_task_ids"]),
            set(),
        )
        self.assertEqual(
            set(report["training_task_ids"])
            & set(report["holdout_task_ids"]),
            set(),
        )
        self.assertEqual(
            set(report["validation_task_ids"])
            & set(report["holdout_task_ids"]),
            set(),
        )
        self.assertGreaterEqual(len(report["candidates"]), 2)
        self.assertEqual(
            report["training_trace"]["completed_tasks"],
            len(report["training_task_ids"]) * report["optimization_iterations"],
        )
        self.assertEqual(report["optimization_iterations"], 2)
        self.assertEqual(report["iterations"][-1]["termination_reason"], "no_candidates")
        diagnosis_kinds = {item["kind"] for item in report["training_trace"]["diagnoses"]}
        self.assertNotIn("repeated_search", diagnosis_kinds)
        self.assertTrue(
            all(
                item["training_screen"]["response_consistent"]
                for item in report["candidate_evaluations"]
            )
        )
        self.assertEqual(len(report["accepted_candidates"]), 1)
        self.assertGreaterEqual(len(report["rejected_candidates"]), 1)
        self.assertEqual(report["rollback_count"], len(report["rejected_candidates"]))
        self.assertEqual(report["evaluations_used"], 9)
        self.assertEqual(report["validation"]["static_index"]["successes"], 2)
        self.assertLess(
            report["validation"]["static_index"]["input_token_proxy"],
            report["validation"]["baseline"]["input_token_proxy"],
        )
        self.assertTrue(report["validation"]["selected"]["quality_constraint_met"])
        self.assertEqual(
            report["holdout"]["evaluations"],
            1,
        )
        self.assertEqual(
            report["holdout"]["result"]["tasks"],
            len(report["holdout_task_ids"]),
        )
        self.assertGreaterEqual(report["optimization_overhead_ms"], 0)
        evidence = json.dumps(report["candidates"])
        for task_id in report["validation_task_ids"] + report["holdout_task_ids"]:
            self.assertNotIn(task_id, evidence)
        self.assertNotIn("_response_hashes", json.dumps(report))
        self.assertIsNone(report["cost_report"]["target_agent_api_cost_usd"])
        self.assertGreater(report["cost_report"]["rejected_candidate_evaluation_overhead_ms"], 0)
        expected_amortized_cost = (
            Decimal(report["cost_report"]["optimization_local_compute_usd_estimate"])
            / Decimal(config.expected_reuse_runs)
        )
        self.assertEqual(
            report["cost_report"]["amortized_optimization_local_compute_usd_per_reuse_run"],
            str(expected_amortized_cost),
        )
        self.assertIsNone(report["cost_report"]["expected_savings_usd"])

    def test_duration_limit_stops_before_holdout_after_expensive_validation(self):
        config = load_optimization_config(CONFIG, project_root=ROOT)
        config = replace(config, max_duration_seconds=1)
        evaluation_result = {
            "tasks": 2,
            "successes": 2,
            "success_rate": 1.0,
            "all_tasks_completed": True,
            "input_token_proxy": 100,
            "output_token_proxy": 10,
            "files_read": 2,
            "tool_calls_simulated": 4,
            "elapsed_ms": 1.0,
            "billed_usd": None,
        }
        calls = []

        def delayed_evaluation(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                time.sleep(1.05)
            return evaluation_result

        with patch(
            "tokenpilot.optimization.engine._evaluate",
            side_effect=delayed_evaluation,
        ):
            report = run_optimization(config)

        self.assertEqual(len(calls), 1)
        self.assertEqual(report["termination_reason"], "duration_limit")
        self.assertEqual(report["iterations"][0]["termination_reason"], "duration_limit")
        self.assertEqual(report["holdout"]["evaluations"], 0)
        self.assertIsNone(report["holdout"]["result"])
        self.assertTrue(all(item["status"] == "budget_stopped" for item in report["candidates"]))

    def test_local_compute_budget_stops_work_before_any_task_evaluation(self):
        config = load_optimization_config(CONFIG, project_root=ROOT)
        config = replace(config, max_local_compute_usd=Decimal(0))

        report = run_optimization(config)

        self.assertEqual(report["termination_reason"], "local_compute_budget")
        self.assertEqual(report["iterations"][0]["termination_reason"], "local_compute_budget")
        self.assertEqual(report["training_trace"]["tool_events"], 0)
        self.assertEqual(report["holdout"]["evaluations"], 0)
        self.assertTrue(report["cost_report"]["local_compute_budget_reached"])

    def test_optimizer_rejects_unimplemented_grader_versions(self):
        config = load_optimization_config(CONFIG, project_root=ROOT)

        with self.assertRaisesRegex(ValueError, "exact-match-v1"):
            replace(config, grader_version="always-pass-v2")

    def test_optimizer_rejects_iteration_limits_above_supported_maximum(self):
        config = load_optimization_config(CONFIG, project_root=ROOT)

        with self.assertRaisesRegex(ValueError, "maximum of 2"):
            replace(config, max_iterations=3)

    def test_second_iteration_evaluates_new_proposals_against_selected_environment(self):
        config = load_optimization_config(CONFIG, project_root=ROOT)
        first_iteration_diagnoses = []

        def replay_diagnoses(events):
            from tokenpilot.optimization.trace_analysis import diagnose_traces

            if not first_iteration_diagnoses:
                first_iteration_diagnoses.extend(diagnose_traces(events))
            return first_iteration_diagnoses

        with patch(
            "tokenpilot.optimization.engine.diagnose_traces",
            side_effect=replay_diagnoses,
        ):
            report = run_optimization(config)

        self.assertEqual(report["candidate_proposals"], 4)
        self.assertEqual(report["iterations"][1]["candidate_proposals"], 2)
        self.assertEqual(
            [item["status"] for item in report["candidate_evaluations"] if item["iteration"] == 2],
            ["rejected", "rejected"],
        )
        self.assertEqual(report["holdout"]["evaluations"], 1)

    def test_candidate_cannot_regress_successes_from_selected_validation(self):
        config = load_optimization_config(CONFIG, project_root=ROOT)
        config = replace(config, minimum_validation_success_rate=0.5)
        validation_results = iter(((1, 1000), (1, 500), (2, 400), (1, 300), (2, 300)))

        def fake_evaluation(_corpus_path, tasks, _index, **kwargs):
            task_count = len(tasks)
            if kwargs.get("grade") is False:
                return {
                    "tasks": task_count,
                    "successes": 0,
                    "success_rate": None,
                    "all_tasks_completed": True,
                    "input_token_proxy": 0,
                    "output_token_proxy": 0,
                    "files_read": 0,
                    "tool_calls": 0,
                    "tool_output_bytes": 0,
                    "tool_output_proxy_tokens": 0,
                    "tool_events": {},
                    "elapsed_ms": 1.0,
                    "agent_elapsed_ms": 1.0,
                    "_response_hashes": ["same"] * task_count,
                    "billed_usd": None,
                }
            successes, input_proxy = next(validation_results)
            return {
                "tasks": task_count,
                "successes": successes,
                "success_rate": successes / task_count,
                "all_tasks_completed": True,
                "input_token_proxy": input_proxy,
                "output_token_proxy": 1,
                "files_read": 0,
                "tool_calls": 0,
                "tool_output_bytes": 0,
                "tool_output_proxy_tokens": 0,
                "tool_events": {},
                "elapsed_ms": 1.0,
                "agent_elapsed_ms": 1.0,
                "_response_hashes": ["same"] * task_count,
                "billed_usd": None,
            }

        def fake_trace_summary(traces, _events, _expected_tasks):
            return {
                "tasks": len(traces),
                "all_tasks_completed": True,
                "input_token_proxy": 1000,
                "output_token_proxy": 0,
                "files_read": 0,
                "tool_calls": 0,
                "tool_output_bytes": 0,
                "tool_output_proxy_tokens": 0,
                "elapsed_ms": 1.0,
                "_response_hashes": ["same"] * len(traces),
            }

        with (
            patch(
                "tokenpilot.optimization.engine._evaluate",
                side_effect=fake_evaluation,
            ),
            patch(
                "tokenpilot.optimization.engine._trace_summary",
                side_effect=fake_trace_summary,
            ),
        ):
            report = run_optimization(config)

        navigation_result = next(
            result
            for result in report["candidate_evaluations"]
            if result["transform"] == "navigation_map"
        )
        self.assertEqual(navigation_result["status"], "rejected")
        self.assertFalse(navigation_result["quality_constraint_met"])
        self.assertEqual(report["validation"]["selected"]["successes"], 2)


if __name__ == "__main__":
    unittest.main()
