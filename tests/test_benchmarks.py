"""Tests for Stage 5B benchmark evaluation harness with regression coverage."""
from __future__ import annotations

import unittest
from decimal import Decimal

from tokenpilot.benchmarks import (
    BenchmarkArm,
    BenchmarkOverhead,
    BenchmarkSuiteResult,
    BenchmarkTask,
    BenchmarkTaskResult,
    run_benchmark_comparison,
)


class BenchmarkHarnessTests(unittest.TestCase):
    def test_benchmark_task_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "task_id must be non-empty"):
            BenchmarkTask(task_id="", prompt="p", expected_answer="a", split="training")

        with self.assertRaisesRegex(ValueError, "invalid split"):
            BenchmarkTask(task_id="t1", prompt="p", expected_answer="a", split="invalid_split")

        task = BenchmarkTask(task_id="t1", prompt="p", expected_answer="a", split="training")
        self.assertEqual(task.task_id, "t1")
        self.assertEqual(task.split, "training")

    def test_benchmark_overhead_computation(self) -> None:
        overhead = BenchmarkOverhead(
            researcher_cost_usd=Decimal("0.05"),
            candidate_evaluation_cost_usd=Decimal("0.10"),
            local_compute_usd=Decimal("0.02"),
        )
        self.assertEqual(overhead.total_overhead_usd, Decimal("0.17"))

    def test_run_benchmark_comparison_validates_inputs(self) -> None:
        arm = BenchmarkArm(arm_id="baseline", description="baseline")
        task = BenchmarkTask(task_id="t1", prompt="p", expected_answer="a", split="training")

        with self.assertRaisesRegex(ValueError, "arms must not be empty"):
            run_benchmark_comparison([], [task], lambda a, t, idx: None)  # type: ignore[arg-type]

        with self.assertRaisesRegex(ValueError, "tasks must not be empty"):
            run_benchmark_comparison([arm], [], lambda a, t, idx: None)  # type: ignore[arg-type]

        with self.assertRaisesRegex(ValueError, "trials must be positive"):
            run_benchmark_comparison([arm], [task], lambda a, t, idx: None, trials=0)  # type: ignore[arg-type]

    def test_run_benchmark_comparison_three_arms_with_sealed_holdout_and_alternating_order(self) -> None:
        arms = [
            BenchmarkArm(arm_id="baseline", description="Raw baseline"),
            BenchmarkArm(arm_id="control_static_index", description="Deterministic Stage 4 index"),
            BenchmarkArm(arm_id="treatment_llm_researcher", description="LLM researcher optimized"),
        ]

        tasks = [
            BenchmarkTask(task_id="train_1", prompt="fix bug 1", expected_answer="diff1", split="training"),
            BenchmarkTask(task_id="val_1", prompt="fix bug 2", expected_answer="diff2", split="validation"),
            BenchmarkTask(task_id="holdout_1", prompt="fix bug 3", expected_answer="diff3", split="holdout"),
        ]

        eval_order: list[tuple[str, str, int]] = []

        def mock_evaluator(arm: BenchmarkArm, task: BenchmarkTask, trial_idx: int) -> BenchmarkTaskResult:
            eval_order.append((arm.arm_id, task.task_id, trial_idx))

            cost_map = {
                "baseline": Decimal("0.010"),
                "control_static_index": Decimal("0.007"),
                "treatment_llm_researcher": Decimal("0.005"),
            }
            token_map = {
                "baseline": 1000,
                "control_static_index": 700,
                "treatment_llm_researcher": 500,
            }
            return BenchmarkTaskResult(
                arm_id=arm.arm_id,
                task_id=task.task_id,
                split=task.split,
                trial_index=trial_idx,
                success=True,
                input_tokens=token_map[arm.arm_id],
                output_tokens=100,
                cost_usd=cost_map[arm.arm_id],
                elapsed_ms=120.0,
            )

        overheads = {
            "baseline": BenchmarkOverhead(),
            "control_static_index": BenchmarkOverhead(local_compute_usd=Decimal("0.001")),
            "treatment_llm_researcher": BenchmarkOverhead(
                researcher_cost_usd=Decimal("0.020"),
                candidate_evaluation_cost_usd=Decimal("0.015"),
                local_compute_usd=Decimal("0.002"),
            ),
        }

        suite_res = run_benchmark_comparison(
            arms=arms,
            tasks=tasks,
            evaluator_fn=mock_evaluator,
            overhead_by_arm=overheads,
            trials=2,
        )

        self.assertTrue(suite_res.holdout_sealed)
        self.assertEqual(set(suite_res.arms.keys()), {"baseline", "control_static_index", "treatment_llm_researcher"})

        # Verify holdout tasks were evaluated at the end after non-holdout
        holdout_calls = [c for c in eval_order if c[1] == "holdout_1"]
        non_holdout_calls = [c for c in eval_order if c[1] != "holdout_1"]
        self.assertEqual(len(holdout_calls), 3)  # 1 per arm
        self.assertEqual(len(non_holdout_calls), 12)  # 2 tasks * 3 arms * 2 trials
        self.assertEqual(eval_order[-3:], holdout_calls)

        # Summary check: split separation
        summary = suite_res.summary()
        self.assertTrue(summary["holdout_sealed"])

        arms_summary = summary["arms"]
        treatment_summary = arms_summary["treatment_llm_researcher"]
        self.assertIn("splits", treatment_summary)
        self.assertIn("training", treatment_summary["splits"])
        self.assertIn("validation", treatment_summary["splits"])
        self.assertIn("holdout", treatment_summary["splits"])

        self.assertEqual(treatment_summary["holdout"]["tasks_evaluated"], 1)
        self.assertEqual(treatment_summary["holdout"]["mean_cost_usd"], "0.005")

        # Amortization check on holdout
        amort = summary["amortization"]
        self.assertIn("treatment_llm_researcher", amort)
        treatment_amort = amort["treatment_llm_researcher"]
        self.assertTrue(treatment_amort["savings_eligible"])
        self.assertIsNone(treatment_amort["ineligibility_reason"])
        # delta = 0.010 - 0.005 = 0.005
        self.assertEqual(treatment_amort["delta_cost_per_run_usd"], "0.005")
        # overhead = 0.020 + 0.015 + 0.002 = 0.037
        # break_even = ceil(0.037 / 0.005) = 8
        self.assertEqual(treatment_amort["break_even_runs"], 8)

        # Check curve milestones
        curve = treatment_amort["curve"]
        curve_n1 = next(item for item in curve if item["downstream_runs"] == 1)
        self.assertEqual(curve_n1["net_savings_usd"], "-0.032")
        curve_n10 = next(item for item in curve if item["downstream_runs"] == 10)
        self.assertEqual(curve_n10["net_savings_usd"], "0.013")

    def test_regression_missing_costs(self) -> None:
        """Never calculate monetary savings or break-even from incomplete cost data."""
        suite_res = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="h1",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=1000,
                        output_tokens=100,
                        cost_usd=Decimal("0.010"),
                        elapsed_ms=100.0,
                    )
                ],
                "arm_missing_cost": [
                    BenchmarkTaskResult(
                        arm_id="arm_missing_cost",
                        task_id="h1",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=500,
                        output_tokens=50,
                        cost_usd=None,  # Missing cost!
                        elapsed_ms=50.0,
                    )
                ],
            },
            overhead_by_arm={"arm_missing_cost": BenchmarkOverhead(local_compute_usd=Decimal("0.01"))},
        )
        summary = suite_res.summary()
        arm_summary = summary["arms"]["arm_missing_cost"]
        self.assertTrue(arm_summary["splits"]["holdout"]["has_incomplete_cost"])
        self.assertIsNone(arm_summary["splits"]["holdout"]["mean_cost_usd"])

        amort = summary["amortization"]["arm_missing_cost"]
        self.assertFalse(amort["savings_eligible"])
        self.assertEqual(amort["ineligibility_reason"], "incomplete_cost_data")
        self.assertIsNone(amort["delta_cost_per_run_usd"])
        self.assertIsNone(amort["break_even_runs"])
        self.assertEqual(amort["curve"], [])

    def test_regression_failed_tasks(self) -> None:
        """Never calculate monetary savings from runs with failed tasks or errors."""
        suite_res = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="h1",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=1000,
                        output_tokens=100,
                        cost_usd=Decimal("0.010"),
                        elapsed_ms=100.0,
                    )
                ],
                "arm_with_error": [
                    BenchmarkTaskResult(
                        arm_id="arm_with_error",
                        task_id="h1",
                        split="holdout",
                        trial_index=1,
                        success=False,
                        input_tokens=200,
                        output_tokens=0,
                        cost_usd=None,
                        elapsed_ms=20.0,
                        error="ProviderTimeoutError",
                    )
                ],
            },
            overhead_by_arm={"arm_with_error": BenchmarkOverhead(local_compute_usd=Decimal("0.01"))},
        )
        summary = suite_res.summary()
        arm_holdout = summary["arms"]["arm_with_error"]["splits"]["holdout"]
        self.assertTrue(arm_holdout["has_errors"])
        self.assertTrue(arm_holdout["has_incomplete_cost"])

        amort = summary["amortization"]["arm_with_error"]
        self.assertFalse(amort["savings_eligible"])
        self.assertEqual(amort["ineligibility_reason"], "incomplete_cost_data")
        self.assertIsNone(amort["delta_cost_per_run_usd"])
        self.assertIsNone(amort["break_even_runs"])

    def test_regression_split_separation(self) -> None:
        """Training, validation, and holdout metrics must be kept completely separate."""
        suite_res = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="t1",
                        split="training",
                        trial_index=1,
                        success=True,
                        input_tokens=5000,
                        output_tokens=500,
                        cost_usd=Decimal("0.050"),
                        elapsed_ms=300.0,
                    ),
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="v1",
                        split="validation",
                        trial_index=1,
                        success=True,
                        input_tokens=2000,
                        output_tokens=200,
                        cost_usd=Decimal("0.020"),
                        elapsed_ms=150.0,
                    ),
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="h1",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=1000,
                        output_tokens=100,
                        cost_usd=Decimal("0.010"),
                        elapsed_ms=80.0,
                    ),
                ],
            }
        )
        summary = suite_res.summary()
        splits = summary["arms"]["baseline"]["splits"]

        # Assert metrics are isolated by split
        self.assertEqual(splits["training"]["mean_input_tokens"], 5000.0)
        self.assertEqual(splits["training"]["mean_cost_usd"], "0.050")

        self.assertEqual(splits["validation"]["mean_input_tokens"], 2000.0)
        self.assertEqual(splits["validation"]["mean_cost_usd"], "0.020")

        self.assertEqual(splits["holdout"]["mean_input_tokens"], 1000.0)
        self.assertEqual(splits["holdout"]["mean_cost_usd"], "0.010")

        # Training tokens do not contaminate holdout
        self.assertNotEqual(splits["holdout"]["mean_input_tokens"], summary["arms"]["baseline"]["mean_input_tokens"])

    def test_regression_holdout_isolation(self) -> None:
        """Enforce holdout isolation conditions strictly before declaring holdout_sealed."""
        arm = BenchmarkArm(arm_id="baseline", description="baseline")

        # Scenario A: No holdout tasks in run_benchmark_comparison -> holdout_sealed is False
        train_task = BenchmarkTask(task_id="t1", prompt="p", expected_answer="a", split="training")
        res_no_holdout = run_benchmark_comparison(
            [arm],
            [train_task],
            lambda a, t, idx: BenchmarkTaskResult(
                arm_id=a.arm_id,
                task_id=t.task_id,
                split=t.split,
                trial_index=idx,
                success=True,
                input_tokens=100,
                output_tokens=10,
                cost_usd=Decimal("0.001"),
                elapsed_ms=10.0,
            ),
        )
        self.assertFalse(res_no_holdout.holdout_sealed)
        summary_no_holdout = res_no_holdout.summary()
        self.assertFalse(summary_no_holdout["holdout_sealed"])
        self.assertEqual(summary_no_holdout["holdout_unsealed_reason"], "no_holdout_tasks_evaluated")

        # Scenario B: Task contamination in run_benchmark_comparison raises ValueError
        contaminated_task = BenchmarkTask(task_id="t1", prompt="p2", expected_answer="a2", split="holdout")
        with self.assertRaisesRegex(ValueError, "Holdout tasks must be disjoint"):
            run_benchmark_comparison([arm], [train_task, contaminated_task], lambda a, t, idx: None)  # type: ignore[arg-type]

        # Scenario C: Split contamination in BenchmarkSuiteResult
        contaminated_suite = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="same_id",
                        split="training",
                        trial_index=1,
                        success=True,
                        input_tokens=100,
                        output_tokens=10,
                        cost_usd=Decimal("0.01"),
                        elapsed_ms=10.0,
                    ),
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="same_id",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=100,
                        output_tokens=10,
                        cost_usd=Decimal("0.01"),
                        elapsed_ms=10.0,
                    ),
                ]
            },
            holdout_sealed=True,
        )
        sealed, reason = contaminated_suite.verify_holdout_isolation()
        self.assertFalse(sealed)
        self.assertIn("split_contamination", reason or "")
        self.assertFalse(contaminated_suite.summary()["holdout_sealed"])

        # Scenario D: Multiple trials on holdout invalidates isolation
        multi_trial_suite = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="h1",
                        split="holdout",
                        trial_index=2,  # trial_index > 1 on holdout!
                        success=True,
                        input_tokens=100,
                        output_tokens=10,
                        cost_usd=Decimal("0.01"),
                        elapsed_ms=10.0,
                    )
                ]
            },
            holdout_sealed=True,
        )
        sealed, reason = multi_trial_suite.verify_holdout_isolation()
        self.assertFalse(sealed)
        self.assertIn("multiple_holdout_trials", reason or "")

        # Scenario E: Unmatched holdout tasks across arms
        unmatched_suite = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="h1",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=100,
                        output_tokens=10,
                        cost_usd=Decimal("0.01"),
                        elapsed_ms=10.0,
                    )
                ],
                "arm2": [
                    BenchmarkTaskResult(
                        arm_id="arm2",
                        task_id="h2",  # Different task!
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=100,
                        output_tokens=10,
                        cost_usd=Decimal("0.01"),
                        elapsed_ms=10.0,
                    )
                ],
            },
            holdout_sealed=True,
        )
        sealed, reason = unmatched_suite.verify_holdout_isolation()
        self.assertFalse(sealed)
        self.assertIn("unmatched_holdout_tasks", reason or "")

    def test_regression_quality_regressions(self) -> None:
        """Never calculate monetary savings or break-even from quality-regressing results."""
        suite_res = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="h1",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=1000,
                        output_tokens=100,
                        cost_usd=Decimal("0.010"),
                        elapsed_ms=100.0,
                    ),
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="h2",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=1000,
                        output_tokens=100,
                        cost_usd=Decimal("0.010"),
                        elapsed_ms=100.0,
                    ),
                ],
                "cheaper_but_broken_arm": [
                    BenchmarkTaskResult(
                        arm_id="cheaper_but_broken_arm",
                        task_id="h1",
                        split="holdout",
                        trial_index=1,
                        success=True,
                        input_tokens=200,
                        output_tokens=20,
                        cost_usd=Decimal("0.002"),
                        elapsed_ms=20.0,
                    ),
                    BenchmarkTaskResult(
                        arm_id="cheaper_but_broken_arm",
                        task_id="h2",
                        split="holdout",
                        trial_index=1,
                        success=False,  # Failed task -> quality regressed from 100% to 50%!
                        input_tokens=200,
                        output_tokens=20,
                        cost_usd=Decimal("0.002"),
                        elapsed_ms=20.0,
                    ),
                ],
            },
            overhead_by_arm={"cheaper_but_broken_arm": BenchmarkOverhead(local_compute_usd=Decimal("0.05"))},
        )
        summary = suite_res.summary()
        amort = summary["amortization"]["cheaper_but_broken_arm"]

        # Quality regression: baseline success rate is 1.0, arm is 0.5. Must refuse savings calculation.
        self.assertFalse(amort["savings_eligible"])
        self.assertEqual(amort["ineligibility_reason"], "quality_regression")
        self.assertIsNone(amort["delta_cost_per_run_usd"])
        self.assertIsNone(amort["break_even_runs"])
        self.assertEqual(amort["curve"], [])

    def test_regression_unmatched_runs(self) -> None:
        """Never calculate monetary savings from unmatched task sets."""
        suite_res = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="v1",
                        split="validation",
                        trial_index=1,
                        success=True,
                        input_tokens=1000,
                        output_tokens=100,
                        cost_usd=Decimal("0.010"),
                        elapsed_ms=100.0,
                    ),
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="v2",
                        split="validation",
                        trial_index=1,
                        success=True,
                        input_tokens=1000,
                        output_tokens=100,
                        cost_usd=Decimal("0.010"),
                        elapsed_ms=100.0,
                    ),
                ],
                "arm_missing_task_v2": [
                    BenchmarkTaskResult(
                        arm_id="arm_missing_task_v2",
                        task_id="v1",
                        split="validation",
                        trial_index=1,
                        success=True,
                        input_tokens=500,
                        output_tokens=50,
                        cost_usd=Decimal("0.005"),
                        elapsed_ms=50.0,
                    )
                ],
            },
            overhead_by_arm={"arm_missing_task_v2": BenchmarkOverhead(local_compute_usd=Decimal("0.01"))},
        )
        summary = suite_res.summary()
        amort = summary["amortization"]["arm_missing_task_v2"]
        self.assertFalse(amort["savings_eligible"])
        self.assertEqual(amort["ineligibility_reason"], "unmatched_runs")
        self.assertIsNone(amort["delta_cost_per_run_usd"])
        self.assertIsNone(amort["break_even_runs"])

    def test_summary_with_negative_savings_without_quality_regression(self) -> None:
        """When quality is maintained but arm is more expensive, report negative savings cleanly."""
        suite_res = BenchmarkSuiteResult(
            arms={
                "baseline": [
                    BenchmarkTaskResult(
                        arm_id="baseline",
                        task_id="t1",
                        split="training",
                        trial_index=1,
                        success=True,
                        input_tokens=100,
                        output_tokens=10,
                        cost_usd=Decimal("0.010"),
                        elapsed_ms=50.0,
                    )
                ],
                "expensive_arm": [
                    BenchmarkTaskResult(
                        arm_id="expensive_arm",
                        task_id="t1",
                        split="training",
                        trial_index=1,
                        success=True,
                        input_tokens=200,
                        output_tokens=20,
                        cost_usd=Decimal("0.020"),
                        elapsed_ms=75.0,
                    )
                ],
            },
            overhead_by_arm={"expensive_arm": BenchmarkOverhead(local_compute_usd=Decimal("0.05"))},
        )
        summary = suite_res.summary()
        expensive_amort = summary["amortization"]["expensive_arm"]
        self.assertTrue(expensive_amort["savings_eligible"])
        self.assertIsNone(expensive_amort["ineligibility_reason"])
        # delta = 0.010 - 0.020 = -0.010
        self.assertEqual(expensive_amort["delta_cost_per_run_usd"], "-0.010")
        # break_even should be None since delta <= 0
        self.assertIsNone(expensive_amort["break_even_runs"])


if __name__ == "__main__":
    unittest.main()
