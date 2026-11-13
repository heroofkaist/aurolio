"""Tests for Stage 5B benchmark evaluation harness."""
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

            # Simulate performance: treatment uses fewer tokens and has lower cost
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

        # The last 3 calls in eval_order must be holdout calls
        self.assertEqual(eval_order[-3:], holdout_calls)

        # Verify alternating order occurred during non-holdout
        # For task 0, trial 1: (0 + 1) = 1 (odd) -> reversed order
        # For task 1, trial 1: (1 + 1) = 2 (even) -> standard order
        first_3_arm_ids = [c[0] for c in eval_order[:3]]
        next_3_arm_ids = [c[0] for c in eval_order[3:6]]
        self.assertEqual(first_3_arm_ids, ["treatment_llm_researcher", "control_static_index", "baseline"])
        self.assertEqual(next_3_arm_ids, ["baseline", "control_static_index", "treatment_llm_researcher"])

        # Test summary and amortization
        summary = suite_res.summary()
        self.assertTrue(summary["holdout_sealed"])

        arms_summary = summary["arms"]
        self.assertEqual(arms_summary["baseline"]["success_rate"], 1.0)
        self.assertEqual(arms_summary["baseline"]["mean_cost_usd"], "0.010")
        self.assertEqual(arms_summary["control_static_index"]["mean_cost_usd"], "0.007")
        self.assertEqual(arms_summary["treatment_llm_researcher"]["mean_cost_usd"], "0.005")

        # Amortization check
        amort = summary["amortization"]
        self.assertIn("treatment_llm_researcher", amort)
        treatment_amort = amort["treatment_llm_researcher"]
        # delta = 0.010 - 0.005 = 0.005
        self.assertEqual(treatment_amort["delta_cost_per_run_usd"], "0.005")
        # overhead = 0.020 + 0.015 + 0.002 = 0.037
        # break_even = ceil(0.037 / 0.005) = ceil(7.4) = 8
        self.assertEqual(treatment_amort["break_even_runs"], 8)

        # Check curve milestones
        curve = treatment_amort["curve"]
        curve_n1 = next(item for item in curve if item["downstream_runs"] == 1)
        # Net savings at N=1: 1 * 0.005 - 0.037 = -0.032
        self.assertEqual(curve_n1["net_savings_usd"], "-0.032")

        curve_n10 = next(item for item in curve if item["downstream_runs"] == 10)
        # Net savings at N=10: 10 * 0.005 - 0.037 = 0.013
        self.assertEqual(curve_n10["net_savings_usd"], "0.013")

    def test_summary_with_no_delta_or_negative_savings(self) -> None:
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
                        cost_usd=Decimal("0.01"),
                        elapsed_ms=50.0,
                    )
                ],
                "expensive_arm": [
                    BenchmarkTaskResult(
                        arm_id="expensive_arm",
                        task_id="t1",
                        split="training",
                        trial_index=1,
                        success=False,
                        input_tokens=200,
                        output_tokens=20,
                        cost_usd=Decimal("0.02"),
                        elapsed_ms=75.0,
                    )
                ],
            },
            overhead_by_arm={"expensive_arm": BenchmarkOverhead(local_compute_usd=Decimal("0.05"))},
        )
        summary = suite_res.summary()
        expensive_amort = summary["amortization"]["expensive_arm"]
        # delta = 0.01 - 0.02 = -0.01
        self.assertEqual(expensive_amort["delta_cost_per_run_usd"], "-0.01")
        # break_even should be None since delta <= 0
        self.assertIsNone(expensive_amort["break_even_runs"])


if __name__ == "__main__":
    unittest.main()
