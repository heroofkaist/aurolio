"""Stage 5B realistic benchmark evaluation harness conforming to research/stage5b_benchmark_spec.md."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    prompt: str
    expected_answer: str
    split: str  # "training", "validation", "holdout"
    category: str = "retrieval"
    difficulty: str = "medium"

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id must be non-empty")
        if self.split not in {"training", "validation", "holdout"}:
            raise ValueError(f"invalid split {self.split!r}; must be training, validation, or holdout")


@dataclass(frozen=True)
class BenchmarkArm:
    arm_id: str  # "baseline", "control_static_index", "treatment_llm_researcher"
    description: str
    environment_index: Any | None = None


@dataclass(frozen=True)
class BenchmarkTaskResult:
    arm_id: str
    task_id: str
    split: str
    trial_index: int
    success: bool
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    elapsed_ms: float
    error: str | None = None


@dataclass(frozen=True)
class BenchmarkOverhead:
    researcher_cost_usd: Decimal = Decimal(0)
    candidate_evaluation_cost_usd: Decimal = Decimal(0)
    local_compute_usd: Decimal = Decimal(0)

    @property
    def total_overhead_usd(self) -> Decimal:
        return (
            self.researcher_cost_usd
            + self.candidate_evaluation_cost_usd
            + self.local_compute_usd
        )


@dataclass
class BenchmarkSuiteResult:
    arms: dict[str, list[BenchmarkTaskResult]] = field(default_factory=dict)
    overhead_by_arm: dict[str, BenchmarkOverhead] = field(default_factory=dict)
    holdout_sealed: bool = True

    def summary(self) -> dict[str, Any]:
        arm_summaries: dict[str, Any] = {}
        for arm_id, results in self.arms.items():
            completed = [r for r in results if r.error is None]
            successes = sum(1 for r in results if r.success)
            total = len(results)
            success_rate = round(successes / total, 4) if total > 0 else 0.0

            costs = [r.cost_usd for r in completed if r.cost_usd is not None]
            mean_cost = (sum(costs, Decimal(0)) / Decimal(len(costs))) if costs else None
            cost_per_success = (
                (sum(costs, Decimal(0)) / Decimal(successes))
                if (costs and successes > 0)
                else None
            )

            inputs = [r.input_tokens for r in completed]
            mean_input_tokens = round(sum(inputs) / len(inputs), 1) if inputs else 0.0

            overhead = self.overhead_by_arm.get(arm_id, BenchmarkOverhead())

            arm_summaries[arm_id] = {
                "tasks_evaluated": total,
                "successes": successes,
                "success_rate": success_rate,
                "mean_input_tokens": mean_input_tokens,
                "mean_cost_usd": str(mean_cost) if mean_cost is not None else None,
                "cost_per_successful_task_usd": (
                    str(cost_per_success) if cost_per_success is not None else None
                ),
                "optimization_overhead_usd": str(overhead.total_overhead_usd),
            }

        # Compute amortization vs baseline across N in [1, 5, 10, 25, 50, 100]
        amortization: dict[str, Any] = {}
        baseline_summary = arm_summaries.get("baseline")
        if baseline_summary and baseline_summary["mean_cost_usd"] is not None:
            baseline_mean_cost = Decimal(baseline_summary["mean_cost_usd"])
            runs_milestones = [1, 5, 10, 25, 50, 100]

            for arm_id, summary_dict in arm_summaries.items():
                if arm_id == "baseline" or summary_dict["mean_cost_usd"] is None:
                    continue
                arm_mean_cost = Decimal(summary_dict["mean_cost_usd"])
                delta_per_run = baseline_mean_cost - arm_mean_cost
                overhead = Decimal(summary_dict["optimization_overhead_usd"])

                curve = []
                for n in runs_milestones:
                    net_savings = (Decimal(n) * delta_per_run) - overhead
                    curve.append({
                        "downstream_runs": n,
                        "net_savings_usd": str(net_savings),
                    })

                break_even: int | None = None
                if delta_per_run > 0:
                    break_even = math.ceil(float(overhead / delta_per_run)) if overhead > 0 else 0

                amortization[arm_id] = {
                    "delta_cost_per_run_usd": str(delta_per_run),
                    "break_even_runs": break_even,
                    "curve": curve,
                }

        return {
            "arms": arm_summaries,
            "amortization": amortization,
            "holdout_sealed": self.holdout_sealed,
        }


def run_benchmark_comparison(
    arms: list[BenchmarkArm],
    tasks: list[BenchmarkTask],
    evaluator_fn: Callable[[BenchmarkArm, BenchmarkTask, int], BenchmarkTaskResult],
    *,
    overhead_by_arm: dict[str, BenchmarkOverhead] | None = None,
    trials: int = 1,
) -> BenchmarkSuiteResult:
    """Run controlled multi-arm benchmark comparison with matched task sets and sealed holdout."""
    if not arms:
        raise ValueError("arms must not be empty")
    if not tasks:
        raise ValueError("tasks must not be empty")
    if trials < 1:
        raise ValueError("trials must be positive")

    result = BenchmarkSuiteResult(
        overhead_by_arm=dict(overhead_by_arm or {}),
        holdout_sealed=True,
    )
    for arm in arms:
        result.arms[arm.arm_id] = []

    # Filter into training/validation vs holdout
    non_holdout = [t for t in tasks if t.split != "holdout"]
    holdout = [t for t in tasks if t.split == "holdout"]

    # Evaluate non-holdout first across matched arms with alternating order
    for trial_idx in range(1, trials + 1):
        for task_idx, task in enumerate(non_holdout):
            # Alternating arm order to avoid presentation bias
            ordered_arms = arms if (task_idx + trial_idx) % 2 == 0 else list(reversed(arms))
            for arm in ordered_arms:
                task_res = evaluator_fn(arm, task, trial_idx)
                result.arms[arm.arm_id].append(task_res)

    # Evaluate sealed holdout exactly once per arm (after non-holdout completes)
    for task in holdout:
        for arm in arms:
            task_res = evaluator_fn(arm, task, 1)
            result.arms[arm.arm_id].append(task_res)

    return result
