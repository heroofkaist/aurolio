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


def _compute_split_metrics(results: list[BenchmarkTaskResult]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {
            "tasks_evaluated": 0,
            "successes": 0,
            "success_rate": 0.0,
            "mean_input_tokens": 0.0,
            "mean_cost_usd": None,
            "cost_per_successful_task_usd": None,
            "has_incomplete_cost": False,
            "has_errors": False,
        }

    completed = [r for r in results if r.error is None]
    has_errors = len(completed) < total
    successes = sum(1 for r in results if r.success)
    success_rate = round(successes / total, 4)

    costs = [r.cost_usd for r in completed if r.cost_usd is not None]
    has_incomplete_cost = len(costs) < total

    mean_cost = (
        (sum(costs, Decimal(0)) / Decimal(len(costs)))
        if (costs and not has_incomplete_cost)
        else None
    )
    cost_per_success = (
        (sum(costs, Decimal(0)) / Decimal(successes))
        if (costs and not has_incomplete_cost and successes > 0)
        else None
    )

    inputs = [r.input_tokens for r in completed]
    mean_input_tokens = round(sum(inputs) / len(inputs), 1) if inputs else 0.0

    return {
        "tasks_evaluated": total,
        "successes": successes,
        "success_rate": success_rate,
        "mean_input_tokens": mean_input_tokens,
        "mean_cost_usd": str(mean_cost) if mean_cost is not None else None,
        "cost_per_successful_task_usd": (
            str(cost_per_success) if cost_per_success is not None else None
        ),
        "has_incomplete_cost": has_incomplete_cost,
        "has_errors": has_errors,
    }


@dataclass
class BenchmarkSuiteResult:
    arms: dict[str, list[BenchmarkTaskResult]] = field(default_factory=dict)
    overhead_by_arm: dict[str, BenchmarkOverhead] = field(default_factory=dict)
    holdout_sealed: bool = True
    holdout_unsealed_reason: str | None = None

    def verify_holdout_isolation(self) -> tuple[bool, str | None]:
        """Verify that holdout split isolation conditions are strictly satisfied."""
        if not self.holdout_sealed:
            return False, self.holdout_unsealed_reason or "declared_unsealed"

        all_results = [r for results in self.arms.values() for r in results]
        holdout_results = [r for r in all_results if r.split == "holdout"]
        if not holdout_results:
            return False, "no_holdout_tasks_evaluated"

        # Disjoint tasks condition
        for arm_id, results in self.arms.items():
            holdout_ids = {r.task_id for r in results if r.split == "holdout"}
            non_holdout_ids = {r.task_id for r in results if r.split != "holdout"}
            overlap = holdout_ids & non_holdout_ids
            if overlap:
                return (
                    False,
                    f"split_contamination: task_ids {sorted(overlap)} appear in both holdout and non-holdout for arm {arm_id!r}",
                )

        # Single trial per task per arm
        for arm_id, results in self.arms.items():
            arm_holdout = [r for r in results if r.split == "holdout"]
            seen: set[str] = set()
            for r in arm_holdout:
                if r.trial_index != 1:
                    return (
                        False,
                        f"multiple_holdout_trials: task {r.task_id!r} evaluated with trial_index {r.trial_index} for arm {arm_id!r}",
                    )
                if r.task_id in seen:
                    return (
                        False,
                        f"duplicate_holdout_evaluation: task {r.task_id!r} evaluated multiple times for arm {arm_id!r}",
                    )
                seen.add(r.task_id)

        # Matched holdout tasks across all arms
        if self.arms:
            first_arm = next(iter(self.arms))
            expected_holdout = {r.task_id for r in self.arms[first_arm] if r.split == "holdout"}
            for arm_id, results in self.arms.items():
                arm_holdout_set = {r.task_id for r in results if r.split == "holdout"}
                if arm_holdout_set != expected_holdout:
                    return (
                        False,
                        f"unmatched_holdout_tasks: arm {arm_id!r} holdout set does not match baseline/first arm",
                    )

        return True, None

    def _calculate_amortization(
        self,
        baseline_results: list[BenchmarkTaskResult],
        arm_results: list[BenchmarkTaskResult],
        split_name: str,
        overhead: BenchmarkOverhead,
        is_holdout_sealed: bool,
        unsealed_reason: str | None,
    ) -> dict[str, Any]:
        runs_milestones = [1, 5, 10, 25, 50, 100]
        base_split = [r for r in baseline_results if r.split == split_name]
        arm_split = [r for r in arm_results if r.split == split_name]

        # 1. Holdout isolation check
        if split_name == "holdout" and not is_holdout_sealed:
            return {
                "evaluation_split": split_name,
                "savings_eligible": False,
                "ineligibility_reason": f"holdout_not_sealed: {unsealed_reason}",
                "delta_cost_per_run_usd": None,
                "break_even_runs": None,
                "curve": [],
            }

        # 2. Check matched runs: identical (task_id, trial_index) sets
        base_keys = sorted((r.task_id, r.trial_index) for r in base_split)
        arm_keys = sorted((r.task_id, r.trial_index) for r in arm_split)
        if not base_keys or base_keys != arm_keys:
            return {
                "evaluation_split": split_name,
                "savings_eligible": False,
                "ineligibility_reason": "unmatched_runs",
                "delta_cost_per_run_usd": None,
                "break_even_runs": None,
                "curve": [],
            }

        # 3. Check complete cost data and errors
        has_missing_cost = any(
            r.cost_usd is None or r.error is not None for r in base_split + arm_split
        )
        if has_missing_cost:
            return {
                "evaluation_split": split_name,
                "savings_eligible": False,
                "ineligibility_reason": "incomplete_cost_data",
                "delta_cost_per_run_usd": None,
                "break_even_runs": None,
                "curve": [],
            }

        # 4. Check quality regression: arm success rate must be >= baseline success rate
        base_successes = sum(1 for r in base_split if r.success)
        arm_successes = sum(1 for r in arm_split if r.success)
        base_success_rate = base_successes / len(base_split)
        arm_success_rate = arm_successes / len(arm_split)

        if arm_success_rate < base_success_rate:
            return {
                "evaluation_split": split_name,
                "savings_eligible": False,
                "ineligibility_reason": "quality_regression",
                "delta_cost_per_run_usd": None,
                "break_even_runs": None,
                "curve": [],
            }

        # Complete, matched, quality preserved: calculate savings and break-even
        base_costs = [r.cost_usd for r in base_split if r.cost_usd is not None]
        arm_costs = [r.cost_usd for r in arm_split if r.cost_usd is not None]

        base_mean_cost = sum(base_costs, Decimal(0)) / Decimal(len(base_costs))
        arm_mean_cost = sum(arm_costs, Decimal(0)) / Decimal(len(arm_costs))
        delta_per_run = base_mean_cost - arm_mean_cost
        total_overhead = overhead.total_overhead_usd

        curve = []
        for n in runs_milestones:
            net_savings = (Decimal(n) * delta_per_run) - total_overhead
            curve.append({
                "downstream_runs": n,
                "net_savings_usd": str(net_savings),
            })

        break_even: int | None = None
        if delta_per_run > Decimal(0):
            break_even = (
                math.ceil(float(total_overhead / delta_per_run))
                if total_overhead > Decimal(0)
                else 0
            )

        return {
            "evaluation_split": split_name,
            "savings_eligible": True,
            "ineligibility_reason": None,
            "delta_cost_per_run_usd": str(delta_per_run),
            "break_even_runs": break_even,
            "curve": curve,
        }

    def summary(self) -> dict[str, Any]:
        is_sealed, unsealed_reason = self.verify_holdout_isolation()

        arm_summaries: dict[str, Any] = {}
        for arm_id, results in self.arms.items():
            splits_summary: dict[str, Any] = {}
            for split_name in ("training", "validation", "holdout"):
                split_results = [r for r in results if r.split == split_name]
                if split_results:
                    splits_summary[split_name] = _compute_split_metrics(split_results)

            overall_metrics = _compute_split_metrics(results)
            overhead = self.overhead_by_arm.get(arm_id, BenchmarkOverhead())

            arm_summaries[arm_id] = {
                "splits": splits_summary,
                "training": splits_summary.get("training"),
                "validation": splits_summary.get("validation"),
                "holdout": splits_summary.get("holdout"),
                "overall": overall_metrics,
                "tasks_evaluated": overall_metrics["tasks_evaluated"],
                "successes": overall_metrics["successes"],
                "success_rate": overall_metrics["success_rate"],
                "mean_input_tokens": overall_metrics["mean_input_tokens"],
                "mean_cost_usd": overall_metrics["mean_cost_usd"],
                "cost_per_successful_task_usd": overall_metrics["cost_per_successful_task_usd"],
                "optimization_overhead_usd": str(overhead.total_overhead_usd),
            }

        # Compute amortization vs baseline across N in [1, 5, 10, 25, 50, 100]
        amortization: dict[str, Any] = {}
        baseline_results = self.arms.get("baseline", [])

        # Determine primary evaluation split
        has_holdout = any(r.split == "holdout" for r in baseline_results)
        has_val = any(r.split == "validation" for r in baseline_results)
        primary_split = "holdout" if has_holdout else ("validation" if has_val else "training")

        for arm_id, arm_results in self.arms.items():
            if arm_id == "baseline":
                continue

            amortization[arm_id] = self._calculate_amortization(
                baseline_results=baseline_results,
                arm_results=arm_results,
                split_name=primary_split,
                overhead=self.overhead_by_arm.get(arm_id, BenchmarkOverhead()),
                is_holdout_sealed=is_sealed,
                unsealed_reason=unsealed_reason,
            )

        return {
            "arms": arm_summaries,
            "amortization": amortization,
            "holdout_sealed": is_sealed,
            "holdout_unsealed_reason": unsealed_reason,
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

    # Filter into training/validation vs holdout
    non_holdout = [t for t in tasks if t.split != "holdout"]
    holdout = [t for t in tasks if t.split == "holdout"]

    # Verify task split separation
    non_holdout_ids = {t.task_id for t in non_holdout}
    holdout_ids = {t.task_id for t in holdout}
    overlap = non_holdout_ids & holdout_ids
    if overlap:
        raise ValueError(f"Holdout tasks must be disjoint from training and validation: {sorted(overlap)}")

    holdout_sealed = len(holdout) > 0

    result = BenchmarkSuiteResult(
        overhead_by_arm=dict(overhead_by_arm or {}),
        holdout_sealed=holdout_sealed,
        holdout_unsealed_reason=None if holdout_sealed else "no_holdout_tasks_evaluated",
    )
    for arm in arms:
        result.arms[arm.arm_id] = []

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
