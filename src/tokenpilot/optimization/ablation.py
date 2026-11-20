"""Research evaluation and ablation comparison across optimization policies."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from ..benchmark.tasks import CodingTask
from .gate import GateDecisionType, OptimizationGate

if TYPE_CHECKING:
    from ..ollama_agent import CodingAgentRun


@dataclass(frozen=True)
class PolicyArmSummary:
    """Performance and economic metrics for one evaluated optimization policy."""

    policy_name: str
    tasks_attempted: int
    tasks_passed: int
    success_rate: float
    agent_tokens: int
    optimization_tokens: int
    total_tokens: int
    net_savings_tokens_vs_baseline: int
    wall_clock_ms: float
    optimization_compute_usd: str
    total_cost_usd: str
    cost_per_successful_task_usd: str | None
    regressions_vs_baseline: list[str]
    false_negative_abstentions: list[str]
    gate_overhead_ms: float
    decisions: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AblationComparisonResult:
    """Full 4-way ablation comparison between optimization strategies."""

    target_reuse_n: int
    policies: dict[str, PolicyArmSummary]
    best_policy: str
    recommendation: str
    evaluation_mode: str = "synthetic_simulation"

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_policy": self.best_policy,
            "evaluation_mode": self.evaluation_mode,
            "policies": {k: v.to_dict() for k, v in self.policies.items()},
            "recommendation": self.recommendation,
            "target_reuse_n": self.target_reuse_n,
        }

    def render_markdown(self) -> str:
        """Render markdown comparison table suitable for evidence and reports."""
        lines = [
            f"# Policy Ablation Comparison (Target Reuse N={self.target_reuse_n})",
            "",
            "> [!NOTE]",
            "> **Synthetic Simulation / Offline Policy Ablation**  ",
            "> This comparison evaluates optimization policies across offline trace fixtures and counterfactual models. ",
            "> It is an offline decision-model simulation, not an observed sealed-holdout benchmark execution.",
            "",
            "| Policy | Pass Rate | Agent Tokens | Overhead Tokens | Total Tokens | Net Savings | Cost / Solved Task | Regressions |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for name, summary in self.policies.items():
            pass_str = f"{summary.tasks_passed}/{summary.tasks_attempted} ({summary.success_rate:.1%})"
            cost_str = f"${summary.cost_per_successful_task_usd}" if summary.cost_per_successful_task_usd else "N/A"
            reg_str = str(len(summary.regressions_vs_baseline))
            net_str = f"{summary.net_savings_tokens_vs_baseline:+,}"
            lines.append(
                f"| `{name}` | {pass_str} | {summary.agent_tokens:,} | {summary.optimization_tokens:,} | "
                f"{summary.total_tokens:,} | {net_str} | {cost_str} | {reg_str} |"
            )
        lines.append("")
        lines.append(f"**Best Policy**: `{self.best_policy}`")
        lines.append(f"**Recommendation**: {self.recommendation}")
        return "\n".join(lines)


def run_policy_ablation(
    tasks: Sequence[CodingTask],
    gate: OptimizationGate,
    baseline_runs: Sequence[CodingAgentRun] | dict[str, CodingAgentRun],
    static_runs: Sequence[CodingAgentRun] | dict[str, CodingAgentRun],
    researcher_runs: Sequence[CodingAgentRun] | dict[str, CodingAgentRun],
    *,
    researcher_overhead_tokens: int = 58000,
    researcher_overhead_ms: float = 60000.0,
    target_reuse_n: int = 100,
    compute_rate: Decimal = Decimal("2.00"),
    is_holdout: bool = False,
) -> AblationComparisonResult:
    """Compare Always NO_CHANGE, Always STATIC, Always RESEARCHER, and Adaptive Gate.

    Evaluates quality regressions, false-negative abstentions, gate overhead,
    success rates, net economic cost, and cost per successfully solved task.
    """
    base_map: dict[str, CodingAgentRun] = (
        {r.task_id: r for r in baseline_runs}
        if not isinstance(baseline_runs, dict)
        else baseline_runs
    )
    static_map: dict[str, CodingAgentRun] = (
        {r.task_id: r for r in static_runs}
        if not isinstance(static_runs, dict)
        else static_runs
    )
    res_map: dict[str, CodingAgentRun] = (
        {r.task_id: r for r in researcher_runs}
        if not isinstance(researcher_runs, dict)
        else researcher_runs
    )

    task_list = list(tasks)
    baseline_tokens = sum(
        base_map[t.task_id].input_tokens + base_map[t.task_id].output_tokens
        for t in task_list
        if t.task_id in base_map
    )

    # 1. Evaluate Always NO_CHANGE
    base_passed = sum(1 for t in task_list if base_map.get(t.task_id) and base_map[t.task_id].success)
    base_ms = sum(base_map[t.task_id].wall_clock_ms for t in task_list if t.task_id in base_map)
    base_cost_usd = (Decimal(str(base_ms / 1000.0)) / Decimal("3600.0")) * compute_rate
    base_cpp = (
        f"{(base_cost_usd / Decimal(base_passed)):.6f}" if base_passed > 0 else None
    )

    no_change_summary = PolicyArmSummary(
        policy_name="always_no_change",
        tasks_attempted=len(task_list),
        tasks_passed=base_passed,
        success_rate=base_passed / max(1, len(task_list)),
        agent_tokens=baseline_tokens,
        optimization_tokens=0,
        total_tokens=baseline_tokens,
        net_savings_tokens_vs_baseline=0,
        wall_clock_ms=round(base_ms, 2),
        optimization_compute_usd="0.000000",
        total_cost_usd=f"{base_cost_usd:.6f}",
        cost_per_successful_task_usd=base_cpp,
        regressions_vs_baseline=[],
        false_negative_abstentions=[],
        gate_overhead_ms=0.0,
        decisions={t.task_id: "no_change" for t in task_list},
    )

    # 2. Evaluate Always STATIC
    static_tokens = sum(
        static_map[t.task_id].input_tokens + static_map[t.task_id].output_tokens
        for t in task_list
        if t.task_id in static_map
    )
    static_passed = sum(1 for t in task_list if static_map.get(t.task_id) and static_map[t.task_id].success)
    static_ms = sum(static_map[t.task_id].wall_clock_ms for t in task_list if t.task_id in static_map)
    static_overhead_ms = 15.0  # static indexing time
    static_overhead_tokens = 0
    static_opt_cost = (Decimal(str(static_overhead_ms / 1000.0)) / Decimal("3600.0")) * compute_rate
    static_total_cost = ((Decimal(str(static_ms / 1000.0)) / Decimal("3600.0")) * compute_rate) + static_opt_cost
    static_cpp = (
        f"{(static_total_cost / Decimal(static_passed)):.6f}" if static_passed > 0 else None
    )

    static_regressions = [
        t.task_id
        for t in task_list
        if base_map.get(t.task_id)
        and base_map[t.task_id].success
        and static_map.get(t.task_id)
        and not static_map[t.task_id].success
    ]

    static_summary = PolicyArmSummary(
        policy_name="always_static",
        tasks_attempted=len(task_list),
        tasks_passed=static_passed,
        success_rate=static_passed / max(1, len(task_list)),
        agent_tokens=static_tokens,
        optimization_tokens=static_overhead_tokens,
        total_tokens=static_tokens + static_overhead_tokens,
        net_savings_tokens_vs_baseline=baseline_tokens - (static_tokens + static_overhead_tokens),
        wall_clock_ms=round(static_ms + static_overhead_ms, 2),
        optimization_compute_usd=f"{static_opt_cost:.6f}",
        total_cost_usd=f"{static_total_cost:.6f}",
        cost_per_successful_task_usd=static_cpp,
        regressions_vs_baseline=static_regressions,
        false_negative_abstentions=[],
        gate_overhead_ms=0.0,
        decisions={t.task_id: "static" for t in task_list},
    )

    # 3. Evaluate Always RESEARCHER
    res_tokens = sum(
        res_map[t.task_id].input_tokens + res_map[t.task_id].output_tokens
        for t in task_list
        if t.task_id in res_map
    )
    res_passed = sum(1 for t in task_list if res_map.get(t.task_id) and res_map[t.task_id].success)
    res_ms = sum(res_map[t.task_id].wall_clock_ms for t in task_list if t.task_id in res_map)
    res_opt_cost = (Decimal(str(researcher_overhead_ms / 1000.0)) / Decimal("3600.0")) * compute_rate
    res_total_cost = ((Decimal(str(res_ms / 1000.0)) / Decimal("3600.0")) * compute_rate) + res_opt_cost
    res_cpp = (
        f"{(res_total_cost / Decimal(res_passed)):.6f}" if res_passed > 0 else None
    )

    res_regressions = [
        t.task_id
        for t in task_list
        if base_map.get(t.task_id)
        and base_map[t.task_id].success
        and res_map.get(t.task_id)
        and not res_map[t.task_id].success
    ]

    researcher_summary = PolicyArmSummary(
        policy_name="always_researcher",
        tasks_attempted=len(task_list),
        tasks_passed=res_passed,
        success_rate=res_passed / max(1, len(task_list)),
        agent_tokens=res_tokens,
        optimization_tokens=researcher_overhead_tokens,
        total_tokens=res_tokens + researcher_overhead_tokens,
        net_savings_tokens_vs_baseline=baseline_tokens - (res_tokens + researcher_overhead_tokens),
        wall_clock_ms=round(res_ms + researcher_overhead_ms, 2),
        optimization_compute_usd=f"{res_opt_cost:.6f}",
        total_cost_usd=f"{res_total_cost:.6f}",
        cost_per_successful_task_usd=res_cpp,
        regressions_vs_baseline=res_regressions,
        false_negative_abstentions=[],
        gate_overhead_ms=0.0,
        decisions={t.task_id: "researcher" for t in task_list},
    )

    # 4. Evaluate Adaptive Optimization Gate
    gate_total_ms = 0.0
    gate_agent_tokens = 0
    gate_opt_tokens = 0
    gate_passed = 0
    gate_agent_ms = 0.0
    gate_opt_cost = Decimal("0.000000")
    gate_decisions: dict[str, str] = {}
    gate_regressions: list[str] = []
    false_negative_abstentions: list[str] = []

    # Track unique repositories for amortized researcher invocation and static index
    repos_with_researcher: set[str] = set()
    repos_with_static: set[str] = set()

    for task in task_list:
        training_run = [base_map[task.task_id]] if task.task_id in base_map else None
        decision = gate.decide(
            task=task,
            repo_root=task.repo_source,
            training_runs=training_run,
            is_holdout=is_holdout,
            target_reuse_n=target_reuse_n,
        )
        gate_total_ms += decision.evaluation_overhead_ms
        gate_decisions[task.task_id] = decision.decision

        if decision.decision == GateDecisionType.NO_CHANGE.value:
            run = base_map.get(task.task_id)
            if run:
                gate_agent_tokens += run.input_tokens + run.output_tokens
                gate_agent_ms += run.wall_clock_ms
                if run.success:
                    gate_passed += 1

            # Check if this was a false-negative abstention:
            # Did researcher pass, and would it have delivered positive net token savings?
            r_run = res_map.get(task.task_id)
            if r_run and r_run.success and run:
                run_tok = run.input_tokens + run.output_tokens
                r_tok = r_run.input_tokens + r_run.output_tokens
                # At workload N, would researcher net savings have been positive?
                if (target_reuse_n * (run_tok - r_tok)) > researcher_overhead_tokens:
                    false_negative_abstentions.append(task.task_id)

        elif decision.decision == GateDecisionType.STATIC.value:
            run = static_map.get(task.task_id)
            if run:
                gate_agent_tokens += run.input_tokens + run.output_tokens
                gate_agent_ms += run.wall_clock_ms
                if run.success:
                    gate_passed += 1
            # Check regression
            base_run = base_map.get(task.task_id)
            if base_run and base_run.success and run and not run.success:
                gate_regressions.append(task.task_id)

            if task.repo_name not in repos_with_static:
                repos_with_static.add(task.repo_name)
                static_overhead_ms = 15.0
                gate_opt_cost += (Decimal(str(static_overhead_ms / 1000.0)) / Decimal("3600.0")) * compute_rate

        elif decision.decision == GateDecisionType.RESEARCHER.value:
            run = res_map.get(task.task_id)
            if run:
                gate_agent_tokens += run.input_tokens + run.output_tokens
                gate_agent_ms += run.wall_clock_ms
                if run.success:
                    gate_passed += 1
            # Check regression
            base_run = base_map.get(task.task_id)
            if base_run and base_run.success and run and not run.success:
                gate_regressions.append(task.task_id)

            if task.repo_name not in repos_with_researcher:
                repos_with_researcher.add(task.repo_name)
                gate_opt_tokens += researcher_overhead_tokens
                gate_opt_cost += (Decimal(str(researcher_overhead_ms / 1000.0)) / Decimal("3600.0")) * compute_rate

    # Include measured gate evaluation compute cost in optimization compute overhead
    gate_eval_cost = (Decimal(str(gate_total_ms / 1000.0)) / Decimal("3600.0")) * compute_rate
    gate_opt_cost += gate_eval_cost

    gate_total_tokens = gate_agent_tokens + gate_opt_tokens
    gate_agent_cost = (Decimal(str(gate_agent_ms / 1000.0)) / Decimal("3600.0")) * compute_rate
    gate_total_cost = gate_agent_cost + gate_opt_cost
    gate_cpp = (
        f"{(gate_total_cost / Decimal(gate_passed)):.6f}" if gate_passed > 0 else None
    )

    gate_summary = PolicyArmSummary(
        policy_name="adaptive_gate",
        tasks_attempted=len(task_list),
        tasks_passed=gate_passed,
        success_rate=gate_passed / max(1, len(task_list)),
        agent_tokens=gate_agent_tokens,
        optimization_tokens=gate_opt_tokens,
        total_tokens=gate_total_tokens,
        net_savings_tokens_vs_baseline=baseline_tokens - gate_total_tokens,
        wall_clock_ms=round(
            gate_agent_ms
            + gate_total_ms
            + (len(repos_with_researcher) * researcher_overhead_ms)
            + (len(repos_with_static) * 15.0),
            2,
        ),
        optimization_compute_usd=f"{gate_opt_cost:.6f}",
        total_cost_usd=f"{gate_total_cost:.6f}",
        cost_per_successful_task_usd=gate_cpp,
        regressions_vs_baseline=gate_regressions,
        false_negative_abstentions=false_negative_abstentions,
        gate_overhead_ms=round(gate_total_ms, 3),
        decisions=gate_decisions,
    )

    policies = {
        "always_no_change": no_change_summary,
        "always_static": static_summary,
        "always_researcher": researcher_summary,
        "adaptive_gate": gate_summary,
    }

    # Determine best policy by highest net savings among policies with highest success rate
    max_pass = max(p.tasks_passed for p in policies.values())
    eligible = [p for p in policies.values() if p.tasks_passed == max_pass]
    best_arm = max(eligible, key=lambda p: p.net_savings_tokens_vs_baseline)
    best_policy_name = best_arm.policy_name

    rec = (
        f"The {best_policy_name} achieved optimal cost efficiency: solved {best_arm.tasks_passed}/{best_arm.tasks_attempted} tasks "
        f"with net savings of {best_arm.net_savings_tokens_vs_baseline:,} tokens vs baseline."
    )

    return AblationComparisonResult(
        target_reuse_n=target_reuse_n,
        policies=policies,
        best_policy=best_policy_name,
        recommendation=rec,
    )
