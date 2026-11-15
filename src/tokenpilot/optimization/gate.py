"""Low-overhead Adaptive Optimization Gate and break-even decision system."""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

from ..benchmark.tasks import CodingTask
from ..tools import ToolEvent
from .trace_analysis import diagnose_traces


class GateDecisionType(str, Enum):
    NO_CHANGE = "no_change"
    STATIC = "static"
    RESEARCHER = "researcher"


class GateReasonCode(str, Enum):
    DIRECT_FILE_NEGATIVE_CONTROL = "direct_file_negative_control"
    NO_NAVIGATION_WASTE_OBSERVED = "no_navigation_waste_observed"
    INSUFFICIENT_WORKLOAD_REUSE = "insufficient_workload_reuse"
    NEGATIVE_EXPECTED_NET_SAVINGS = "negative_expected_net_savings"
    STATIC_DOMINATES_RESEARCHER = "static_dominates_researcher"
    RESEARCHER_BUDGET_EXCEEDED = "researcher_budget_exceeded"
    RESEARCHER_BREAK_EVEN_VIABLE = "researcher_break_even_viable"
    INCOMPLETE_TELEMETRY_FAIL_CLOSED = "incomplete_telemetry_fail_closed"
    REGRESSION_RISK_EXCEEDS_THRESHOLD = "regression_risk_exceeds_threshold"


@dataclass(frozen=True)
class OptimizationBudgetPolicy:
    """Budget constraints and economic assumptions for adaptive optimization."""

    version: str = "1.0.0"
    max_researcher_calls: int = 2
    max_candidate_evaluations: int = 4
    max_research_tokens: int = 70_000
    max_compute_time_seconds: float = 300.0
    max_optimization_cost_ratio: float = 0.50  # overhead / (N * baseline_cost) <= 0.50
    default_reuse_n: int = 100
    min_confidence_threshold: float = 0.60
    allow_researcher: bool = True
    allow_static: bool = True
    local_compute_usd_per_hour: Decimal = Decimal("2.00")

    # Baseline cost and token reduction estimates
    estimated_baseline_tokens_per_task: int = 6000
    estimated_researcher_lifecycle_tokens: int = 58000
    estimated_static_construction_tokens: int = 0
    estimated_static_token_savings_nav: int = 1500
    estimated_researcher_token_savings_nav: int = 3000
    regression_risk_token_penalty: int = 200

    def compute_policy_hash(self) -> str:
        """Deterministic canonical SHA-256 fingerprint of the policy configuration."""
        data = {
            "allow_researcher": self.allow_researcher,
            "allow_static": self.allow_static,
            "default_reuse_n": self.default_reuse_n,
            "estimated_baseline_tokens_per_task": self.estimated_baseline_tokens_per_task,
            "estimated_researcher_lifecycle_tokens": self.estimated_researcher_lifecycle_tokens,
            "estimated_researcher_token_savings_nav": self.estimated_researcher_token_savings_nav,
            "estimated_static_construction_tokens": self.estimated_static_construction_tokens,
            "estimated_static_token_savings_nav": self.estimated_static_token_savings_nav,
            "local_compute_usd_per_hour": str(self.local_compute_usd_per_hour),
            "max_candidate_evaluations": self.max_candidate_evaluations,
            "max_compute_time_seconds": self.max_compute_time_seconds,
            "max_optimization_cost_ratio": self.max_optimization_cost_ratio,
            "max_research_tokens": self.max_research_tokens,
            "max_researcher_calls": self.max_researcher_calls,
            "min_confidence_threshold": self.min_confidence_threshold,
            "regression_risk_token_penalty": self.regression_risk_token_penalty,
            "version": self.version,
        }
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_researcher": self.allow_researcher,
            "allow_static": self.allow_static,
            "default_reuse_n": self.default_reuse_n,
            "estimated_baseline_tokens_per_task": self.estimated_baseline_tokens_per_task,
            "estimated_researcher_lifecycle_tokens": self.estimated_researcher_lifecycle_tokens,
            "estimated_researcher_token_savings_nav": self.estimated_researcher_token_savings_nav,
            "estimated_static_construction_tokens": self.estimated_static_construction_tokens,
            "estimated_static_token_savings_nav": self.estimated_static_token_savings_nav,
            "local_compute_usd_per_hour": str(self.local_compute_usd_per_hour),
            "max_candidate_evaluations": self.max_candidate_evaluations,
            "max_compute_time_seconds": self.max_compute_time_seconds,
            "max_optimization_cost_ratio": self.max_optimization_cost_ratio,
            "max_research_tokens": self.max_research_tokens,
            "max_researcher_calls": self.max_researcher_calls,
            "min_confidence_threshold": self.min_confidence_threshold,
            "policy_hash": self.compute_policy_hash(),
            "regression_risk_token_penalty": self.regression_risk_token_penalty,
            "version": self.version,
        }


@dataclass(frozen=True)
class PreExecutionFeatures:
    """Inexpensive static repository and task features available before execution."""

    repo_file_count: int
    repo_python_file_count: int
    repo_total_lines: int
    repo_max_directory_depth: int
    task_type: str
    is_direct_file: bool
    problem_statement_chars: int
    problem_statement_words: int
    problem_mentions_path: bool
    repo_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TraceFeatures:
    """Execution features extracted strictly from baseline training traces."""

    total_tool_calls: int
    search_tool_calls: int
    read_tool_calls: int
    search_call_ratio: float
    repeated_file_reads: int
    repeated_searches: int
    navigation_loops: int
    empty_searches: int
    tool_failures: int
    distinct_files_read: int
    search_dispersion_ratio: float
    turns_taken: int
    prompt_tokens_growth_rate: float
    tool_result_bytes_total: int
    large_tool_outputs: int
    baseline_success: bool
    baseline_total_tokens: int
    baseline_prompt_tokens: int
    baseline_output_tokens: int
    telemetry_complete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateFeatures:
    """Aggregated features for gate decision making."""

    pre_execution: PreExecutionFeatures
    trace: TraceFeatures | None
    is_holdout: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_holdout": self.is_holdout,
            "pre_execution": self.pre_execution.to_dict(),
            "trace": self.trace.to_dict() if self.trace is not None else None,
        }


@dataclass(frozen=True)
class ReuseScenarioAnalysis:
    """Economic projection for a specific workload reuse scenario N."""

    scenario_n: int
    baseline_expected_tokens: int
    static_expected_tokens: int
    researcher_expected_tokens: int
    static_net_savings_tokens: int
    researcher_net_savings_tokens: int
    static_net_benefit_usd: str
    researcher_net_benefit_usd: str
    best_strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BreakEvenAnalysis:
    """Lifecycle opportunity and break-even model across reuse scenarios."""

    target_reuse_n: int
    lifecycle_overhead_tokens: int
    lifecycle_overhead_usd: str
    static_construction_tokens: int
    static_construction_usd: str
    expected_token_delta_static: int
    expected_token_delta_researcher: int
    candidate_success_probability: float
    risk_adjusted_delta_researcher: int
    break_even_n_static: int | None
    break_even_n_researcher: int | None
    scenarios: tuple[ReuseScenarioAnalysis, ...]
    telemetry_status: str = "complete"

    def to_dict(self) -> dict[str, Any]:
        return {
            "break_even_n_researcher": self.break_even_n_researcher,
            "break_even_n_static": self.break_even_n_static,
            "candidate_success_probability": self.candidate_success_probability,
            "expected_token_delta_researcher": self.expected_token_delta_researcher,
            "expected_token_delta_static": self.expected_token_delta_static,
            "lifecycle_overhead_tokens": self.lifecycle_overhead_tokens,
            "lifecycle_overhead_usd": self.lifecycle_overhead_usd,
            "risk_adjusted_delta_researcher": self.risk_adjusted_delta_researcher,
            "scenarios": [s.to_dict() for s in self.scenarios],
            "static_construction_tokens": self.static_construction_tokens,
            "static_construction_usd": self.static_construction_usd,
            "target_reuse_n": self.target_reuse_n,
            "telemetry_status": self.telemetry_status,
        }


@dataclass(frozen=True)
class GateDecision:
    """Final decision rendered by the Adaptive Optimization Gate."""

    decision: str  # "no_change", "static", "researcher"
    reason_code: str
    rationale: str
    features: GateFeatures
    break_even: BreakEvenAnalysis
    evaluation_overhead_ms: float
    gate_tokens: int = 0
    policy_version: str = "1.0.0"
    policy_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "break_even_analysis": self.break_even.to_dict(),
            "decision": self.decision,
            "evaluation_overhead_ms": self.evaluation_overhead_ms,
            "features": self.features.to_dict(),
            "gate_tokens": self.gate_tokens,
            "policy_hash": self.policy_hash,
            "policy_version": self.policy_version,
            "rationale": self.rationale,
            "reason_code": self.reason_code,
        }


def extract_pre_execution_features(
    task: CodingTask,
    repo_root: Path | None = None,
) -> PreExecutionFeatures:
    """Extract inexpensive static repository and task features before execution.

    Scans the repository structure without modifying files or invoking agents.
    """
    root = repo_root or getattr(task, "repo_source", None)
    file_count = 0
    py_count = 0
    total_lines = 0
    max_depth = 0

    if root is not None and isinstance(root, Path) and root.is_dir():
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            parts = p.relative_to(root).parts
            # Exclude VCS, cache, and build directories
            if any(
                part.startswith(".")
                or part in ("__pycache__", "build", "dist", ".pytest_cache", ".eggs", "site-packages")
                for part in parts
            ):
                continue
            file_count += 1
            depth = len(parts)
            max_depth = max(max_depth, depth)
            if p.suffix == ".py":
                py_count += 1
                try:
                    with p.open("r", encoding="utf-8", errors="ignore") as f:
                        total_lines += sum(1 for _ in f)
                except OSError:
                    pass

    desc = getattr(task, "description", "") or ""
    task_type = getattr(task, "task_type", "navigation_sensitive")
    target_file = getattr(task, "target_file", "") or ""

    # Check if direct-file control: explicit task_type or filename stated directly in task prompt
    is_direct = (
        task_type == "direct_file_control"
        or (target_file and target_file in desc)
        or (target_file and target_file.split("/")[-1] in desc and "/" in desc)
    )

    path_pattern = re.compile(r"\b[\w\-_/]+\.py\b")
    mentions_path = bool(path_pattern.search(desc) or target_file in desc)

    return PreExecutionFeatures(
        repo_file_count=file_count,
        repo_python_file_count=py_count,
        repo_total_lines=total_lines,
        repo_max_directory_depth=max_depth,
        task_type=task_type,
        is_direct_file=bool(is_direct),
        problem_statement_chars=len(desc),
        problem_statement_words=len(desc.split()),
        problem_mentions_path=mentions_path,
        repo_name=getattr(task, "repo_name", "unknown"),
    )


def extract_trace_features(
    runs_or_events: Sequence[Any],
) -> TraceFeatures | None:
    """Extract execution telemetry features strictly from baseline training runs/events.

    Returns None if runs_or_events is empty.
    """
    if not runs_or_events:
        return None

    # Discriminate between CodingAgentRun objects and ToolEvent objects
    tool_events: list[ToolEvent] = []
    total_calls = 0
    total_failed_calls = 0
    input_tokens = 0
    output_tokens = 0
    turns = 0
    all_success = True
    telemetry_complete = True

    first_item = runs_or_events[0]
    if hasattr(first_item, "tool_events"):
        # Sequence of CodingAgentRun
        for r in runs_or_events:
            total_calls += getattr(r, "tool_calls", 0)
            total_failed_calls += getattr(r, "failed_tool_calls", 0)
            input_tokens += getattr(r, "input_tokens", 0)
            output_tokens += getattr(r, "output_tokens", 0)
            turns += getattr(r, "turns", 0)
            if not getattr(r, "success", False):
                all_success = False
            if not getattr(r, "telemetry_complete", True):
                telemetry_complete = False
            tool_events.extend(getattr(r, "tool_events", ()))
    elif isinstance(first_item, ToolEvent):
        # Direct ToolEvents
        tool_events = list(runs_or_events)
        total_calls = len(tool_events)
        total_failed_calls = sum(1 for e in tool_events if not e.success)
        turns = max((e.turn_index for e in tool_events), default=1)
        all_success = total_failed_calls == 0
    else:
        return None

    search_calls = 0
    read_calls = 0
    tool_bytes = 0
    read_args_hashes: set[str] = set()

    for event in tool_events:
        tool_bytes += event.result_bytes
        if event.tool_name in ("search_files", "grep_search", "list_directory"):
            search_calls += 1
        elif event.tool_name == "read_file":
            read_calls += 1
            read_args_hashes.add(event.arguments_sha256)

    diagnoses = diagnose_traces(tool_events)
    diag_map = {d.kind: d.observation for d in diagnoses}

    repeated_reads = diag_map.get("repeated_file_read", 0)
    repeated_searches = diag_map.get("repeated_search", 0)
    nav_loops = diag_map.get("navigation_loop", 0)
    empty_searches = diag_map.get("empty_search", 0)
    tool_failures = diag_map.get("tool_failure", total_failed_calls)
    large_outputs = diag_map.get("large_tool_output", 0)

    distinct_files = len(read_args_hashes)
    search_call_ratio = search_calls / max(1, total_calls)
    search_dispersion_ratio = distinct_files / max(1, read_calls) if read_calls else 0.0
    prompt_growth_rate = input_tokens / max(1, turns) if turns else 0.0
    total_tokens = input_tokens + output_tokens

    return TraceFeatures(
        total_tool_calls=total_calls,
        search_tool_calls=search_calls,
        read_tool_calls=read_calls,
        search_call_ratio=round(search_call_ratio, 4),
        repeated_file_reads=repeated_reads,
        repeated_searches=repeated_searches,
        navigation_loops=nav_loops,
        empty_searches=empty_searches,
        tool_failures=tool_failures,
        distinct_files_read=distinct_files,
        search_dispersion_ratio=round(search_dispersion_ratio, 4),
        turns_taken=turns,
        prompt_tokens_growth_rate=round(prompt_growth_rate, 2),
        tool_result_bytes_total=tool_bytes,
        large_tool_outputs=large_outputs,
        baseline_success=all_success,
        baseline_total_tokens=total_tokens,
        baseline_prompt_tokens=input_tokens,
        baseline_output_tokens=output_tokens,
        telemetry_complete=telemetry_complete,
    )


def build_gate_features(
    task: CodingTask,
    repo_root: Path | None = None,
    training_runs: Sequence[Any] | None = None,
    *,
    is_holdout: bool = False,
) -> GateFeatures:
    """Aggregate pre-execution and trace features while enforcing split isolation.

    CRITICAL: When is_holdout is True, trace features are strictly forbidden to ensure
    no baseline run is collected on holdout tasks for free.
    """
    pre = extract_pre_execution_features(task, repo_root)
    trace = None
    if not is_holdout and training_runs:
        trace = extract_trace_features(training_runs)

    return GateFeatures(
        pre_execution=pre,
        trace=trace,
        is_holdout=is_holdout,
    )


def evaluate_break_even(
    features: GateFeatures,
    policy: OptimizationBudgetPolicy,
    target_reuse_n: int | None = None,
    actual_overhead_tokens: int | None = None,
    actual_overhead_usd: Decimal | None = None,
) -> BreakEvenAnalysis:
    """Calculate the opportunity and break-even model across N in (1, 10, 100, 1000)."""
    target_n = target_reuse_n or policy.default_reuse_n

    # 1. Baseline cost per task
    if features.trace is not None and features.trace.baseline_total_tokens > 0:
        base_tokens = features.trace.baseline_total_tokens
    else:
        base_tokens = policy.estimated_baseline_tokens_per_task

    # 2. Static strategy cost and expected delta
    static_const_tokens = policy.estimated_static_construction_tokens
    static_const_usd = Decimal("0.000005")  # negligible construction compute (<10ms)

    if features.pre_execution.is_direct_file:
        expected_delta_static = 0
    else:
        if features.trace is not None:
            # Navigation waste in observed traces indicates potential savings from static index
            observed_waste = (
                features.trace.repeated_file_reads * 400
                + features.trace.empty_searches * 600
                + features.trace.navigation_loops * 1000
            )
            expected_delta_static = min(
                policy.estimated_static_token_savings_nav,
                max(400, observed_waste),
            )
        else:
            # Pre-execution: multi-file repository navigation benefit
            if features.pre_execution.repo_file_count > 4:
                expected_delta_static = policy.estimated_static_token_savings_nav
            else:
                expected_delta_static = 400

    break_even_n_static: int | None = 1 if expected_delta_static > 0 else None

    # 3. Researcher lifecycle cost and expected delta
    lifecycle_tokens = (
        actual_overhead_tokens
        if actual_overhead_tokens is not None
        else policy.estimated_researcher_lifecycle_tokens
    )
    if actual_overhead_usd is not None:
        lifecycle_usd_val = actual_overhead_usd
    else:
        # Standard estimate: ~60s of local GPU compute at configured rate
        lifecycle_usd_val = (Decimal("60.0") / Decimal("3600.0")) * policy.local_compute_usd_per_hour

    # Candidate acceptance probability
    if features.pre_execution.is_direct_file:
        cand_p = 0.0
    elif features.trace is not None:
        if features.trace.navigation_loops > 0 or features.trace.repeated_searches > 0:
            cand_p = 0.75
        elif features.trace.search_tool_calls > 1:
            cand_p = 0.55
        else:
            cand_p = 0.20
    else:
        if features.pre_execution.repo_file_count > 4:
            cand_p = 0.65
        else:
            cand_p = 0.30

    cand_delta = policy.estimated_researcher_token_savings_nav
    risk_adjusted_delta = round(
        cand_p * cand_delta - (1.0 - cand_p) * policy.regression_risk_token_penalty
    )
    risk_adjusted_delta = max(risk_adjusted_delta, 0)

    if risk_adjusted_delta > 0:
        break_even_n_res: int | None = (lifecycle_tokens + risk_adjusted_delta - 1) // risk_adjusted_delta
    else:
        break_even_n_res = None

    # 4. Scenarios evaluation across N in (1, 10, 100, 1000)
    scenarios: list[ReuseScenarioAnalysis] = []
    # Standard local token pricing proxy for UI display: ~$2/hr / ~100k tokens/hr
    usd_per_token = Decimal("0.000002")

    for n_val in (1, 10, 100, 1000):
        base_exp = n_val * base_tokens
        stat_exp = static_const_tokens + n_val * max(0, base_tokens - expected_delta_static)
        stat_net = n_val * expected_delta_static - static_const_tokens

        res_exp = lifecycle_tokens + n_val * max(0, base_tokens - risk_adjusted_delta)
        res_net = n_val * risk_adjusted_delta - lifecycle_tokens

        stat_net_usd = (Decimal(stat_net) * usd_per_token) - static_const_usd
        res_net_usd = (Decimal(res_net) * usd_per_token) - lifecycle_usd_val

        # Determine best strategy at scenario n_val
        if stat_net <= 0 and res_net <= 0:
            best = "no_change"
        elif stat_net > 0 and res_net <= 0:
            best = "static"
        elif res_net > stat_net and policy.allow_researcher:
            best = "researcher"
        else:
            best = "static"

        scenarios.append(
            ReuseScenarioAnalysis(
                scenario_n=n_val,
                baseline_expected_tokens=base_exp,
                static_expected_tokens=stat_exp,
                researcher_expected_tokens=res_exp,
                static_net_savings_tokens=stat_net,
                researcher_net_savings_tokens=res_net,
                static_net_benefit_usd=f"{stat_net_usd:.6f}",
                researcher_net_benefit_usd=f"{res_net_usd:.6f}",
                best_strategy=best,
            )
        )

    telemetry_status = "complete"
    if features.trace is not None and not features.trace.telemetry_complete:
        telemetry_status = "incomplete"

    return BreakEvenAnalysis(
        target_reuse_n=target_n,
        lifecycle_overhead_tokens=lifecycle_tokens,
        lifecycle_overhead_usd=f"{lifecycle_usd_val:.6f}",
        static_construction_tokens=static_const_tokens,
        static_construction_usd=f"{static_const_usd:.6f}",
        expected_token_delta_static=expected_delta_static,
        expected_token_delta_researcher=cand_delta,
        candidate_success_probability=cand_p,
        risk_adjusted_delta_researcher=risk_adjusted_delta,
        break_even_n_static=break_even_n_static,
        break_even_n_researcher=break_even_n_res,
        scenarios=tuple(scenarios),
        telemetry_status=telemetry_status,
    )


class OptimizationGate:
    """Adaptive gate deciding between NO_CHANGE, STATIC, and RESEARCHER strategies."""

    def __init__(self, policy: OptimizationBudgetPolicy | None = None):
        self.policy = policy or OptimizationBudgetPolicy()

    def decide(
        self,
        task: CodingTask,
        repo_root: Path | None = None,
        training_runs: Sequence[Any] | None = None,
        *,
        is_holdout: bool = False,
        target_reuse_n: int | None = None,
        current_research_calls: int = 0,
        current_evaluations: int = 0,
        current_research_tokens: int = 0,
        current_compute_seconds: float = 0.0,
        actual_overhead_tokens: int | None = None,
        actual_overhead_usd: Decimal | None = None,
    ) -> GateDecision:
        """Render a deterministic, evidence-backed optimization decision.

        Enforces:
        - Strict budget limits (calls, evaluations, tokens, compute time).
        - Direct file negative control abstention (NO_CHANGE).
        - Telemetry completeness checks (fail closed on incomplete telemetry).
        - Break-even viability across workload reuse N.
        """
        start_time = time.perf_counter()
        target_n = target_reuse_n or self.policy.default_reuse_n

        # 1. Feature extraction
        features = build_gate_features(
            task=task,
            repo_root=repo_root,
            training_runs=training_runs,
            is_holdout=is_holdout,
        )

        # 2. Break-even analysis
        break_even = evaluate_break_even(
            features=features,
            policy=self.policy,
            target_reuse_n=target_n,
            actual_overhead_tokens=actual_overhead_tokens,
            actual_overhead_usd=actual_overhead_usd,
        )

        decision: str = GateDecisionType.NO_CHANGE.value
        reason_code: str = GateReasonCode.NEGATIVE_EXPECTED_NET_SAVINGS.value
        rationale: str = ""

        # Gate Check 1: Incomplete telemetry -> fail closed
        if break_even.telemetry_status == "incomplete":
            decision = GateDecisionType.NO_CHANGE.value
            reason_code = GateReasonCode.INCOMPLETE_TELEMETRY_FAIL_CLOSED.value
            rationale = (
                "Telemetry from previous execution is incomplete or missing required counters; "
                "gate fails closed and chooses NO_CHANGE to avoid unmeasured optimization risk."
            )
            overhead_ms = (time.perf_counter() - start_time) * 1000.0
            return GateDecision(
                decision=decision,
                reason_code=reason_code,
                rationale=rationale,
                features=features,
                break_even=break_even,
                evaluation_overhead_ms=round(overhead_ms, 3),
                policy_version=self.policy.version,
                policy_hash=self.policy.compute_policy_hash(),
            )

        # Gate Check 2: Direct-file negative controls
        if features.pre_execution.is_direct_file or getattr(task, "task_type", "") == "direct_file_control":
            decision = GateDecisionType.NO_CHANGE.value
            reason_code = GateReasonCode.DIRECT_FILE_NEGATIVE_CONTROL.value
            rationale = (
                f"Task '{task.task_id}' is a direct-file control or negative control where target file "
                f"location is known upfront; repository navigation optimization produces zero or negative net value."
            )
            overhead_ms = (time.perf_counter() - start_time) * 1000.0
            return GateDecision(
                decision=decision,
                reason_code=reason_code,
                rationale=rationale,
                features=features,
                break_even=break_even,
                evaluation_overhead_ms=round(overhead_ms, 3),
                policy_version=self.policy.version,
                policy_hash=self.policy.compute_policy_hash(),
            )

        # Gate Check 3: Baseline trace navigation waste check (when trace is available)
        if (
            features.trace is not None
            and features.trace.navigation_loops == 0
            and features.trace.repeated_file_reads == 0
            and features.trace.search_tool_calls <= 1
            and features.trace.empty_searches == 0
        ):
            decision = GateDecisionType.NO_CHANGE.value
            reason_code = GateReasonCode.NO_NAVIGATION_WASTE_OBSERVED.value
            rationale = (
                "Baseline training trace shows zero navigation loops, zero repeated file reads, and "
                "minimal search tool calls; agent already navigates efficiently, so optimization is unjustified."
            )
            overhead_ms = (time.perf_counter() - start_time) * 1000.0
            return GateDecision(
                decision=decision,
                reason_code=reason_code,
                rationale=rationale,
                features=features,
                break_even=break_even,
                evaluation_overhead_ms=round(overhead_ms, 3),
                policy_version=self.policy.version,
                policy_hash=self.policy.compute_policy_hash(),
            )

        # Gate Check 4: Hard Budget Limits
        hard_budget_exceeded = False
        budget_reasons: list[str] = []
        if current_research_calls >= self.policy.max_researcher_calls:
            hard_budget_exceeded = True
            budget_reasons.append(f"researcher calls limit reached ({current_research_calls}/{self.policy.max_researcher_calls})")
        if current_evaluations >= self.policy.max_candidate_evaluations:
            hard_budget_exceeded = True
            budget_reasons.append(f"candidate evaluations limit reached ({current_evaluations}/{self.policy.max_candidate_evaluations})")
        if current_research_tokens >= self.policy.max_research_tokens:
            hard_budget_exceeded = True
            budget_reasons.append(f"research token budget reached ({current_research_tokens}/{self.policy.max_research_tokens})")
        if current_compute_seconds >= self.policy.max_compute_time_seconds:
            hard_budget_exceeded = True
            budget_reasons.append(f"compute time cap reached ({current_compute_seconds:.1f}s/{self.policy.max_compute_time_seconds}s)")

        if hard_budget_exceeded:
            if break_even.expected_token_delta_static > 0 and self.policy.allow_static:
                decision = GateDecisionType.STATIC.value
                reason_code = GateReasonCode.RESEARCHER_BUDGET_EXCEEDED.value
                rationale = (
                    f"Researcher budget exceeded ({'; '.join(budget_reasons)}); "
                    f"falling back to deterministic static index which delivers positive net savings without LLM overhead."
                )
            else:
                decision = GateDecisionType.NO_CHANGE.value
                reason_code = GateReasonCode.RESEARCHER_BUDGET_EXCEEDED.value
                rationale = (
                    f"Researcher budget exceeded ({'; '.join(budget_reasons)}) and static index offers no benefit; "
                    f"optimizer selects NO_CHANGE."
                )
            overhead_ms = (time.perf_counter() - start_time) * 1000.0
            return GateDecision(
                decision=decision,
                reason_code=reason_code,
                rationale=rationale,
                features=features,
                break_even=break_even,
                evaluation_overhead_ms=round(overhead_ms, 3),
                policy_version=self.policy.version,
                policy_hash=self.policy.compute_policy_hash(),
            )

        # Gate Check 5: Opportunity & Break-Even at target_n
        target_scenario = next(
            (s for s in break_even.scenarios if s.scenario_n == target_n),
            break_even.scenarios[2] if len(break_even.scenarios) > 2 else break_even.scenarios[-1],
        )

        base_tokens = (
            features.trace.baseline_total_tokens
            if features.trace is not None and features.trace.baseline_total_tokens > 0
            else self.policy.estimated_baseline_tokens_per_task
        )
        optimization_cost_ratio = break_even.lifecycle_overhead_tokens / max(1, target_n * base_tokens)

        if break_even.break_even_n_researcher is None or break_even.break_even_n_researcher > target_n:
            # Researcher cannot break even within target workload size
            if break_even.expected_token_delta_static > 0 and self.policy.allow_static:
                decision = GateDecisionType.STATIC.value
                reason_code = GateReasonCode.STATIC_DOMINATES_RESEARCHER.value
                rationale = (
                    f"Researcher break-even point (N*={break_even.break_even_n_researcher}) exceeds expected reuse N={target_n}; "
                    f"deterministic static index breaks even at N={break_even.break_even_n_static} and delivers "
                    f"{target_scenario.static_net_savings_tokens:,} net token savings."
                )
            else:
                decision = GateDecisionType.NO_CHANGE.value
                reason_code = GateReasonCode.INSUFFICIENT_WORKLOAD_REUSE.value
                rationale = (
                    f"Expected reuse N={target_n} is insufficient to amortize optimization overhead; "
                    f"researcher net savings is negative ({target_scenario.researcher_net_savings_tokens:,} tokens) "
                    f"and static delta is non-positive; optimizer selects NO_CHANGE."
                )
        elif optimization_cost_ratio > self.policy.max_optimization_cost_ratio:
            ratio_reason = f"optimization cost ratio {optimization_cost_ratio:.1%} exceeds maximum permitted {self.policy.max_optimization_cost_ratio:.1%}"
            if break_even.expected_token_delta_static > 0 and self.policy.allow_static:
                decision = GateDecisionType.STATIC.value
                reason_code = GateReasonCode.RESEARCHER_BUDGET_EXCEEDED.value
                rationale = (
                    f"Researcher budget exceeded ({ratio_reason}); "
                    f"falling back to deterministic static index which delivers positive net savings without LLM overhead."
                )
            else:
                decision = GateDecisionType.NO_CHANGE.value
                reason_code = GateReasonCode.RESEARCHER_BUDGET_EXCEEDED.value
                rationale = (
                    f"Researcher budget exceeded ({ratio_reason}) and static index offers no benefit; "
                    f"optimizer selects NO_CHANGE."
                )
        else:
            # Researcher breaks even at or before target_n and respects budget ratio!
            if break_even.candidate_success_probability < self.policy.min_confidence_threshold:
                if break_even.expected_token_delta_static > 0 and self.policy.allow_static:
                    decision = GateDecisionType.STATIC.value
                    reason_code = GateReasonCode.REGRESSION_RISK_EXCEEDS_THRESHOLD.value
                    rationale = (
                        f"Candidate success confidence ({break_even.candidate_success_probability:.2f}) is below "
                        f"threshold ({self.policy.min_confidence_threshold:.2f}); choosing deterministic static index."
                    )
                else:
                    decision = GateDecisionType.NO_CHANGE.value
                    reason_code = GateReasonCode.REGRESSION_RISK_EXCEEDS_THRESHOLD.value
                    rationale = (
                        f"Candidate success confidence ({break_even.candidate_success_probability:.2f}) is below "
                        f"threshold ({self.policy.min_confidence_threshold:.2f}); optimizer selects NO_CHANGE."
                    )
            elif (
                target_scenario.researcher_net_savings_tokens > target_scenario.static_net_savings_tokens
                and self.policy.allow_researcher
            ):
                decision = GateDecisionType.RESEARCHER.value
                reason_code = GateReasonCode.RESEARCHER_BREAK_EVEN_VIABLE.value
                rationale = (
                    f"Researcher is economically viable: breaks even at N*={break_even.break_even_n_researcher} <= {target_n}; "
                    f"projected net savings of {target_scenario.researcher_net_savings_tokens:,} tokens exceeds "
                    f"static index ({target_scenario.static_net_savings_tokens:,} tokens) with confidence {break_even.candidate_success_probability:.2f}."
                )
            elif break_even.expected_token_delta_static > 0 and self.policy.allow_static:
                decision = GateDecisionType.STATIC.value
                reason_code = GateReasonCode.STATIC_DOMINATES_RESEARCHER.value
                rationale = (
                    f"Deterministic static index delivers higher or equal net savings ({target_scenario.static_net_savings_tokens:,} tokens) "
                    f"at zero researcher risk compared to researcher ({target_scenario.researcher_net_savings_tokens:,} tokens)."
                )
            else:
                decision = GateDecisionType.NO_CHANGE.value
                reason_code = GateReasonCode.NEGATIVE_EXPECTED_NET_SAVINGS.value
                rationale = "Neither static nor researcher demonstrates positive net value; optimizer selects NO_CHANGE."
            # Researcher breaks even at or before target_n!
            if break_even.candidate_success_probability < self.policy.min_confidence_threshold:
                if break_even.expected_token_delta_static > 0 and self.policy.allow_static:
                    decision = GateDecisionType.STATIC.value
                    reason_code = GateReasonCode.REGRESSION_RISK_EXCEEDS_THRESHOLD.value
                    rationale = (
                        f"Candidate success confidence ({break_even.candidate_success_probability:.2f}) is below "
                        f"threshold ({self.policy.min_confidence_threshold:.2f}); choosing deterministic static index."
                    )
                else:
                    decision = GateDecisionType.NO_CHANGE.value
                    reason_code = GateReasonCode.REGRESSION_RISK_EXCEEDS_THRESHOLD.value
                    rationale = (
                        f"Candidate success confidence ({break_even.candidate_success_probability:.2f}) is below "
                        f"threshold ({self.policy.min_confidence_threshold:.2f}); optimizer selects NO_CHANGE."
                    )
            elif (
                target_scenario.researcher_net_savings_tokens > target_scenario.static_net_savings_tokens
                and self.policy.allow_researcher
            ):
                decision = GateDecisionType.RESEARCHER.value
                reason_code = GateReasonCode.RESEARCHER_BREAK_EVEN_VIABLE.value
                rationale = (
                    f"Researcher is economically viable: breaks even at N*={break_even.break_even_n_researcher} <= {target_n}; "
                    f"projected net savings of {target_scenario.researcher_net_savings_tokens:,} tokens exceeds "
                    f"static index ({target_scenario.static_net_savings_tokens:,} tokens) with confidence {break_even.candidate_success_probability:.2f}."
                )
            elif break_even.expected_token_delta_static > 0 and self.policy.allow_static:
                decision = GateDecisionType.STATIC.value
                reason_code = GateReasonCode.STATIC_DOMINATES_RESEARCHER.value
                rationale = (
                    f"Deterministic static index delivers higher or equal net savings ({target_scenario.static_net_savings_tokens:,} tokens) "
                    f"at zero researcher risk compared to researcher ({target_scenario.researcher_net_savings_tokens:,} tokens)."
                )
            else:
                decision = GateDecisionType.NO_CHANGE.value
                reason_code = GateReasonCode.NEGATIVE_EXPECTED_NET_SAVINGS.value
                rationale = "Neither static nor researcher demonstrates positive net value; optimizer selects NO_CHANGE."

        overhead_ms = (time.perf_counter() - start_time) * 1000.0
        return GateDecision(
            decision=decision,
            reason_code=reason_code,
            rationale=rationale,
            features=features,
            break_even=break_even,
            evaluation_overhead_ms=round(overhead_ms, 3),
            gate_tokens=0,
            policy_version=self.policy.version,
            policy_hash=self.policy.compute_policy_hash(),
        )
