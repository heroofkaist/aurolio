"""Benchmark comparison runner across Baseline, Static, and TokenPilot conditions."""
from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx2

from ..ollama_agent import CodingAgentRun, OllamaAgentConfig, OllamaTargetAgent
from ..optimization.candidates import Candidate, candidate_identity
from ..optimization.gate import OptimizationBudgetPolicy, OptimizationGate
from ..optimization.navigation import build_metadata_catalog, build_navigation_map
from ..optimization.ollama_provider import OllamaProposalProvider
from ..optimization.researcher import (
    LLMResearcher,
    MockLLMProposalProvider,
    ResearcherLimits,
    ResearchRequest,
)
from ..optimization.trace_analysis import diagnose_traces
from ..optimization.workspace import WorkspaceSnapshot
from ..tools import ToolEvent
from .protocol import ExperimentProtocol
from .tasks import (
    BENCHMARK_TASKS,
    DEFAULT_HOLDOUT_TASKS,
    DEFAULT_REPO_SOURCE,
    DEFAULT_TRAIN_TASKS,
    DEFAULT_VALIDATION_TASKS,
    CodingTask,
    get_task_by_id,
    validate_split_isolation,
)

LOCAL_COMPUTE_USD_PER_HOUR = Decimal("2.00")


def render_catalog_markdown(snapshot: WorkspaceSnapshot, *, ranking: str | None = None) -> str:
    """Render a human-and-model-readable navigation catalog markdown document."""
    catalog = build_metadata_catalog(snapshot, ranking=ranking)
    lines = [
        "# Repository Navigation Catalog",
        "",
        "This catalog indexes source modules, defined symbols, and search terms to accelerate code navigation.",
        "",
    ]
    for entry in catalog.payload["entries"]:
        path = entry["path"]
        symbols = [s["name"] for s in entry.get("symbols", [])]
        terms = entry.get("search_terms", [])
        lines.append(f"## `{path}`")
        if symbols:
            lines.append(f"- **Symbols**: {', '.join(f'`{sym}`' for sym in symbols)}")
        if terms:
            lines.append(f"- **Search Terms**: {', '.join(terms[:15])}")
        lines.append("")
    return "\n".join(lines)


def render_navigation_map_markdown(snapshot: WorkspaceSnapshot, *, match_policy: str = "any") -> str:
    """Render a term-postings navigation map markdown document."""
    nav_map = build_navigation_map(snapshot, match_policy=match_policy)
    lines = [
        "# Repository Navigation Map",
        "",
        f"Strategy: Term Postings (match_policy: {match_policy})",
        "",
    ]
    for entry in nav_map.payload["entries"]:
        term = entry["term"]
        paths = entry["paths"]
        lines.append(f"- `{term}`: {', '.join(paths)}")
    return "\n".join(lines)


def prepare_benchmark_workspace(
    repo_source: Path,
    target_workspace: Path,
    condition: str,
    *,
    selected_candidate: Candidate | None = None,
    allow_cross_repo: bool = False,
) -> dict[str, Any] | None:
    """Prepare a fresh, disposable benchmark workspace configured for the given arm.

    Materializes verified candidate or static navigation artifacts with separate
    recording of canonical artifact_hash and rendered_markdown_sha256.
    """
    if not repo_source.is_dir():
        raise FileNotFoundError(f"Repository source not found: {repo_source}")

    shutil.copytree(repo_source, target_workspace, dirs_exist_ok=True)
    snapshot = WorkspaceSnapshot.capture(target_workspace)

    if condition in (
        "baseline",
        "no_change",
        "prompt_control",
        "search_first_control",
        "legacy_editing",
        "structured_editing",
        "structured_v2_editing",
        "minimal_error_hint",
        "cheap_symbol_lookup",
        "adaptive_contextual_retrieval",
        "contextual_retrieval",
        "reliable_tools",
        "early_stop",
        "reliable_early_stop",
        "retry_early_stop",
        "feedback_early_stop",
        "guarded_early_stop",
        "guarded_feedback_early_stop",
        "early_stop_v2",
        "guarded_early_stop_v2",
        "baseline_file_hint",
        "baseline_localizer_hint",
    ):
        # Pure repo environment; no navigation index files added
        return None

    if condition in (
        "static",
        "static_catalog",
        "passive_static",
        "passive_static_catalog",
        "active_static",
        "active_static_catalog",
    ):
        t0 = time.perf_counter()
        catalog_md = render_catalog_markdown(snapshot)
        rendered_hash = hashlib.sha256(catalog_md.encode("utf-8")).hexdigest()
        catalog_path = target_workspace / "CATALOG.md"
        catalog_path.write_text(catalog_md, encoding="utf-8")
        raw_catalog = build_metadata_catalog(snapshot)
        mat_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # Validate materialized artifact independently
        if not catalog_path.is_file() or catalog_path.stat().st_size == 0:
            raise RuntimeError(f"Target catalog failed materialization: {catalog_path}")
        if hashlib.sha256(catalog_path.read_bytes()).hexdigest() != rendered_hash:
            raise RuntimeError(f"Target catalog checksum mismatch after writing: {catalog_path}")

        return {
            "artifact_type": "metadata_catalog",
            "artifact_hash": raw_catalog.artifact_hash,
            "target_repository_snapshot_hash": snapshot.content_hash,
            "target_artifact_canonical_hash": raw_catalog.artifact_hash,
            "rendered_markdown_sha256": rendered_hash,
            "file_name": "CATALOG.md",
            "source": (
                "deterministic_active_static_baseline"
                if "active_static" in condition
                else (
                    "selected_static_catalog"
                    if condition in ("static_catalog", "passive_static_catalog")
                    else "deterministic_static_baseline"
                )
            ),
            "target_artifact_validated": True,
            "materialization_elapsed_ms": mat_ms,
        }

    if condition == "tokenpilot":
        if selected_candidate is None:
            raise ValueError("TokenPilot condition requires a validated, selected Candidate from researcher")

        # Verify candidate identity
        expected_id = candidate_identity(
            selected_candidate.parent_hash,
            selected_candidate.transform,
            selected_candidate.parameters,
            selected_candidate.artifact_hash,
        )
        if selected_candidate.candidate_id != expected_id:
            raise ValueError(
                f"Candidate integrity error: candidate_id {selected_candidate.candidate_id!r} "
                f"does not match expected identity {expected_id!r}"
            )

        is_exact_repo = (selected_candidate.parent_hash == snapshot.content_hash)
        # Verify parent snapshot content_hash unless cross-repo strategy adaptation is permitted
        if not allow_cross_repo and not is_exact_repo:
            raise ValueError(
                f"Candidate parent snapshot mismatch: candidate expects {selected_candidate.parent_hash!r}, "
                f"workspace snapshot is {snapshot.content_hash!r}"
            )

        # In multi-repository benchmarks, candidate strategies are adapted to target workspaces
        if selected_candidate.transform not in ("navigation_map", "metadata_catalog"):
            raise ValueError(
                f"Unsupported candidate transform: {selected_candidate.transform!r}"
            )

        t0 = time.perf_counter()
        if selected_candidate.transform == "navigation_map":
            match_policy = selected_candidate.parameters.get("match_policy", "all")
            content_md = render_navigation_map_markdown(snapshot, match_policy=match_policy)
            raw_target_artifact = build_navigation_map(snapshot, match_policy=match_policy)
            file_name = "NAVIGATION.md"
            artifact_type = "navigation_map"
        else:
            ranking = selected_candidate.parameters.get("ranking", "keyword_overlap")
            content_md = render_catalog_markdown(snapshot, ranking=ranking)
            raw_target_artifact = build_metadata_catalog(snapshot, ranking=ranking)
            file_name = "CATALOG.md"
            artifact_type = "metadata_catalog"

        if is_exact_repo:
            target_artifact_hash = selected_candidate.artifact_hash
        else:
            target_artifact_hash = raw_target_artifact.artifact_hash

        rendered_hash = hashlib.sha256(content_md.encode("utf-8")).hexdigest()
        file_path = target_workspace / file_name
        file_path.write_text(content_md, encoding="utf-8")
        mat_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # Validate materialized target artifact independently
        if not file_path.is_file() or file_path.stat().st_size == 0:
            raise RuntimeError(f"Target artifact failed materialization: {file_path}")
        if hashlib.sha256(file_path.read_bytes()).hexdigest() != rendered_hash:
            raise RuntimeError(f"Target artifact checksum mismatch after writing: {file_path}")

        # Distinguish reusable optimization strategy from target repository artifact
        source_strategy = {
            "strategy_id": selected_candidate.candidate_id,
            "source_parent_hash": selected_candidate.parent_hash,
            "source_artifact_hash": selected_candidate.artifact_hash,
            "transform": selected_candidate.transform,
            "parameters": selected_candidate.parameters,
        }

        return {
            "candidate_id": selected_candidate.candidate_id,
            "strategy_id": selected_candidate.candidate_id,
            "transform": selected_candidate.transform,
            "parameters": selected_candidate.parameters,
            "artifact_type": artifact_type,
            "artifact_hash": target_artifact_hash,
            "target_repository_snapshot_hash": snapshot.content_hash,
            "target_artifact_canonical_hash": target_artifact_hash,
            "rendered_markdown_sha256": rendered_hash,
            "file_name": file_name,
            "source": (
                "accepted_researcher_candidate"
                if is_exact_repo
                else "adapted_cross_repository_strategy"
            ),
            "source_strategy": source_strategy,
            "is_cross_repo_adaptation": not is_exact_repo,
            "target_artifact_validated": True,
            "materialization_elapsed_ms": mat_ms,
        }

    if condition == "static_navigation_map":
        t0 = time.perf_counter()
        content_md = render_navigation_map_markdown(snapshot, match_policy="all")
        rendered_hash = hashlib.sha256(content_md.encode("utf-8")).hexdigest()
        file_path = target_workspace / "NAVIGATION.md"
        file_path.write_text(content_md, encoding="utf-8")
        raw_nav = build_navigation_map(snapshot, match_policy="all")
        mat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "artifact_type": "navigation_map",
            "artifact_hash": raw_nav.artifact_hash,
            "rendered_markdown_sha256": rendered_hash,
            "file_name": "NAVIGATION.md",
            "source": "deterministic_static_navigation_map",
            "target_artifact_validated": True,
            "materialization_elapsed_ms": mat_ms,
        }

    raise ValueError(f"Unknown condition: {condition}")


# Mined upstream files are large (median ~80 KB); bound each read so a turn fits the context window.
MINED_TASK_MAX_READ_LINES = 150
# Room left for one bounded read result (~150 lines) in the next prompt.
CONTEXT_GUARD_HEADROOM_TOKENS = 2_500


def _context_guard_tokens(task: Any, reservation: int | None, max_output_tokens: int) -> int | None:
    """Prompt size above which a mined-task attempt ends rather than risk silent truncation."""
    if getattr(task, "task_type", "") != "test_driven_repair" or not reservation:
        return None
    return int(reservation) - int(max_output_tokens) - CONTEXT_GUARD_HEADROOM_TOKENS


# Stage 11F: same as baseline, but the mined-task description also names the file the upstream fix changed.
FILE_HINT_CONDITIONS = frozenset({"baseline_file_hint"})


# Stage 11H: same as baseline, but the description adds the deployable localizer's hint, computed
# from the workspace, the failing test ids and one sandboxed run of those tests.
LOCALIZER_HINT_CONDITIONS = frozenset({"baseline_localizer_hint"})


def _task_description(task: Any, condition: str, localizer_hint: str | None = None) -> str:
    description = task.description
    if condition in FILE_HINT_CONDITIONS and getattr(task, "task_type", "") == "test_driven_repair":
        description = f"{description} The code to fix is in {task.target_file}."
    if condition in LOCALIZER_HINT_CONDITIONS and localizer_hint:
        description = f"{description} {localizer_hint}"
    return description


def _failing_test_ids(task: Any) -> list[str]:
    """Unittest ids named in a mined task's test command (the ids its description lists)."""
    command = list(getattr(task, "test_command", ()) or ())
    return [arg for arg in command[3:] if re.fullmatch(r"[\w.]+", arg) and "." in arg]


def _localizer_hint(task: Any, workspace: Path) -> dict[str, Any]:
    """Run the localizer on a copy of the workspace; never on upstream information."""
    from aurolio.localizer import LOCALIZER_VERSION, localize

    from .mining import run_tests_with_output

    started = time.perf_counter()
    test_ids = _failing_test_ids(task)
    package_dirs = list(getattr(task, "allowed_source_prefixes", ()) or ()) or None
    with tempfile.TemporaryDirectory(prefix="aurolio-localize-") as scratch:
        copy = Path(scratch) / "ws"
        shutil.copytree(workspace, copy, symlinks=False)
        _outcome, _elapsed, output = run_tests_with_output(copy, list(task.test_command), 60.0)
        result = localize(copy, test_ids, package_dirs=package_dirs, test_output=output)
    hint = result.hint()
    return {
        "version": LOCALIZER_VERSION,
        "hint": hint,
        "top_file": result.files[0][0] if result.files else None,
        "top_symbols": [s.qualname for s in result.symbols[:3]],
        "overhead_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


STAGE11B_STRATEGIES = {
    "baseline_localizer_hint": "localizer_hint",
    "baseline_file_hint": "file_localization_hint",
    "guarded_early_stop_v2": "edit_guard_with_early_stop_v2",
    "early_stop_v2": "early_stop_v2",
    "guarded_early_stop": "edit_guard_with_early_stop",
    "guarded_feedback_early_stop": "edit_guard_with_test_feedback_and_early_stop",
    "feedback_early_stop": "structured_test_feedback_with_early_stop",
    "retry_early_stop": "second_patch_with_early_stop",
    "early_stop": "early_stop",
    "reliable_tools": "tool_call_reliability",
    "reliable_early_stop": "tool_call_reliability_with_early_stop",
}


def _stage11b_primary_treatment(conditions: Any) -> str | None:
    """Pre-registered primary Stage 11B treatment, in order of the experiments that introduced each arm."""
    for condition in (
        "baseline_localizer_hint", "baseline_file_hint", "guarded_early_stop_v2", "early_stop_v2",
        "guarded_early_stop", "feedback_early_stop",
    ):
        if condition in conditions:
            return condition
    for condition in ("early_stop", "reliable_tools", "reliable_early_stop"):
        if condition in conditions:
            return condition
    return None


EARLY_STOP_RUN_KEYS = ("early_stop_policy", "early_stop_reason")
TEST_FEEDBACK_RUN_KEYS = ("test_feedback", "test_feedback_count")
EDIT_GUARD_RUN_KEYS = ("edit_guard", "edit_guard_reindented", "edit_guard_rejected")

RELIABILITY_RUN_KEYS = (
    "tool_reliability",
    "tool_call_repairs",
    "blocked_repeat_calls",
    "rejected_tool_calls",
    "tool_error_categories",
    "provider_errors_recovered",
    "usage_upper_bound_tokens",
)


def _reliability_fields(run: Any) -> dict[str, Any]:
    """Stage 11B telemetry, serialized only for runs recorded with the reliability layer."""
    fields: dict[str, Any] = {}
    if getattr(run, "tool_reliability", None):
        fields.update({key: getattr(run, key) for key in RELIABILITY_RUN_KEYS})
    if getattr(run, "early_stop_policy", None):
        fields.update({key: getattr(run, key) for key in EARLY_STOP_RUN_KEYS})
    if getattr(run, "test_feedback", None):
        fields.update({key: getattr(run, key) for key in TEST_FEEDBACK_RUN_KEYS})
    if getattr(run, "edit_guard", None):
        fields.update({key: getattr(run, key) for key in EDIT_GUARD_RUN_KEYS})
    if getattr(run, "localizer", None):
        fields["localizer"] = run.localizer
    return fields


@dataclass(frozen=True)
class ConditionSummary:
    condition: str
    tasks_attempted: int
    tasks_passed: int
    success_rate: float
    total_input_tokens: int
    total_cached_tokens: int | None
    total_uncached_tokens: int | None
    total_output_tokens: int
    total_tool_calls: int
    failed_tool_calls: int
    total_turns: int
    wall_clock_seconds: float
    model_duration_seconds: float
    estimated_local_compute_usd: str
    external_api_billing_usd: str = "0.00"
    telemetry_complete: bool = True
    cache_telemetry_complete: bool = True
    cache_dependent_cost_complete: bool = True
    estimated_cache_adjusted_cost_usd: str | None = None
    navigation_artifacts_accessed: int = 0
    total_navigation_artifact_reads: int = 0
    localized_target_count: int = 0
    total_patches_applied: int = 0
    valid_patch_count: int = 0
    valid_patch_rate: float = 0.0
    target_localization_rate: float = 0.0


@dataclass(frozen=True)
class BenchmarkReport:
    model: str
    tasks: tuple[str, ...]
    splits: dict[str, Any]
    conditions: dict[str, ConditionSummary]
    runs: list[dict[str, Any]]
    per_task_results: dict[str, dict[str, Any]]
    optimization_overhead: dict[str, Any]
    tokenpilot_delta_vs_baseline: dict[str, Any]
    tokenpilot_delta_vs_static: dict[str, Any]
    selected_decision: str = "no_change"
    selection_rationale: str = ""
    validation_evaluations: dict[str, Any] = field(default_factory=dict)
    selected_candidate: dict[str, Any] | None = None
    measurable_run: bool = True
    comparison_eligible: bool = False
    benchmark_mode: str = "independent_benchmark"
    materialized_artifacts: dict[str, Any] = field(default_factory=dict)
    runtime_configuration: dict[str, Any] = field(default_factory=dict)
    gate_decision: dict[str, Any] | None = None
    protocol: dict[str, Any] | None = None
    protocol_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "tasks": list(self.tasks),
            "splits": self.splits,
            "benchmark_mode": self.benchmark_mode,
            "conditions": {k: asdict(v) for k, v in self.conditions.items()},
            "runs": self.runs,
            "per_task_results": self.per_task_results,
            "optimization_overhead": self.optimization_overhead,
            "tokenpilot_delta_vs_baseline": self.tokenpilot_delta_vs_baseline,
            "tokenpilot_delta_vs_static": self.tokenpilot_delta_vs_static,
            "selected_decision": self.selected_decision,
            "selection_rationale": self.selection_rationale,
            "validation_evaluations": self.validation_evaluations,
            "selected_candidate": self.selected_candidate,
            "measurable_run": self.measurable_run,
            "comparison_eligible": self.comparison_eligible,
            "materialized_artifacts": self.materialized_artifacts,
            "runtime_configuration": self.runtime_configuration,
            "gate_decision": self.gate_decision,
            "protocol": self.protocol,
            "protocol_hash": self.protocol_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkReport:
        conditions = {
            k: ConditionSummary(**v) if isinstance(v, dict) else v
            for k, v in data.get("conditions", {}).items()
        }
        return cls(
            model=data["model"],
            tasks=tuple(data.get("tasks", ())),
            splits=data.get("splits", {}),
            conditions=conditions,
            runs=data.get("runs", []),
            per_task_results=data.get("per_task_results", {}),
            optimization_overhead=data.get("optimization_overhead", {}),
            tokenpilot_delta_vs_baseline=data.get("tokenpilot_delta_vs_baseline", {}),
            tokenpilot_delta_vs_static=data.get("tokenpilot_delta_vs_static", {}),
            selected_decision=data.get("selected_decision", "no_change"),
            selection_rationale=data.get("selection_rationale", ""),
            validation_evaluations=data.get("validation_evaluations", {}),
            selected_candidate=data.get("selected_candidate"),
            measurable_run=data.get("measurable_run", True),
            comparison_eligible=data.get("comparison_eligible", False),
            benchmark_mode=data.get("benchmark_mode", "independent_benchmark"),
            materialized_artifacts=data.get("materialized_artifacts", {}),
            runtime_configuration=data.get("runtime_configuration", {}),
            gate_decision=data.get("gate_decision"),
            protocol=data.get("protocol"),
            protocol_hash=data.get("protocol_hash"),
        )


class BenchmarkRunner:
    """Executes paired coding trials across Baseline, Static, and TokenPilot arms."""

    def __init__(
        self,
        config: OllamaAgentConfig,
        *,
        repo_source: Path = DEFAULT_REPO_SOURCE,
        http_client: httpx2.Client | None = None,
        tasks: Sequence[CodingTask] | None = None,
        train_tasks: Sequence[CodingTask] | None = None,
        validation_tasks: Sequence[CodingTask] | None = None,
        holdout_tasks: Sequence[CodingTask] | None = None,
        local_compute_rate_usd_per_hour: Decimal = LOCAL_COMPUTE_USD_PER_HOUR,
        optimization_gate: OptimizationGate | None = None,
        gate_policy: OptimizationBudgetPolicy | None = None,
        target_reuse_n: int = 100,
        use_adaptive_gate: bool = False,
    ):
        self.config = config
        self.repo_source = repo_source
        self.http_client = http_client
        self.compute_rate = local_compute_rate_usd_per_hour
        self.target_reuse_n = target_reuse_n
        self.use_adaptive_gate = use_adaptive_gate
        self.gate_policy = gate_policy or OptimizationBudgetPolicy(
            local_compute_usd_per_hour=self.compute_rate
        )
        self.gate = optimization_gate or OptimizationGate(policy=self.gate_policy)

        # Resolve explicit splits
        if train_tasks is not None or validation_tasks is not None or holdout_tasks is not None:
            self.train_tasks = tuple(train_tasks or ())
            self.validation_tasks = tuple(validation_tasks or ())
            self.holdout_tasks = tuple(holdout_tasks or ())
        elif tasks is not None:
            task_list = tuple(tasks)
            if len(task_list) >= 3 and len(task_list) % 3 == 0:
                n = len(task_list) // 3
                self.train_tasks = task_list[:n]
                self.validation_tasks = task_list[n : 2 * n]
                self.holdout_tasks = task_list[2 * n :]
            elif len(task_list) == 2:
                self.train_tasks = (task_list[0],)
                self.validation_tasks = (task_list[0],)
                self.holdout_tasks = (task_list[1],)
            else:
                self.train_tasks = task_list
                self.validation_tasks = ()
                self.holdout_tasks = task_list
        else:
            self.train_tasks = DEFAULT_TRAIN_TASKS
            self.validation_tasks = DEFAULT_VALIDATION_TASKS
            self.holdout_tasks = DEFAULT_HOLDOUT_TASKS

        # By default, primary benchmark comparison evaluates holdout tasks
        self.tasks = self.holdout_tasks or self.train_tasks
        self.materialized_artifacts: dict[str, Any] = {}

    def _verify_holdout_isolation(self) -> tuple[bool, str | None, str]:
        """Verify train/validation/holdout split isolation and determine benchmark mode.

        Returns:
            (holdout_sealed, unsealed_reason, benchmark_mode)
            benchmark_mode is either 'independent_benchmark' or 'smoke_only'.
        """
        train_ids = {t.task_id for t in self.train_tasks}
        val_ids = {t.task_id for t in self.validation_tasks}
        holdout_ids = {t.task_id for t in self.holdout_tasks}

        if not holdout_ids:
            return False, "no_holdout_tasks_evaluated", "smoke_only"

        total_unique = len(train_ids | val_ids | holdout_ids)
        if total_unique <= 1:
            return (
                False,
                "single_task_run: train, validation, and holdout cannot be scientifically isolated on a single task",
                "smoke_only",
            )

        if not train_ids or not val_ids:
            return (
                False,
                "incomplete_splits: train and validation splits must both be non-empty for independent benchmarks",
                "smoke_only",
            )

        train_val_overlap = train_ids & val_ids
        train_holdout_overlap = train_ids & holdout_ids
        val_holdout_overlap = val_ids & holdout_ids

        overlaps: list[str] = []
        if train_val_overlap:
            overlaps.append(f"train/validation overlap {sorted(train_val_overlap)}")
        if train_holdout_overlap:
            overlaps.append(f"train/holdout overlap {sorted(train_holdout_overlap)}")
        if val_holdout_overlap:
            overlaps.append(f"validation/holdout overlap {sorted(val_holdout_overlap)}")

        if overlaps:
            reason = f"split_contamination: {'; '.join(overlaps)}"
            return False, reason, "smoke_only"

        return True, None, "independent_benchmark"

    def _artifact_time_ms(self, run: CodingAgentRun) -> float:
        key = f"{run.condition}:{run.task_id}:{run.repetition}"
        metadata = self.materialized_artifacts.get(key, {})
        return float(metadata.get("materialization_elapsed_ms", 0.0))

    def _materialization_costs(
        self, condition_runs: Mapping[str, Sequence[CodingAgentRun]]
    ) -> dict[str, Decimal]:
        return {
            condition: (
                Decimal(str(round(sum(self._artifact_time_ms(run) for run in runs) / 1000, 4)))
                / Decimal(3600) * self.compute_rate
            )
            for condition, runs in condition_runs.items()
        }

    def run_arm(
        self,
        condition: str,
        *,
        tasks: Sequence[CodingTask] | None = None,
        selected_candidate: Candidate | None = None,
        deadline: float | None = None,
        allowed_source_prefixes: Sequence[str] | None = None,
        trusted_test_source: Path | None = None,
        repetition: int = 1,
        split: str = "holdout",
        authorize_prefix_expansion: bool = False,
        task_treatments: Mapping[str, str] | None = None,
        max_tokens_budget: int | None = None,
        max_context_tokens_per_turn: int | None = None,
        max_compute_cost_usd: Decimal | None = None,
        max_turns_budget: int | None = None,
        system_prompt: str | None = None,
        user_prompt_template: str | None = None,
        active_static_user_prompt_template: str | None = None,
        prompt_control_user_prompt_template: str | None = None,
        condition_prompts: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> list[CodingAgentRun]:
        target_tasks = tuple(tasks) if tasks is not None else self.tasks
        runs: list[CodingAgentRun] = []
        with OllamaTargetAgent(self.config, http_client=self.http_client) as agent:
            for task in target_tasks:
                task_repo_source = getattr(task, "repo_source", None) or self.repo_source
                private = task.sealed_grader
                task_test_source = None if private else trusted_test_source or task_repo_source

                # Resolve allowed_source_prefixes: every task uses its own security policy by default.
                # Explicit overrides are strictly checked to ensure they do not expand access beyond the
                # task's allowlist without deliberate authorization.
                task_policy = getattr(task, "allowed_source_prefixes", None)
                if allowed_source_prefixes is not None:
                    if not authorize_prefix_expansion and task_policy is not None:
                        for pfx in allowed_source_prefixes:
                            norm_pfx = pfx.rstrip("/")
                            if not any(
                                norm_pfx == base.rstrip("/") or norm_pfx.startswith(base.rstrip("/") + "/")
                                for base in task_policy
                            ):
                                raise PermissionError(
                                    f"Prefix override '{pfx}' expands access beyond task security policy "
                                    f"for task '{task.task_id}' ({task_policy}) without deliberate authorization"
                                )
                    task_allowed_prefixes = tuple(allowed_source_prefixes)
                else:
                    task_allowed_prefixes = task_policy or ("rsa", "tinydb")

                effective_task_condition = (
                    task_treatments.get(task.task_id, condition)
                    if task_treatments
                    else condition
                )

                with tempfile.TemporaryDirectory(prefix=f"tp-bench-{condition}-{task.task_id}-") as td:
                    workspace = Path(td)
                    artifact_meta = prepare_benchmark_workspace(
                        task_repo_source,
                        workspace,
                        effective_task_condition,
                        selected_candidate=selected_candidate,
                        allow_cross_repo=True,
                    )
                    artifact_key = f"{condition}:{task.task_id}:{repetition}"
                    if artifact_meta:
                        self.materialized_artifacts[artifact_key] = artifact_meta
                    else:
                        self.materialized_artifacts.pop(artifact_key, None)

                    aid = f"run-{condition}-{task.task_id}-{repetition}"
                    localizer_info = (
                        _localizer_hint(task, workspace)
                        if condition in LOCALIZER_HINT_CONDITIONS
                        and getattr(task, "task_type", "") == "test_driven_repair"
                        else None
                    )
                    run_result = agent.run_task(
                        task_id=task.task_id,
                        issue_description=_task_description(
                            task, condition, localizer_info["hint"] if localizer_info else None,
                        ),
                        test_command=task.test_command,
                        workspace=workspace,
                        condition=condition,
                        target_file=getattr(task, "target_file", None),
                        deadline=deadline,
                        allowed_source_prefixes=task_allowed_prefixes,
                        trusted_test_source=task_test_source,
                        sealed_grader=private.grade if private else None,
                        sandbox_tests=getattr(task, "task_type", "") == "test_driven_repair",
                        max_read_lines=MINED_TASK_MAX_READ_LINES
                        if getattr(task, "task_type", "") == "test_driven_repair" else None,
                        context_guard_tokens=_context_guard_tokens(
                            task, max_context_tokens_per_turn, self.config.max_tokens,
                        ),
                        repetition=repetition,
                        attempt_id=aid,
                        split=split,
                        effective_treatment=effective_task_condition,
                        max_tokens_budget=max_tokens_budget,
                        max_context_tokens_per_turn=max_context_tokens_per_turn,
                        max_compute_cost_usd=max_compute_cost_usd,
                        compute_rate=self.compute_rate,
                        max_turns_budget=max_turns_budget,
                        system_prompt=system_prompt,
                        user_prompt_template=user_prompt_template,
                        active_static_user_prompt_template=active_static_user_prompt_template,
                        prompt_control_user_prompt_template=prompt_control_user_prompt_template,
                        condition_prompts=condition_prompts,
                    )
                    if localizer_info is not None:
                        # The localizer runs before the agent; its time is part of the attempt's cost.
                        run_result = replace(
                            run_result,
                            wall_clock_ms=round(run_result.wall_clock_ms + localizer_info["overhead_ms"], 2),
                            localizer=localizer_info,
                        )
                    runs.append(run_result)
        return runs

    def run_researcher(
        self,
        *,
        trace_events: Sequence[ToolEvent] | None = None,
        deadline: float | None = None,
        budget_policy: OptimizationBudgetPolicy | None = None,
    ) -> tuple[Candidate | None, str, str, dict[str, Any], dict[str, Any]]:
        """Collect training traces, generate researcher proposals, and evaluate competing strategies.

        Evaluates proposed candidates against baseline and static strategies on validation tasks.
        Returns:
            (selected_candidate, decision, selection_rationale, validation_evaluations, overhead_info)
        """
        policy = budget_policy or self.gate_policy

        # Step 1: Collect research baseline training traces if not provided
        train_trace_tokens = 0
        train_trace_ms = 0.0
        events: list[ToolEvent] = []

        if trace_events is not None and len(trace_events) > 0:
            events.extend(trace_events)
        else:
            train_runs = self.run_arm("baseline", tasks=self.train_tasks, deadline=deadline)
            for r in train_runs:
                train_trace_tokens += r.input_tokens + r.output_tokens
                train_trace_ms += r.wall_clock_ms
                events.extend(r.tool_events)

        if not events:
            task_ref = self.train_tasks[0] if self.train_tasks else BENCHMARK_TASKS[0]
            events.append(
                ToolEvent(
                    event_id="e-init",
                    task_id=task_ref.task_id,
                    turn_index=1,
                    environment_id="baseline",
                    tool_name="read_file",
                    arguments_sha256="init",
                    result_bytes=100,
                    result_proxy_tokens=25,
                    result_item_count=1,
                    duration_ms=10.0,
                    success=True,
                    error_type=None,
                )
            )

        train_compute_usd = (Decimal(str(train_trace_ms / 1000.0)) / Decimal(3600)) * self.compute_rate

        # Step 2: Researcher proposal generation
        diagnoses = diagnose_traces(events)
        snapshot = WorkspaceSnapshot.capture(self.repo_source)

        limits = ResearcherLimits(
            max_proposals_per_response=2,
            max_calls_per_optimization=policy.max_researcher_calls,
            max_context_bytes=64000,
            max_response_bytes=64000,
            max_input_tokens=8192,
            max_output_tokens=2048,
            max_reserved_exposure_usd=Decimal("0.50"),
            max_duration_seconds=policy.max_compute_time_seconds,
        )

        if self.http_client is not None:
            researcher = LLMResearcher(MockLLMProposalProvider(), limits, mode="mock_llm")
        else:
            provider = OllamaProposalProvider(
                model=self.config.model,
                endpoint=self.config.endpoint,
                limits=limits,
                allow_local_inference=self.config.allow_local_inference,
            )
            researcher = LLMResearcher(provider, limits, mode="ollama")

        request = ResearchRequest(
            snapshot=snapshot,
            events=tuple(events),
            diagnoses=diagnoses,
            previous_outcomes=(),
            remaining_candidates=policy.max_candidate_evaluations,
            remaining_evaluations=policy.max_candidate_evaluations,
            expected_reuse_runs=len(self.holdout_tasks or self.tasks),
            deadline=deadline,
        )

        run = researcher.propose(request)
        proposed_candidates = list(run.candidates)

        researcher_tokens = 0
        if run.provider_usage:
            researcher_tokens = (
                run.provider_usage.uncached_input_tokens
                + run.provider_usage.cache_read_tokens
                + run.provider_usage.output_tokens
            )

        researcher_compute = (
            Decimal(str(run.elapsed_ms / 1000.0)) / Decimal(3600)
        ) * self.compute_rate

        # Step 3: Candidate Validation Gate
        val_tasks = self.validation_tasks or self.train_tasks
        validation_records: dict[str, Any] = {}
        val_eval_tokens = 0
        val_eval_ms = 0.0

        # Competing Strategy 1: Baseline (no change)
        val_base_runs = self.run_arm("baseline", tasks=val_tasks, deadline=deadline)
        base_passed = sum(1 for r in val_base_runs if r.success)
        base_rate = base_passed / len(val_base_runs) if val_base_runs else 0.0
        base_input_tokens = sum(r.input_tokens for r in val_base_runs)
        base_output_tokens = sum(r.output_tokens for r in val_base_runs)
        base_total_tokens = base_input_tokens + base_output_tokens
        base_tools = sum(r.tool_calls for r in val_base_runs)
        val_eval_tokens += base_total_tokens
        val_eval_ms += sum(r.wall_clock_ms for r in val_base_runs)

        validation_records["competing_strategy:baseline"] = {
            "tasks_attempted": len(val_base_runs),
            "tasks_passed": base_passed,
            "success_rate": base_rate,
            "input_tokens": base_input_tokens,
            "output_tokens": base_output_tokens,
            "total_tokens": base_total_tokens,
            "tool_calls": base_tools,
        }

        # Competing Strategy 2: Deterministic Static Index (CATALOG.md)
        val_static_runs = self.run_arm("static", tasks=val_tasks, deadline=deadline)
        static_passed = sum(1 for r in val_static_runs if r.success)
        static_rate = static_passed / len(val_static_runs) if val_static_runs else 0.0
        static_input_tokens = sum(r.input_tokens for r in val_static_runs)
        static_output_tokens = sum(r.output_tokens for r in val_static_runs)
        static_total_tokens = static_input_tokens + static_output_tokens
        static_tools = sum(r.tool_calls for r in val_static_runs)
        val_eval_tokens += static_total_tokens
        val_eval_ms += sum(r.wall_clock_ms + self._artifact_time_ms(r) for r in val_static_runs)

        validation_records["competing_strategy:static"] = {
            "tasks_attempted": len(val_static_runs),
            "tasks_passed": static_passed,
            "success_rate": static_rate,
            "input_tokens": static_input_tokens,
            "output_tokens": static_output_tokens,
            "total_tokens": static_total_tokens,
            "tool_calls": static_tools,
        }

        # Competing Strategies 3..N: Proposed LLM Candidates
        evaluated_candidates: list[tuple[Candidate, dict[str, Any]]] = []
        rejected_candidates: list[dict[str, str]] = []
        max_evals = policy.max_candidate_evaluations

        for eval_idx, cand in enumerate(proposed_candidates):
            if eval_idx >= max_evals:
                rejected_candidates.append({
                    "candidate_id": cand.candidate_id,
                    "reason": f"candidate evaluation budget cap reached ({max_evals} evaluations max)",
                })
                continue
            if (train_trace_tokens + researcher_tokens + val_eval_tokens) >= policy.max_research_tokens:
                rejected_candidates.append({
                    "candidate_id": cand.candidate_id,
                    "reason": f"research token budget cap reached ({policy.max_research_tokens} tokens max)",
                })
                continue
            if (train_trace_ms + run.elapsed_ms + val_eval_ms) >= (policy.max_compute_time_seconds * 1000.0):
                rejected_candidates.append({
                    "candidate_id": cand.candidate_id,
                    "reason": f"compute time cap reached ({policy.max_compute_time_seconds}s max)",
                })
                continue

            cand_runs = self.run_arm("tokenpilot", tasks=val_tasks, selected_candidate=cand, deadline=deadline)
            c_passed = sum(1 for r in cand_runs if r.success)
            c_rate = c_passed / len(cand_runs) if cand_runs else 0.0
            c_input_tokens = sum(r.input_tokens for r in cand_runs)
            c_output_tokens = sum(r.output_tokens for r in cand_runs)
            c_total_tokens = c_input_tokens + c_output_tokens
            c_tools = sum(r.tool_calls for r in cand_runs)
            val_eval_tokens += c_total_tokens
            val_eval_ms += sum(r.wall_clock_ms + self._artifact_time_ms(r) for r in cand_runs)

            c_summary = {
                "candidate_id": cand.candidate_id,
                "transform": cand.transform,
                "parameters": cand.parameters,
                "artifact_hash": cand.artifact_hash,
                "tasks_attempted": len(cand_runs),
                "tasks_passed": c_passed,
                "success_rate": c_rate,
                "input_tokens": c_input_tokens,
                "output_tokens": c_output_tokens,
                "total_tokens": c_total_tokens,
                "tool_calls": c_tools,
            }
            validation_records[f"candidate:{cand.candidate_id}"] = c_summary
            evaluated_candidates.append((cand, c_summary))

        # Step 4: Acceptance Decision Gate
        selected_candidate: Candidate | None = None
        decision: str = "no_change"
        rationale: str = ""

        # Find eligible candidates that meet quality criteria
        beneficial_candidates: list[tuple[Candidate, dict[str, Any]]] = []
        for cand, c_sum in evaluated_candidates:
            # Quality condition: success rate >= baseline and > 0
            quality_met = c_sum["success_rate"] >= base_rate and c_sum["tasks_passed"] > 0
            # Benefit condition: strictly fewer total tokens and input tokens than baseline, and at least as good as static
            token_benefit = (
                c_sum["input_tokens"] < base_input_tokens
                and c_sum["total_tokens"] < base_total_tokens
                and c_sum["total_tokens"] <= static_total_tokens
            )
            if quality_met and token_benefit:
                beneficial_candidates.append((cand, c_sum))
            else:
                reasons: list[str] = []
                if not quality_met:
                    reasons.append(f"quality regression or failure ({c_sum['success_rate']} vs baseline {base_rate})")
                if c_sum["input_tokens"] >= base_input_tokens or c_sum["total_tokens"] >= base_total_tokens:
                    reasons.append(
                        f"no token reduction over baseline (total: {c_sum['total_tokens']} vs {base_total_tokens}, input: {c_sum['input_tokens']} vs {base_input_tokens})"
                    )
                if c_sum["total_tokens"] > static_total_tokens:
                    reasons.append(
                        f"outperformed by static index (total: {c_sum['total_tokens']} vs static {static_total_tokens})"
                    )
                rejected_candidates.append({
                    "candidate_id": cand.candidate_id,
                    "reason": "; ".join(reasons) or "insufficient benefit",
                })

        if beneficial_candidates:
            # Pick candidate with lowest total tokens (break ties with fewer tool calls)
            beneficial_candidates.sort(
                key=lambda item: (item[1]["total_tokens"], item[1]["input_tokens"], item[1]["tool_calls"])
            )
            winning_cand, winning_sum = beneficial_candidates[0]
            selected_candidate = winning_cand
            decision = "candidate"
            rationale = (
                f"Candidate {winning_cand.candidate_id[:8]} validated: quality met "
                f"(success_rate: {winning_sum['success_rate']:.2f}, passed: {winning_sum['tasks_passed']}/{winning_sum['tasks_attempted']}); "
                f"total tokens reduced ({winning_sum['total_tokens']} vs baseline {base_total_tokens}, static {static_total_tokens}; "
                f"input: {winning_sum['input_tokens']} vs {base_input_tokens}; output: {winning_sum['output_tokens']} vs {base_output_tokens})."
            )
            for c, _ in beneficial_candidates[1:]:
                rejected_candidates.append({
                    "candidate_id": c.candidate_id,
                    "reason": "outperformed by winning candidate",
                })
        elif (
            static_rate >= base_rate
            and static_passed > 0
            and static_total_tokens < base_total_tokens
        ):
            decision = "static"
            rationale = (
                f"Deterministic static baseline (CATALOG.md) outperformed all proposals on validation "
                f"(total tokens: {static_total_tokens} vs baseline {base_total_tokens}; "
                f"input: {static_input_tokens} vs {base_input_tokens}; "
                f"tasks passed: {static_passed}/{len(val_static_runs)}); chose static baseline."
            )
        else:
            decision = "no_change"
            rationale = (
                f"No proposed candidate or static index demonstrated sufficient benefit over baseline "
                f"(baseline total tokens: {base_total_tokens}, input: {base_input_tokens}); optimizer chose NO CHANGE."
            )

        val_compute_usd = (Decimal(str(val_eval_ms / 1000.0)) / Decimal(3600)) * self.compute_rate
        total_overhead_tokens = train_trace_tokens + researcher_tokens + val_eval_tokens
        total_overhead_ms = train_trace_ms + run.elapsed_ms + val_eval_ms
        total_overhead_compute = train_compute_usd + researcher_compute + val_compute_usd

        candidate_data: dict[str, Any] | None = None
        if selected_candidate is not None:
            candidate_data = {
                "candidate_id": selected_candidate.candidate_id,
                "parent_hash": selected_candidate.parent_hash,
                "artifact_hash": selected_candidate.artifact_hash,
                "transform": selected_candidate.transform,
                "parameters": selected_candidate.parameters,
                "evidence_event_ids": list(selected_candidate.evidence_event_ids),
                "construction_tokens": total_overhead_tokens,
                "construction_cost_usd": f"{total_overhead_compute:.6f}",
                "application_status": "applied",
            }

        overhead_info = {
            "optimization_measured": True,
            "researcher_and_screening_tokens": total_overhead_tokens,
            "overhead_elapsed_ms": round(total_overhead_ms, 2),
            "overhead_local_compute_usd": f"{total_overhead_compute:.6f}",
            "research_trace_collection": {
                "tokens": train_trace_tokens,
                "elapsed_ms": round(train_trace_ms, 2),
                "compute_usd": f"{train_compute_usd:.6f}",
            },
            "researcher_inference": {
                "calls": run.calls,
                "tokens": researcher_tokens,
                "elapsed_ms": round(run.elapsed_ms, 2),
                "compute_usd": f"{researcher_compute:.6f}",
                "external_api_billing_usd": "0.00",
            },
            "validation_evaluations": {
                "evaluations_count": len(validation_records),
                "tokens": val_eval_tokens,
                "elapsed_ms": round(val_eval_ms, 2),
                "compute_usd": f"{val_compute_usd:.6f}",
                "rejected_candidates": rejected_candidates,
            },
            "total_overhead_tokens": total_overhead_tokens,
            "total_overhead_elapsed_ms": round(total_overhead_ms, 2),
            "total_overhead_compute_usd": f"{total_overhead_compute:.6f}",
            "candidate_selected": candidate_data,
        }

        return selected_candidate, decision, rationale, validation_records, overhead_info

    def run_protocol(
        self,
        protocol: ExperimentProtocol,
        *,
        deadline: float | None = None,
        require_sealed_holdout: bool = False,
        sealed_tasks: Mapping[str, CodingTask] | None = None,
    ) -> BenchmarkReport:
        """Execute a frozen, reproducible benchmark protocol strictly according to commitments.

        Enforces pre-registration constraints:
        - Validates active runner configuration matches frozen protocol parameters.
        - Validates ground-truth test file hashes match frozen hashes.
        - Executes strictly in the frozen alternating execution order.
        - Enforces total turn and wall-clock safety budgets.
        - Independently grades actual source-code repairs outside the agent turn loop.
        - Verifies whether the agent actually accessed the intended navigation artifact.
        - Disallows false or unearned savings claims.
        """
        # 1. Pre-flight verification
        is_legacy = (
            "recovery_policy_version" not in protocol.runtime_config
            or protocol.runtime_config.get("recovery_policy_version") == "legacy"
        )
        if is_legacy and (
            self.config.recovery_policy_version != "legacy"
            or self.config.max_truncation_recoveries > 0
            or self.config.max_no_tool_recoveries > 0
            or self.config.max_invalid_arg_recoveries > 0
        ):
            raise ValueError(
                f"Legacy protocol '{protocol.protocol_id}' cannot silently adopt upgraded recovery semantics "
                f"(runner recovery_policy_version={self.config.recovery_policy_version!r}, "
                f"max_truncation_recoveries={self.config.max_truncation_recoveries}). "
                "Replay under legacy semantics requires recovery_policy_version='legacy' with 0 recoveries, "
                "or migrate the protocol to current recovery semantics."
            )

        cfg_mismatches = protocol.validate_runtime_config(self.config)
        if cfg_mismatches:
            raise ValueError(
                f"Active runner configuration does not match frozen protocol: {'; '.join(cfg_mismatches)}"
            )

        prompt_violations = protocol.validate_prompt_integrity()
        if prompt_violations:
            raise ValueError(
                f"Prompt specification integrity check failed against frozen protocol: {'; '.join(prompt_violations)}"
            )

        # 2. Resolve tasks and validate against frozen specifications
        task_map: dict[str, CodingTask] = {}
        for t_spec in protocol.tasks:
            if t_spec.independent_audit_sha256:
                task = (sealed_tasks or {}).get(t_spec.task_id)
                if task is None or t_spec.split != "holdout":
                    raise ValueError(f"Task '{t_spec.task_id}': missing a qualified sealed holdout")
                task_map[t_spec.task_id] = task
                continue
            try:
                task_map[t_spec.task_id] = get_task_by_id(t_spec.task_id)
            except KeyError:
                raise ValueError(f"Task '{t_spec.task_id}' in protocol is not recognized in BENCHMARK_TASKS")

        task_violations: list[str] = []
        for t_spec in protocol.tasks:
            task_obj = task_map[t_spec.task_id]
            t_repo = getattr(task_obj, "repo_source", None) or self.repo_source
            task_violations.extend(
                protocol.validate_task_spec(task_obj, repo_sources={task_obj.repo_name: t_repo})
            )

        if task_violations:
            raise ValueError(
                f"Task specification integrity check failed against frozen protocol: {'; '.join(task_violations)}"
            )

        # 3. Scientific split isolation check and benchmark mode determination
        is_sealed, unsealed_reason, benchmark_mode = self._verify_holdout_isolation()
        protocol_holdout_ids = {t.task_id for t in protocol.tasks if t.split == "holdout"}
        if "active_static" in protocol.conditions:
            is_sealed = False
            unsealed_reason = (
                "exploratory_task_adaptation: ACTIVE_STATIC was motivated by prior inspection of this task; "
                "classified as exploratory smoke_only, not an independent generalization holdout"
            )
            benchmark_mode = "smoke_only"
        elif len(protocol.tasks) <= 1:
            is_sealed = False
            unsealed_reason = "single_task_run: train, validation, and holdout cannot be scientifically isolated on a single task"
            benchmark_mode = "smoke_only"
        elif len(protocol_holdout_ids) == 0:
            is_sealed = False
            unsealed_reason = "no_holdout_tasks_evaluated: run evaluated only training, development, or validation tasks"
            benchmark_mode = "smoke_only"
        elif len(protocol_holdout_ids) == 1:
            is_sealed = False
            unsealed_reason = "incomplete_holdout_split: holdout split contains fewer than 2 tasks; cannot claim independent generalization"
            benchmark_mode = "smoke_only"

        if is_sealed:
            protocol_split_violations = validate_split_isolation(protocol.tasks)
            if protocol_split_violations:
                is_sealed = False
                unsealed_reason = f"split_contamination: {'; '.join(protocol_split_violations)}"
                benchmark_mode = "smoke_only"

        if require_sealed_holdout and not is_sealed:
            raise ValueError(f"Cannot execute sealed holdout: {unsealed_reason}")

        # 4. Budget limits and monotonic deadline
        if not protocol.has_bounded_resources():
            raise ValueError("Frozen protocol requires positive finite resource budgets")
        max_total_turns = protocol.budgets.get("max_total_turns")
        max_total_wall_sec = protocol.budgets.get("max_total_wall_clock_seconds")
        max_total_tokens = protocol.budgets.get("max_total_tokens")
        max_context_tokens = protocol.budgets.get("max_context_tokens_per_turn")
        max_compute_usd_val = protocol.budgets.get("max_estimated_compute_usd")
        max_compute_usd = Decimal(str(max_compute_usd_val)) if max_compute_usd_val else None

        start_monotonic = time.perf_counter()
        protocol_deadline = start_monotonic + float(max_total_wall_sec) if max_total_wall_sec is not None else None
        effective_deadline = min(deadline, protocol_deadline) if (deadline and protocol_deadline) else (deadline or protocol_deadline)

        # 5. Execute strictly according to protocol.execution_order with hard intra-attempt budget enforcement
        self.materialized_artifacts.clear()
        all_runs: list[CodingAgentRun] = []
        condition_runs: dict[str, list[CodingAgentRun]] = {c: [] for c in protocol.conditions}
        cumulative_turns = 0
        cumulative_tokens = 0
        token_budget_unverified = False
        cumulative_wall_ms = 0.0
        cumulative_compute_usd = Decimal("0.0")

        for task_id, condition, rep in protocol.execution_order:
            task_obj = task_map[task_id]
            t_spec = next(t for t in protocol.tasks if t.task_id == task_id)
            aid = f"run-{condition}-{task_id}-{rep}"
            eff_treat = (
                "active_static"
                if condition in ("active_static", "active_static_catalog")
                else ("static" if condition in ("static", "static_catalog") else ("baseline" if condition == "baseline" else condition))
            )

            # Check if budgets are already exhausted before starting this attempt
            deadline_hit = effective_deadline is not None and time.perf_counter() >= effective_deadline
            tokens_hit = (
                max_total_tokens is not None
                and max_total_tokens - cumulative_tokens <= (max_context_tokens or 0)
            )
            turns_hit = max_total_turns is not None and cumulative_turns >= max_total_turns
            compute_hit = max_compute_usd is not None and cumulative_compute_usd >= max_compute_usd

            if token_budget_unverified or deadline_hit or tokens_hit or turns_hit or compute_hit:
                fail_reason = (
                    "token_budget_unverified"
                    if token_budget_unverified
                    else "deadline_exceeded"
                    if deadline_hit
                    else (
                        "token_budget_exceeded"
                        if tokens_hit
                        else (
                            "turn_budget_exceeded"
                            if turns_hit
                            else "compute_budget_exceeded"
                        )
                    )
                )
                aborted_run = CodingAgentRun(
                    task_id=task_id,
                    condition=condition,
                    success=False,
                    turns=0,
                    tool_calls=0,
                    failed_tool_calls=0,
                    modified_files=(),
                    input_tokens=0,
                    cached_tokens=None,
                    uncached_tokens=None,
                    output_tokens=0,
                    model_duration_ms=0.0,
                    wall_clock_ms=0.0,
                    tool_time_ms=0.0,
                    tool_events=(),
                    turn_diagnostics=(),
                    failure_reason=fail_reason,
                    task_output=f"Attempt aborted: protocol budget exhausted ({fail_reason})",
                    integrity_verified=True,
                    telemetry_complete=True,
                    cache_telemetry_complete=True,
                    accessed_navigation_artifact=False,
                    navigation_artifact_access_count=0,
                    navigation_artifact_paths=(),
                    repetition=rep,
                    attempt_id=aid,
                    split=t_spec.split,
                    effective_treatment=eff_treat,
                )
                all_runs.append(aborted_run)
                condition_runs.setdefault(condition, []).append(aborted_run)
                continue

            remaining_tokens = (max_total_tokens - cumulative_tokens) if max_total_tokens is not None else None
            remaining_turns = (max_total_turns - cumulative_turns) if max_total_turns is not None else None
            remaining_compute = (max_compute_usd - cumulative_compute_usd) if max_compute_usd is not None else None

            proto_sys_prompt = protocol.canonical_prompts.get("system_prompt")
            proto_user_template = protocol.canonical_prompts.get("user_prompt_template")
            proto_act_template = protocol.canonical_prompts.get("active_static_user_prompt_template")
            proto_pc_template = protocol.canonical_prompts.get("prompt_control_user_prompt_template")
            proto_arm_prompts = protocol.canonical_prompts.get("arm_prompts")

            arm_runs = self.run_arm(
                condition,
                tasks=[task_obj],
                repetition=rep,
                split=t_spec.split,
                deadline=effective_deadline,
                max_tokens_budget=remaining_tokens,
                max_context_tokens_per_turn=max_context_tokens,
                max_compute_cost_usd=remaining_compute,
                max_turns_budget=remaining_turns,
                system_prompt=proto_sys_prompt,
                user_prompt_template=proto_user_template,
                active_static_user_prompt_template=proto_act_template,
                prompt_control_user_prompt_template=proto_pc_template,
                condition_prompts=proto_arm_prompts,
            )
            for r in arm_runs:
                cumulative_turns += r.turns
                cumulative_tokens += r.input_tokens + r.output_tokens
                if max_context_tokens is not None and not r.telemetry_complete:
                    token_budget_unverified = True
                cumulative_wall_ms += r.wall_clock_ms
                cumulative_compute_usd += (Decimal(str(r.wall_clock_ms / 1000.0)) / Decimal(3600)) * self.compute_rate
                all_runs.append(r)
                condition_runs.setdefault(condition, []).append(r)

        # 5. Summaries
        summaries: dict[str, ConditionSummary] = {}
        for cond, runs in condition_runs.items():
            attempted = len(runs)
            passed = sum(1 for r in runs if r.success)
            input_tokens = sum(r.input_tokens for r in runs)
            output_tokens = sum(r.output_tokens for r in runs)
            cache_telemetry_complete = (
                attempted > 0
                and all(r.cache_telemetry_complete and r.cached_tokens is not None for r in runs)
            )
            if cache_telemetry_complete:
                cached_tokens: int | None = sum(r.cached_tokens for r in runs if r.cached_tokens is not None)
                uncached_tokens: int | None = max(0, input_tokens - cached_tokens)
            else:
                cached_tokens = None
                uncached_tokens = None

            tool_calls = sum(r.tool_calls for r in runs)
            failed_tool_calls = sum(r.failed_tool_calls for r in runs)
            turns = sum(r.turns for r in runs)
            wall_sec = sum(r.wall_clock_ms for r in runs) / 1000.0
            model_sec = sum(r.model_duration_ms for r in runs) / 1000.0
            compute_usd = (Decimal(str(wall_sec)) / Decimal(3600)) * self.compute_rate
            telemetry_complete = (
                attempted > 0 and all(r.telemetry_complete and r.input_tokens >= 0 and r.output_tokens >= 0 for r in runs)
            )
            nav_accessed = sum(1 for r in runs if r.accessed_navigation_artifact)
            nav_reads = sum(r.navigation_artifact_access_count for r in runs)
            loc_count = sum(1 for r in runs if getattr(r, "localized_target_file", False))
            loc_rate = loc_count / attempted if attempted else 0.0
            patches_applied = sum(getattr(r, "patch_applied_count", 0) for r in runs)
            valid_patches = sum(1 for r in runs if getattr(r, "valid_patch_submitted", False))
            valid_rate = valid_patches / attempted if attempted else 0.0

            summaries[cond] = ConditionSummary(
                condition=cond,
                tasks_attempted=attempted,
                tasks_passed=passed,
                success_rate=passed / attempted if attempted else 0.0,
                total_input_tokens=input_tokens,
                total_cached_tokens=cached_tokens,
                total_uncached_tokens=uncached_tokens,
                total_output_tokens=output_tokens,
                total_tool_calls=tool_calls,
                failed_tool_calls=failed_tool_calls,
                total_turns=turns,
                wall_clock_seconds=round(wall_sec, 2),
                model_duration_seconds=round(model_sec, 2),
                estimated_local_compute_usd=f"{compute_usd:.6f}",
                external_api_billing_usd="0.00",
                telemetry_complete=telemetry_complete,
                cache_telemetry_complete=cache_telemetry_complete,
                cache_dependent_cost_complete=cache_telemetry_complete,
                estimated_cache_adjusted_cost_usd=None,
                navigation_artifacts_accessed=nav_accessed,
                total_navigation_artifact_reads=nav_reads,
                localized_target_count=loc_count,
                total_patches_applied=patches_applied,
                valid_patch_count=valid_patches,
                valid_patch_rate=valid_rate,
                target_localization_rate=loc_rate,
            )

        # 6. Per-task results
        per_task: dict[str, dict[str, Any]] = {}
        for t_spec in protocol.tasks:
            per_task[t_spec.task_id] = {}
            for cond in protocol.conditions:
                matching = [r for r in condition_runs.get(cond, []) if r.task_id == t_spec.task_id]
                t_att = len(matching)
                t_pass = sum(1 for r in matching if r.success)
                t_in = sum(r.input_tokens for r in matching)
                t_out = sum(r.output_tokens for r in matching)
                t_tools = sum(r.tool_calls for r in matching)
                t_cache_complete = t_att > 0 and all(
                    r.cache_telemetry_complete and r.cached_tokens is not None for r in matching
                )
                if t_cache_complete:
                    t_cache: int | None = sum(r.cached_tokens for r in matching if r.cached_tokens is not None)
                    t_uncached: int | None = max(0, t_in - t_cache)
                else:
                    t_cache = None
                    t_uncached = None
                per_task[t_spec.task_id][cond] = {
                    "attempts": t_att,
                    "passed": t_pass,
                    "success_rate": t_pass / t_att if t_att else 0.0,
                    "input_tokens": t_in,
                    "cached_tokens": t_cache,
                    "uncached_tokens": t_uncached,
                    "output_tokens": t_out,
                    "tool_calls": t_tools,
                    "cache_telemetry_complete": t_cache_complete,
                }

        measurable_run = len(all_runs) > 0 and all(r.telemetry_complete for r in all_runs)

        # 7. Delta vs Baseline
        base_summary = summaries.get("baseline") or summaries.get("legacy_editing")
        treatment_cond = (
            "active_static"
            if "active_static" in summaries
            else (
                "adaptive_contextual_retrieval"
                if "adaptive_contextual_retrieval" in summaries
                else (
                    "cheap_symbol_lookup"
                    if "cheap_symbol_lookup" in summaries
                    else (
                        "minimal_error_hint"
                        if "minimal_error_hint" in summaries
                        else (
                            "static"
                            if "static" in summaries
                            else (
                                "structured_v2_editing"
                                if "structured_v2_editing" in summaries
                                else (
                                    "structured_editing"
                                    if "structured_editing" in summaries
                                    else next((c for c in protocol.conditions if c not in ("baseline", "legacy_editing")), "static")
                                )
                            )
                        )
                    )
                )
            )
        )
        stage11b_primary = _stage11b_primary_treatment(summaries)
        if stage11b_primary is not None:
            # Stage 11B arms share the baseline environment and prompts; see _stage11b_primary_treatment.
            treatment_cond = stage11b_primary
        tp_summary = summaries.get(treatment_cond)

        delta_vs_base: dict[str, Any] = {}
        delta_vs_static: dict[str, Any] = {}
        comparison_eligible = False

        materialization_costs = self._materialization_costs(condition_runs)
        treatment_runs = condition_runs.get(treatment_cond, [])
        treatment_mat_ms = sum(self._artifact_time_ms(run) for run in treatment_runs)
        treatment_mat_sec = round(treatment_mat_ms / 1000.0, 4)
        overhead_compute_usd = materialization_costs.get(treatment_cond, Decimal(0))

        gate_runtime_ms = sum(getattr(r, "adaptive_gate_overhead_ms", 0.0) for r in treatment_runs)
        gate_runtime_sec = round(gate_runtime_ms / 1000.0, 4)
        gate_runtime_usd = (Decimal(str(gate_runtime_sec)) / Decimal(3600)) * self.compute_rate
        gate_interventions = sum(getattr(r, "adaptive_gate_interventions", 0) for r in treatment_runs)

        overhead_info = {
            "candidate_selected": None,
            "optimization_measured": True,
            "overhead_elapsed_ms": round(treatment_mat_ms + gate_runtime_ms, 2),
            "overhead_wall_clock_seconds": round(treatment_mat_sec + gate_runtime_sec, 4),
            "overhead_compute_cost_usd": f"{(overhead_compute_usd + gate_runtime_usd):.6f}",
            "overhead_local_compute_usd": f"{(overhead_compute_usd + gate_runtime_usd):.6f}",
            "gate_runtime_overhead_ms": round(gate_runtime_ms, 2),
            "gate_runtime_overhead_seconds": gate_runtime_sec,
            "gate_runtime_compute_usd": f"{gate_runtime_usd:.6f}",
            "gate_interventions_count": gate_interventions,
            "gate_already_included_in_wall_clock": True,
            "materialization_compute_usd_by_condition": {
                condition: f"{cost:.6f}" for condition, cost in materialization_costs.items()
            },
            "research_trace_collection": {"compute_usd": "0.000000", "elapsed_ms": 0.0, "tokens": 0},
            "researcher_and_screening_tokens": 0,
            "researcher_inference": {
                "calls": 0,
                "compute_usd": "0.000000",
                "elapsed_ms": 0.0,
                "external_api_billing_usd": "0.00",
                "tokens": 0,
            },
            "strategy": (
                "adaptive_contextual_retrieval"
                if "adaptive_contextual_retrieval" in treatment_cond
                else (
                    "cheap_symbol_lookup"
                    if "cheap_symbol_lookup" in treatment_cond
                    else (
                        "minimal_error_hint"
                        if "minimal_error_hint" in treatment_cond
                        else (
                            "deterministic_active_static_catalog"
                            if "active_static" in treatment_cond
                            else (
                                "session_scoped_structured_editing"
                                if "structured_v2" in treatment_cond
                                else (
                                    "structured_line_editing"
                                    if "structured_editing" in treatment_cond
                                    else "deterministic_static_catalog"
                                )
                            )
                        )
                    )
                )
            ),
            "total_overhead_compute_usd": f"{(overhead_compute_usd + gate_runtime_usd):.6f}",
            "total_overhead_elapsed_ms": round(treatment_mat_ms + gate_runtime_ms, 2),
            "total_overhead_tokens": 0,
            "validation_evaluations": {
                "compute_usd": "0.000000",
                "evaluations_count": 0,
                "rejected_candidates": [],
                "tokens": 0,
            },
        }

        if tp_summary is not None:
            overhead_info["treatment_condition"] = tp_summary.condition
            overhead_info["incremental_overhead_compute_usd"] = f"{overhead_compute_usd:.6f}"

        if base_summary and tp_summary:
            input_diff = tp_summary.total_input_tokens - base_summary.total_input_tokens
            output_diff = tp_summary.total_output_tokens - base_summary.total_output_tokens
            total_tokens_diff = (tp_summary.total_input_tokens + tp_summary.total_output_tokens) - (
                base_summary.total_input_tokens + base_summary.total_output_tokens
            )
            tasks_passed_diff = tp_summary.tasks_passed - base_summary.tasks_passed
            tasks_attempted_diff = tp_summary.tasks_attempted - base_summary.tasks_attempted
            tools_diff = tp_summary.total_tool_calls - base_summary.total_tool_calls
            turns_diff = tp_summary.total_turns - base_summary.total_turns
            input_pct = (
                (input_diff / base_summary.total_input_tokens) * 100.0
                if base_summary.total_input_tokens > 0
                else 0.0
            )
            total_tokens_pct = (
                (total_tokens_diff / (base_summary.total_input_tokens + base_summary.total_output_tokens)) * 100.0
                if (base_summary.total_input_tokens + base_summary.total_output_tokens) > 0
                else 0.0
            )
            success_diff = tp_summary.success_rate - base_summary.success_rate

            gross_input_token_savings = max(0, -input_diff)
            gross_output_token_savings = max(0, -output_diff)
            gross_total_token_savings = max(0, -total_tokens_diff)

            base_compute_usd = Decimal(base_summary.estimated_local_compute_usd)
            tp_compute_usd = Decimal(tp_summary.estimated_local_compute_usd)
            gross_economic_savings_usd = max(Decimal("0.000000"), base_compute_usd - tp_compute_usd)
            net_economic_savings_usd = (base_compute_usd - tp_compute_usd) - overhead_compute_usd

            cache_complete_both = base_summary.cache_telemetry_complete and tp_summary.cache_telemetry_complete

            readiness_only = protocol.acceptance_criteria.get("readiness_only") is True
            savings_eligible = not readiness_only
            ineligible_reasons = ["Frozen holdout readiness pilot"] if readiness_only else []

            if benchmark_mode == "smoke_only":
                savings_eligible = False
                ineligible_reasons.append(
                    "Smoke-only run or overlapping splits cannot be reported as independent benchmark savings"
                )
            if not measurable_run:
                savings_eligible = False
                ineligible_reasons.append("Incomplete provider token telemetry")
            if base_summary.tasks_passed == 0 and tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in both baseline and treatment arms")
            elif tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in treatment arm")
            if success_diff < 0:
                savings_eligible = False
                ineligible_reasons.append("Quality regression: treatment success rate is lower than baseline")

            # Check acceptance criterion: require artifact access for advantage
            acc_crit = protocol.acceptance_criteria
            if (
                acc_crit.get("require_artifact_access_for_advantage", True)
                and tp_summary.condition in ("static", "static_catalog", "passive_static", "passive_static_catalog", "active_static", "active_static_catalog")
                and tp_summary.navigation_artifacts_accessed == 0
            ):
                savings_eligible = False
                ineligible_reasons.append(
                    "Optimization artifact was not accessed by the agent: zero navigation artifact reads recorded"
                )

            if total_tokens_diff >= 0 and input_diff >= 0:
                savings_eligible = False
                ineligible_reasons.append("Zero or negative token reduction over baseline")

            comparison_eligible = (
                benchmark_mode == "independent_benchmark"
                and not readiness_only
                and measurable_run
                and base_summary.tasks_attempted > 0
                and tp_summary.tasks_attempted > 0
                and success_diff >= 0
                and tp_summary.tasks_passed > 0
            )
            positive_net_savings = (
                comparison_eligible and savings_eligible
                and gross_total_token_savings > 0 and net_economic_savings_usd > 0
            )

            delta_vs_base = {
                "base_compute_usd": f"{base_compute_usd:.6f}",
                "cache_dependent_cost_complete": cache_complete_both,
                "cache_telemetry_complete": cache_complete_both,
                "economic_cost_accounting": (
                    "Token reduction is a physical proxy; economic savings reflects local compute duration "
                    "minus total researcher, screening, and validation overhead in USD."
                ),
                "gross_economic_savings_usd": f"{gross_economic_savings_usd:.6f}",
                "gross_input_token_savings": gross_input_token_savings,
                "gross_output_token_savings": gross_output_token_savings,
                "gross_token_savings": gross_input_token_savings,
                "gross_total_token_savings": gross_total_token_savings,
                "input_tokens_diff": input_diff,
                "input_tokens_pct_change": round(input_pct, 2),
                "net_economic_savings_usd": f"{net_economic_savings_usd:.6f}",
                "net_input_token_savings": gross_input_token_savings,
                "net_token_savings": gross_input_token_savings,
                "net_total_token_savings": gross_total_token_savings,
                "output_tokens_diff": output_diff,
                "overhead_compute_usd": f"{overhead_compute_usd:.6f}",
                "positive_net_savings": positive_net_savings,
                "savings_eligible": savings_eligible,
                "savings_ineligible_reasons": ineligible_reasons,
                "significance_note": "insufficient sample size (N < 30) for statistical hypothesis testing",
                "statistically_significant": False,
                "success_rate_diff": round(success_diff, 4),
                "tasks_attempted_diff": tasks_attempted_diff,
                "tasks_passed_diff": tasks_passed_diff,
                "tool_calls_diff": tools_diff,
                "total_tokens_diff": total_tokens_diff,
                "total_tokens_pct_change": round(total_tokens_pct, 2),
                "treatment_compute_usd": f"{tp_compute_usd:.6f}",
                "turns_diff": turns_diff,
            }

        serialized_runs = [
            {
                **_reliability_fields(r),
                "accessed_navigation_artifact": r.accessed_navigation_artifact,
                "adaptive_gate_interventions": getattr(r, "adaptive_gate_interventions", 0),
                "adaptive_gate_overhead_ms": getattr(r, "adaptive_gate_overhead_ms", 0.0),
                "adaptive_gate_state": getattr(r, "adaptive_gate_state", "NORMAL"),
                "adaptive_gate_strategy": getattr(r, "adaptive_gate_strategy", "none"),
                "adaptive_gate_triggered": getattr(r, "adaptive_gate_triggered", False),
                "attempt_id": r.attempt_id or f"run-{r.condition}-{r.task_id}-{r.repetition}",
                "cache_telemetry_complete": r.cache_telemetry_complete,
                "cached_tokens": r.cached_tokens,
                "condition": r.condition,
                "distinct_files_read": list(getattr(r, "distinct_files_read", ())),
                "effective_treatment": r.effective_treatment or r.condition,
                "failed_tool_calls": r.failed_tool_calls,
                "failure_reason": r.failure_reason,
                "first_catalog_read_turn": getattr(r, "first_catalog_read_turn", None),
                "input_tokens": r.input_tokens,
                "integrity_verified": r.integrity_verified,
                "localized_target_file": getattr(r, "localized_target_file", False),
                "model": getattr(r, "model", None),
                "model_digest": getattr(r, "model_digest", None),
                "model_duration_ms": r.model_duration_ms,
                "modified_files": list(r.modified_files),
                "native_tool_calls": getattr(r, "native_tool_calls", 0),
                "content_json_tool_calls": getattr(r, "content_json_tool_calls", 0),
                "envelope_tool_calls": getattr(r, "envelope_tool_calls", 0),
                "navigation_artifact_access_count": r.navigation_artifact_access_count,
                "navigation_artifact_paths": list(r.navigation_artifact_paths),
                "output_tokens": r.output_tokens,
                "patch_applied_count": getattr(r, "patch_applied_count", 0),
                "recovery_attempts": getattr(r, "recovery_attempts", 0),
                "repetition": r.repetition,
                "search_tool_calls": getattr(r, "search_tool_calls", 0),
                "split": r.split,
                "success": r.success,
                "task_id": r.task_id,
                "telemetry_complete": r.telemetry_complete,
                "tokens_before_first_target_read": getattr(r, "tokens_before_first_target_read", None),
                "tool_calls": r.tool_calls,
                "turn_diagnostics": [asdict(d) for d in r.turn_diagnostics],
                "turns": r.turns,
                "uncached_tokens": r.uncached_tokens,
                "valid_patch_submitted": getattr(r, "valid_patch_submitted", False),
                "execution_phase": getattr(r, "execution_phase", "INITIAL"),
                "first_target_read_turn": getattr(r, "first_target_read_turn", None),
                "wall_clock_ms": r.wall_clock_ms,
            }
            for r in all_runs
        ]

        splits_meta = {
            "benchmark_mode": benchmark_mode,
            "holdout": [t.task_id for t in protocol.tasks if t.split == "holdout"],
            "holdout_sealed": is_sealed,
            "holdout_unsealed_reason": unsealed_reason,
            "model_digest_status": "unpinned" if protocol.model_digest is None else "pinned",
            "model_digest": protocol.model_digest,
            "preregistration_commitment_sha256": protocol.protocol_hash,
            "preregistration_type": "internal_canonical_protocol_hash",
            "protocol_id": protocol.protocol_id,
            "train": [t.task_id for t in self.train_tasks],
            "validation": [t.task_id for t in self.validation_tasks],
        }

        runtime_config = dict(protocol.runtime_config)
        if treatment_cond in STAGE11B_STRATEGIES:
            overhead_info["strategy"] = STAGE11B_STRATEGIES[treatment_cond]

        report = BenchmarkReport(
            model=protocol.target_model,
            tasks=tuple(t.task_id for t in protocol.tasks),
            splits=splits_meta,
            conditions=summaries,
            runs=serialized_runs,
            per_task_results=per_task,
            optimization_overhead=overhead_info,
            tokenpilot_delta_vs_baseline=delta_vs_base,
            tokenpilot_delta_vs_static=delta_vs_static,
            selected_decision=(
                "active_static"
                if "active_static" in protocol.conditions
                else (
                    "adaptive_contextual_retrieval"
                    if "adaptive_contextual_retrieval" in protocol.conditions
                    else (
                        "cheap_symbol_lookup"
                        if "cheap_symbol_lookup" in protocol.conditions
                        else (
                            "minimal_error_hint"
                            if "minimal_error_hint" in protocol.conditions
                            else (
                                "static"
                                if any(c in protocol.conditions for c in ("static", "static_catalog", "passive_static"))
                                else (
                                    "structured_v2_editing"
                                    if "structured_v2_editing" in protocol.conditions
                                    else (
                                        "structured_editing"
                                        if "structured_editing" in protocol.conditions
                                        else "no_change"
                                    )
                                )
                            )
                        )
                    )
                )
            ),
            selection_rationale=(
                "Frozen experiment protocol deterministic ACTIVE_STATIC navigation strategy"
                if "active_static" in protocol.conditions
                else (
                    "Frozen experiment protocol adaptive contextual retrieval evaluation"
                    if "adaptive_contextual_retrieval" in protocol.conditions
                    else (
                        "Frozen experiment protocol cheap symbol lookup evaluation"
                        if "cheap_symbol_lookup" in protocol.conditions
                        else (
                            "Frozen experiment protocol minimal error hint evaluation"
                            if "minimal_error_hint" in protocol.conditions
                            else (
                                "Frozen experiment protocol deterministic STATIC navigation strategy"
                                if any(c in protocol.conditions for c in ("static", "static_catalog", "passive_static"))
                                else (
                                    "Frozen experiment protocol session-scoped structured editing evaluation"
                                    if "structured_v2_editing" in protocol.conditions
                                    else (
                                        "Frozen experiment protocol structured line editing evaluation"
                                        if "structured_editing" in protocol.conditions
                                        else "Frozen experiment protocol baseline comparison"
                                    )
                                )
                            )
                        )
                    )
                )
            ),
            validation_evaluations={},
            selected_candidate=None,
            measurable_run=measurable_run,
            comparison_eligible=comparison_eligible,
            benchmark_mode=benchmark_mode,
            materialized_artifacts=dict(self.materialized_artifacts),
            runtime_configuration=runtime_config,
            gate_decision=None,
            protocol=protocol.to_dict(),
            protocol_hash=protocol.protocol_hash,
        )
        stage11b_decision = _stage11b_primary_treatment(protocol.conditions)
        if stage11b_decision is not None:
            report = replace(
                report,
                selected_decision=stage11b_decision,
                selection_rationale=f"Frozen experiment protocol Stage 11B {STAGE11B_STRATEGIES[stage11b_decision]} evaluation",
            )
        return report

    def run_comparison(
        self,
        *,
        conditions: Sequence[str] = ("baseline", "static", "tokenpilot"),
        repetitions: int = 1,
        selected_candidate: Candidate | None = None,
        optimization_overhead_tokens: int = 0,
        optimization_overhead_ms: float = 0.0,
        optimization_measured: bool = False,
        require_sealed_holdout: bool = False,
        use_adaptive_gate: bool | None = None,
        target_reuse_n: int | None = None,
        protocol: ExperimentProtocol | None = None,
        deadline: float | None = None,
    ) -> BenchmarkReport:
        if protocol is not None:
            return self.run_protocol(
                protocol, deadline=deadline, require_sealed_holdout=require_sealed_holdout
            )
        effective_conditions = list(conditions)
        active_candidate = selected_candidate
        overhead_info: dict[str, Any] = {}
        validation_records: dict[str, Any] = {}
        selected_decision: str = "candidate" if active_candidate is not None else "no_change"
        selection_rationale: str = ""
        gate_decision_record: dict[str, Any] | None = None

        # Holdout isolation check
        is_sealed, unsealed_reason, benchmark_mode = self._verify_holdout_isolation()
        if is_sealed:
            holdout_specs = [
                {
                    "task_id": task.task_id,
                    "split": "holdout",
                    "prior_evaluation_exposure": task.prior_evaluation_exposure,
                }
                for task in self.holdout_tasks
            ]
            holdout_violations = validate_split_isolation(holdout_specs)
            if holdout_violations:
                is_sealed = False
                unsealed_reason = f"split_contamination: {'; '.join(holdout_violations)}"
                benchmark_mode = "smoke_only"
        if require_sealed_holdout and not is_sealed:
            raise ValueError(
                f"Cannot execute sealed holdout with non-disjoint or invalid task splits: {unsealed_reason}"
            )

        splits_meta = {
            "train": [t.task_id for t in self.train_tasks],
            "validation": [t.task_id for t in self.validation_tasks],
            "holdout": [t.task_id for t in self.holdout_tasks],
            "benchmark_mode": benchmark_mode,
            "holdout_sealed": is_sealed,
            "holdout_unsealed_reason": unsealed_reason,
        }

        wants_tokenpilot = "tokenpilot" in effective_conditions
        effective_use_gate = self.use_adaptive_gate if use_adaptive_gate is None else use_adaptive_gate
        task_treatments: dict[str, str] = {}
        target_workload = self.holdout_tasks or self.tasks

        if wants_tokenpilot and active_candidate is None:
            if effective_use_gate:
                reuse_n = target_reuse_n or self.target_reuse_n
                task_decisions: dict[str, Any] = {}
                total_gate_ms = 0.0

                for t in target_workload:
                    t_root = getattr(t, "repo_source", None) or self.repo_source
                    t_dec = self.gate.decide(
                        task=t,
                        repo_root=t_root,
                        training_runs=None,
                        is_holdout=True,
                        target_reuse_n=reuse_n,
                    )
                    task_decisions[t.task_id] = t_dec
                    total_gate_ms += t_dec.evaluation_overhead_ms

                first_dec = next(iter(task_decisions.values())) if task_decisions else None
                gate_compute_usd = (Decimal(str(total_gate_ms / 1000.0)) / Decimal(3600)) * self.compute_rate
                unique_decisions = {d.decision for d in task_decisions.values()}
                wants_researcher = "researcher" in unique_decisions

                if not wants_researcher:
                    if unique_decisions == {"no_change"}:
                        active_candidate = None
                        selected_decision = "no_change"
                        selection_rationale = (
                            f"{first_dec.rationale} (optimizer chose NO CHANGE)."
                            if first_dec and "optimizer chose NO CHANGE" not in first_dec.rationale
                            else (first_dec.rationale if first_dec else "All tasks chose NO CHANGE.")
                        )
                        effective_conditions = [
                            "no_change" if c == "tokenpilot" else c
                            for c in effective_conditions
                        ]
                        for tid in task_decisions:
                            task_treatments[tid] = "no_change"
                    elif unique_decisions == {"static"}:
                        active_candidate = None
                        selected_decision = "static"
                        selection_rationale = (
                            f"{first_dec.rationale} (chose static baseline)."
                            if first_dec and "chose static baseline" not in first_dec.rationale
                            else (first_dec.rationale if first_dec else "All tasks chose STATIC.")
                        )
                        effective_conditions = [
                            "static_catalog" if c == "tokenpilot" else c
                            for c in effective_conditions
                        ]
                        for tid in task_decisions:
                            task_treatments[tid] = "static"
                    else:
                        active_candidate = None
                        selected_decision = "adaptive_gate"
                        summary_parts = [
                            f"{tid}: {d.decision} ({d.reason_code})"
                            for tid, d in task_decisions.items()
                        ]
                        selection_rationale = (
                            f"Workload-aware adaptive gate routing: {'; '.join(summary_parts)}."
                        )
                        for tid, d in task_decisions.items():
                            task_treatments[tid] = "static" if d.decision == "static" else "no_change"

                    if first_dec is not None:
                        gate_decision_record = first_dec.to_dict()
                        gate_decision_record["aggregate_decision"] = selected_decision
                        gate_decision_record["decision"] = selected_decision
                        gate_decision_record["reason_code"] = (
                            "workload_aware_routing"
                            if selected_decision == "adaptive_gate"
                            else (first_dec.reason_code if len(unique_decisions) == 1 else f"aggregate_{selected_decision}")
                        )
                        gate_decision_record["rationale"] = selection_rationale
                        gate_decision_record["task_decisions"] = {
                            tid: d.to_dict() for tid, d in task_decisions.items()
                        }
                        gate_decision_record["task_treatments"] = dict(task_treatments)
                        gate_decision_record["evaluation_overhead_ms"] = round(total_gate_ms, 3)

                    overhead_info = {
                        "optimization_measured": True,
                        "researcher_and_screening_tokens": 0,
                        "overhead_elapsed_ms": round(total_gate_ms, 2),
                        "overhead_local_compute_usd": f"{gate_compute_usd:.6f}",
                        "gate": gate_decision_record,
                        "research_trace_collection": {"tokens": 0, "elapsed_ms": 0.0, "compute_usd": "0.000000"},
                        "researcher_inference": {
                            "calls": 0,
                            "tokens": 0,
                            "elapsed_ms": 0.0,
                            "compute_usd": "0.000000",
                            "external_api_billing_usd": "0.00",
                        },
                        "validation_evaluations": {
                            "evaluations_count": 0,
                            "tokens": 0,
                            "compute_usd": "0.000000",
                            "rejected_candidates": [],
                        },
                        "total_overhead_tokens": 0,
                        "total_overhead_elapsed_ms": round(total_gate_ms, 2),
                        "total_overhead_compute_usd": f"{gate_compute_usd:.6f}",
                        "candidate_selected": None,
                    }
                else:
                    active_candidate, res_decision, res_rationale, validation_records, overhead_info = (
                        self.run_researcher()
                    )

                    if res_decision == "candidate" and active_candidate is not None:
                        for tid, d in task_decisions.items():
                            task_treatments[tid] = (
                                "tokenpilot" if d.decision == "researcher" else ("static" if d.decision == "static" else "no_change")
                            )
                        selected_decision = (
                            "candidate"
                            if all(d.decision == "researcher" for d in task_decisions.values())
                            else "adaptive_gate"
                        )
                        selection_rationale = res_rationale
                    elif res_decision == "static":
                        for tid, d in task_decisions.items():
                            task_treatments[tid] = (
                                "static" if d.decision in ("researcher", "static") else "no_change"
                            )
                        if all(task_treatments[tid] == "static" for tid in task_treatments):
                            selected_decision = "static"
                            effective_conditions = [
                                "static_catalog" if c == "tokenpilot" else c
                                for c in effective_conditions
                            ]
                        else:
                            selected_decision = "adaptive_gate"
                        selection_rationale = res_rationale
                    else:
                        for tid, d in task_decisions.items():
                            task_treatments[tid] = (
                                "static" if d.decision == "static" else "no_change"
                            )
                        if all(task_treatments[tid] == "no_change" for tid in task_treatments):
                            selected_decision = "no_change"
                            effective_conditions = [
                                "no_change" if c == "tokenpilot" else c
                                for c in effective_conditions
                            ]
                        else:
                            selected_decision = "adaptive_gate"
                        selection_rationale = res_rationale

                    if first_dec is not None:
                        gate_decision_record = first_dec.to_dict()
                        gate_decision_record["aggregate_decision"] = selected_decision
                        gate_decision_record["decision"] = selected_decision
                        gate_decision_record["reason_code"] = (
                            "workload_aware_routing"
                            if selected_decision == "adaptive_gate"
                            else (first_dec.reason_code if len(unique_decisions) == 1 else f"aggregate_{selected_decision}")
                        )
                        gate_decision_record["rationale"] = selection_rationale
                        gate_decision_record["task_decisions"] = {
                            tid: d.to_dict() for tid, d in task_decisions.items()
                        }
                        gate_decision_record["task_treatments"] = dict(task_treatments)
                        gate_decision_record["evaluation_overhead_ms"] = round(total_gate_ms, 3)

                    if gate_decision_record is not None:
                        overhead_info["gate"] = gate_decision_record
                        overhead_info["gate_evaluation"] = {
                            "elapsed_ms": round(total_gate_ms, 2),
                            "compute_usd": f"{gate_compute_usd:.6f}",
                        }
                        tot_ms = overhead_info.get("total_overhead_elapsed_ms", 0.0) + total_gate_ms
                        overhead_info["total_overhead_elapsed_ms"] = round(tot_ms, 2)
                        tot_comp = (
                            Decimal(str(overhead_info.get("total_overhead_compute_usd", "0.000000") or "0.000000"))
                            + gate_compute_usd
                        )
                        overhead_info["total_overhead_compute_usd"] = f"{tot_comp:.6f}"
            else:
                active_candidate, selected_decision, selection_rationale, validation_records, overhead_info = (
                    self.run_researcher()
                )
                if selected_decision == "candidate" and active_candidate is not None:
                    effective_conditions = [c for c in effective_conditions]
                elif selected_decision == "static":
                    effective_conditions = [
                        "static_catalog" if c == "tokenpilot" else c
                        for c in effective_conditions
                    ]
                else:
                    effective_conditions = [
                        "no_change" if c == "tokenpilot" else c
                        for c in effective_conditions
                    ]

        if not overhead_info:
            is_measured = optimization_measured or (
                optimization_overhead_tokens > 0 or optimization_overhead_ms > 0
            )
            overhead_compute = (
                Decimal(str(optimization_overhead_ms / 1000.0)) / Decimal(3600)
            ) * self.compute_rate
            candidate_meta = None
            if active_candidate is not None:
                candidate_meta = {
                    "candidate_id": active_candidate.candidate_id,
                    "parent_hash": active_candidate.parent_hash,
                    "artifact_hash": active_candidate.artifact_hash,
                    "transform": active_candidate.transform,
                    "parameters": active_candidate.parameters,
                    "evidence_event_ids": list(active_candidate.evidence_event_ids),
                    "construction_tokens": optimization_overhead_tokens,
                    "construction_cost_usd": f"{overhead_compute:.6f}",
                    "application_status": "applied",
                }
            overhead_info = {
                "optimization_measured": is_measured,
                "researcher_and_screening_tokens": (
                    optimization_overhead_tokens if is_measured else None
                ),
                "overhead_elapsed_ms": (
                    round(optimization_overhead_ms, 2) if is_measured else None
                ),
                "overhead_local_compute_usd": (
                    f"{overhead_compute:.6f}" if is_measured else None
                ),
                "research_trace_collection": {"tokens": 0, "elapsed_ms": 0.0, "compute_usd": "0.000000"},
                "researcher_inference": {
                    "calls": 1 if is_measured else 0,
                    "tokens": optimization_overhead_tokens if is_measured else None,
                    "elapsed_ms": round(optimization_overhead_ms, 2) if is_measured else None,
                    "compute_usd": f"{overhead_compute:.6f}" if is_measured else None,
                    "external_api_billing_usd": "0.00",
                },
                "validation_evaluations": {"evaluations_count": 0, "tokens": 0, "compute_usd": "0.000000", "rejected_candidates": []},
                "total_overhead_tokens": optimization_overhead_tokens if is_measured else 0,
                "total_overhead_elapsed_ms": round(optimization_overhead_ms, 2) if is_measured else 0.0,
                "total_overhead_compute_usd": f"{overhead_compute:.6f}" if is_measured else "0.000000",
                "candidate_selected": candidate_meta,
            }

        # Keep the attempt ledger scoped to this comparison.
        self.materialized_artifacts.clear()

        # Independent holdout evaluation: evaluate strictly on holdout_tasks (never reuse training runs)
        all_runs: list[CodingAgentRun] = []
        condition_runs: dict[str, list[CodingAgentRun]] = {c: [] for c in effective_conditions}

        for rep in range(repetitions):
            rep_num = rep + 1
            order = list(effective_conditions) if rep % 2 == 0 else list(reversed(effective_conditions))
            for condition in order:
                arm_results = self.run_arm(
                    condition,
                    tasks=self.holdout_tasks,
                    selected_candidate=active_candidate,
                    repetition=rep_num,
                    split="holdout",
                    task_treatments=task_treatments if condition == "tokenpilot" else None,
                )
                condition_runs[condition].extend(arm_results)
                all_runs.extend(arm_results)

        # Compute summaries across conditions
        summaries: dict[str, ConditionSummary] = {}
        for cond, runs in condition_runs.items():
            attempted = len(runs)
            passed = sum(1 for r in runs if r.success)
            input_tokens = sum(r.input_tokens for r in runs)
            output_tokens = sum(r.output_tokens for r in runs)
            cache_telemetry_complete = (
                attempted > 0
                and all(r.cache_telemetry_complete and r.cached_tokens is not None for r in runs)
            )
            if cache_telemetry_complete:
                cached_tokens: int | None = sum(r.cached_tokens for r in runs if r.cached_tokens is not None)
                uncached_tokens: int | None = max(0, input_tokens - cached_tokens)
            else:
                cached_tokens = None
                uncached_tokens = None

            tool_calls = sum(r.tool_calls for r in runs)
            failed_tool_calls = sum(r.failed_tool_calls for r in runs)
            turns = sum(r.turns for r in runs)
            wall_sec = sum(r.wall_clock_ms for r in runs) / 1000.0
            model_sec = sum(r.model_duration_ms for r in runs) / 1000.0
            compute_usd = (Decimal(str(wall_sec)) / Decimal(3600)) * self.compute_rate
            telemetry_complete = (
                attempted > 0 and all(r.telemetry_complete and r.input_tokens >= 0 and r.output_tokens >= 0 for r in runs)
            )
            nav_accessed = sum(1 for r in runs if r.accessed_navigation_artifact)
            nav_reads = sum(r.navigation_artifact_access_count for r in runs)
            loc_count = sum(1 for r in runs if getattr(r, "localized_target_file", False))
            loc_rate = loc_count / attempted if attempted else 0.0
            patches_applied = sum(getattr(r, "patch_applied_count", 0) for r in runs)
            valid_patches = sum(1 for r in runs if getattr(r, "valid_patch_submitted", False))
            valid_rate = valid_patches / attempted if attempted else 0.0

            summaries[cond] = ConditionSummary(
                condition=cond,
                tasks_attempted=attempted,
                tasks_passed=passed,
                success_rate=passed / attempted if attempted else 0.0,
                total_input_tokens=input_tokens,
                total_cached_tokens=cached_tokens,
                total_uncached_tokens=uncached_tokens,
                total_output_tokens=output_tokens,
                total_tool_calls=tool_calls,
                failed_tool_calls=failed_tool_calls,
                total_turns=turns,
                wall_clock_seconds=round(wall_sec, 2),
                model_duration_seconds=round(model_sec, 2),
                estimated_local_compute_usd=f"{compute_usd:.6f}",
                external_api_billing_usd="0.00",
                telemetry_complete=telemetry_complete,
                cache_telemetry_complete=cache_telemetry_complete,
                cache_dependent_cost_complete=cache_telemetry_complete,
                estimated_cache_adjusted_cost_usd=None,
                navigation_artifacts_accessed=nav_accessed,
                total_navigation_artifact_reads=nav_reads,
                localized_target_count=loc_count,
                total_patches_applied=patches_applied,
                valid_patch_count=valid_patches,
                valid_patch_rate=valid_rate,
                target_localization_rate=loc_rate,
            )

        # Per-task results
        per_task: dict[str, dict[str, Any]] = {}
        for task in self.holdout_tasks:
            per_task[task.task_id] = {}
            for cond in effective_conditions:
                matching = [r for r in condition_runs[cond] if r.task_id == task.task_id]
                t_att = len(matching)
                t_pass = sum(1 for r in matching if r.success)
                t_in = sum(r.input_tokens for r in matching)
                t_out = sum(r.output_tokens for r in matching)
                t_tools = sum(r.tool_calls for r in matching)
                t_cache_complete = t_att > 0 and all(
                    r.cache_telemetry_complete and r.cached_tokens is not None for r in matching
                )
                if t_cache_complete:
                    t_cache: int | None = sum(r.cached_tokens for r in matching if r.cached_tokens is not None)
                    t_uncached: int | None = max(0, t_in - t_cache)
                else:
                    t_cache = None
                    t_uncached = None
                per_task[task.task_id][cond] = {
                    "attempts": t_att,
                    "passed": t_pass,
                    "success_rate": t_pass / t_att if t_att else 0.0,
                    "input_tokens": t_in,
                    "cached_tokens": t_cache,
                    "uncached_tokens": t_uncached,
                    "output_tokens": t_out,
                    "tool_calls": t_tools,
                    "cache_telemetry_complete": t_cache_complete,
                }

        # Measurable run check
        measurable_run = (
            len(all_runs) > 0
            and all(r.telemetry_complete for r in all_runs)
        )

        # Delta calculations vs Baseline
        base_summary = summaries.get("baseline")
        tp_summary = (
            summaries.get("tokenpilot")
            or summaries.get("static_catalog")
            or summaries.get("no_change")
            or summaries.get("static_navigation_map")
        )
        static_summary = summaries.get("static")

        delta_vs_base: dict[str, Any] = {}
        comparison_eligible = False

        materialization_costs = self._materialization_costs(condition_runs)
        overhead_info["materialization_compute_usd_by_condition"] = {
            condition: f"{cost:.6f}" for condition, cost in materialization_costs.items()
        }
        if tp_summary is not None:
            condition = tp_summary.condition
            materialization_ms = sum(self._artifact_time_ms(run) for run in condition_runs[condition])
            total_ms = float(overhead_info["total_overhead_elapsed_ms"]) + materialization_ms
            total_cost = Decimal(overhead_info["total_overhead_compute_usd"]) + materialization_costs[condition]
            overhead_info.update(
                treatment_condition=condition,
                overhead_elapsed_ms=round(total_ms, 2),
                overhead_local_compute_usd=f"{total_cost:.6f}",
                total_overhead_elapsed_ms=round(total_ms, 2),
                total_overhead_compute_usd=f"{total_cost:.6f}",
                incremental_overhead_compute_usd=f"{total_cost:.6f}",
            )

        if base_summary and tp_summary:
            input_diff = tp_summary.total_input_tokens - base_summary.total_input_tokens
            output_diff = tp_summary.total_output_tokens - base_summary.total_output_tokens
            total_tokens_diff = (tp_summary.total_input_tokens + tp_summary.total_output_tokens) - (
                base_summary.total_input_tokens + base_summary.total_output_tokens
            )
            tasks_passed_diff = tp_summary.tasks_passed - base_summary.tasks_passed
            tasks_attempted_diff = tp_summary.tasks_attempted - base_summary.tasks_attempted
            tools_diff = tp_summary.total_tool_calls - base_summary.total_tool_calls
            turns_diff = tp_summary.total_turns - base_summary.total_turns
            input_pct = (
                (input_diff / base_summary.total_input_tokens) * 100.0
                if base_summary.total_input_tokens > 0
                else 0.0
            )
            total_tokens_pct = (
                (total_tokens_diff / (base_summary.total_input_tokens + base_summary.total_output_tokens)) * 100.0
                if (base_summary.total_input_tokens + base_summary.total_output_tokens) > 0
                else 0.0
            )
            success_diff = tp_summary.success_rate - base_summary.success_rate

            # Gross token savings breakdowns
            gross_input_token_savings = max(0, -input_diff)
            gross_output_token_savings = max(0, -output_diff)
            gross_total_token_savings = max(0, -total_tokens_diff)

            total_overhead = overhead_info.get("total_overhead_tokens", 0) or 0
            net_input_token_savings = gross_input_token_savings - total_overhead
            net_total_token_savings = gross_total_token_savings - total_overhead

            # Economic accounting (compute & overhead in USD)
            base_compute_usd = Decimal(base_summary.estimated_local_compute_usd)
            tp_compute_usd = Decimal(tp_summary.estimated_local_compute_usd)
            overhead_compute_usd = Decimal(
                str(overhead_info.get("total_overhead_compute_usd", "0.000000") or "0.000000")
            )
            gross_economic_savings_usd = max(Decimal("0.000000"), base_compute_usd - tp_compute_usd)
            net_economic_savings_usd = (base_compute_usd - tp_compute_usd) - overhead_compute_usd

            cache_complete_both = base_summary.cache_telemetry_complete and tp_summary.cache_telemetry_complete

            savings_eligible = True
            ineligible_reasons: list[str] = []

            if benchmark_mode == "smoke_only":
                savings_eligible = False
                ineligible_reasons.append(
                    "Smoke-only run or overlapping splits cannot be reported as independent benchmark savings"
                )
            if not measurable_run:
                savings_eligible = False
                ineligible_reasons.append("Incomplete provider token telemetry")
            if base_summary.tasks_passed == 0 and tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in both baseline and treatment arms")
            elif tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in treatment arm")
            if success_diff < 0:
                savings_eligible = False
                ineligible_reasons.append("Quality regression: treatment success rate is lower than baseline")
            if not overhead_info.get("optimization_measured", False):
                savings_eligible = False
                ineligible_reasons.append("Optimization overhead was not measured")
            if tp_summary.condition in ("static", "static_catalog") and tp_summary.navigation_artifacts_accessed == 0:
                savings_eligible = False
                ineligible_reasons.append(
                    "Optimization artifact was not accessed by the agent: zero navigation artifact reads recorded"
                )
            if active_candidate is None and "tokenpilot" in conditions:
                savings_eligible = False
                ineligible_reasons.append(f"Researcher candidate not selected (decision: {selected_decision})")

            # A run with zero token reduction and positive optimization overhead must never be reported as positive savings
            if total_tokens_diff >= 0 and input_diff >= 0:
                savings_eligible = False
                ineligible_reasons.append("Zero or negative token reduction over baseline")

            comparison_eligible = (
                benchmark_mode == "independent_benchmark"
                and measurable_run
                and base_summary.tasks_attempted > 0
                and tp_summary.tasks_attempted > 0
                and success_diff >= 0
                and tp_summary.tasks_passed > 0
            )
            positive_net_savings = (
                comparison_eligible and savings_eligible
                and net_total_token_savings > 0 and net_economic_savings_usd > 0
            )

            delta_vs_base = {
                "input_tokens_diff": input_diff,
                "input_tokens_pct_change": round(input_pct, 2),
                "output_tokens_diff": output_diff,
                "total_tokens_diff": total_tokens_diff,
                "total_tokens_pct_change": round(total_tokens_pct, 2),
                "tasks_attempted_diff": tasks_attempted_diff,
                "tasks_passed_diff": tasks_passed_diff,
                "tool_calls_diff": tools_diff,
                "turns_diff": turns_diff,
                "success_rate_diff": round(success_diff, 4),
                "gross_input_token_savings": gross_input_token_savings,
                "gross_output_token_savings": gross_output_token_savings,
                "gross_total_token_savings": gross_total_token_savings,
                "gross_token_savings": gross_input_token_savings,
                "net_input_token_savings": net_input_token_savings,
                "net_total_token_savings": net_total_token_savings,
                "net_token_savings": net_input_token_savings,
                "positive_net_savings": positive_net_savings,
                "base_compute_usd": f"{base_compute_usd:.6f}",
                "treatment_compute_usd": f"{tp_compute_usd:.6f}",
                "overhead_compute_usd": f"{overhead_compute_usd:.6f}",
                "gross_economic_savings_usd": f"{gross_economic_savings_usd:.6f}",
                "net_economic_savings_usd": f"{net_economic_savings_usd:.6f}",
                "cache_telemetry_complete": cache_complete_both,
                "cache_dependent_cost_complete": cache_complete_both,
                "economic_cost_accounting": (
                    "Token reduction is a physical proxy; economic savings reflects local compute duration "
                    "minus total researcher, screening, and validation overhead in USD."
                ),
                "savings_eligible": savings_eligible,
                "savings_ineligible_reasons": ineligible_reasons,
                "statistically_significant": False,
                "significance_note": "insufficient sample size (N < 30) for statistical hypothesis testing",
            }

        delta_vs_static: dict[str, Any] = {}
        if static_summary and tp_summary:
            input_diff = tp_summary.total_input_tokens - static_summary.total_input_tokens
            output_diff = tp_summary.total_output_tokens - static_summary.total_output_tokens
            total_tokens_diff = (tp_summary.total_input_tokens + tp_summary.total_output_tokens) - (
                static_summary.total_input_tokens + static_summary.total_output_tokens
            )
            tasks_passed_diff = tp_summary.tasks_passed - static_summary.tasks_passed
            tasks_attempted_diff = tp_summary.tasks_attempted - static_summary.tasks_attempted
            tools_diff = tp_summary.total_tool_calls - static_summary.total_tool_calls
            turns_diff = tp_summary.total_turns - static_summary.total_turns
            input_pct = (
                (input_diff / static_summary.total_input_tokens) * 100.0
                if static_summary.total_input_tokens > 0
                else 0.0
            )
            total_tokens_pct = (
                (total_tokens_diff / (static_summary.total_input_tokens + static_summary.total_output_tokens)) * 100.0
                if (static_summary.total_input_tokens + static_summary.total_output_tokens) > 0
                else 0.0
            )
            success_diff = tp_summary.success_rate - static_summary.success_rate

            gross_input_token_savings = max(0, -input_diff)
            gross_output_token_savings = max(0, -output_diff)
            gross_total_token_savings = max(0, -total_tokens_diff)

            static_compute_usd = Decimal(static_summary.estimated_local_compute_usd)
            tp_compute_usd = Decimal(tp_summary.estimated_local_compute_usd)
            overhead_compute_usd = Decimal(
                str(overhead_info.get("total_overhead_compute_usd", "0.000000") or "0.000000")
            )
            gross_economic_savings_usd = max(Decimal("0.000000"), static_compute_usd - tp_compute_usd)
            net_economic_savings_usd = (
                static_compute_usd - tp_compute_usd
                + materialization_costs.get("static", Decimal(0)) - overhead_compute_usd
            )

            cache_complete_both = static_summary.cache_telemetry_complete and tp_summary.cache_telemetry_complete

            savings_eligible = True
            ineligible_reasons = []
            if benchmark_mode == "smoke_only":
                savings_eligible = False
                ineligible_reasons.append(
                    "Smoke-only run or overlapping splits cannot be reported as independent benchmark savings"
                )
            if not measurable_run:
                savings_eligible = False
                ineligible_reasons.append("Incomplete provider token telemetry")
            if static_summary.tasks_passed == 0 and tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in both static and treatment arms")
            elif tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in treatment arm")
            if success_diff < 0:
                savings_eligible = False
                ineligible_reasons.append("Quality regression: treatment success rate is lower than static arm")
            if not overhead_info.get("optimization_measured", False):
                savings_eligible = False
                ineligible_reasons.append("Optimization overhead was not measured")
            if tp_summary.condition in ("static", "static_catalog") and tp_summary.navigation_artifacts_accessed == 0:
                savings_eligible = False
                ineligible_reasons.append(
                    "Optimization artifact was not accessed by the agent: zero navigation artifact reads recorded"
                )
            if active_candidate is None and "tokenpilot" in conditions:
                savings_eligible = False
                ineligible_reasons.append(f"Researcher candidate not selected (decision: {selected_decision})")
            if total_tokens_diff >= 0 and input_diff >= 0:
                savings_eligible = False
                ineligible_reasons.append("Zero or negative token reduction over static baseline")

            delta_vs_static = {
                "input_tokens_diff": input_diff,
                "input_tokens_pct_change": round(input_pct, 2),
                "output_tokens_diff": output_diff,
                "total_tokens_diff": total_tokens_diff,
                "total_tokens_pct_change": round(total_tokens_pct, 2),
                "tasks_attempted_diff": tasks_attempted_diff,
                "tasks_passed_diff": tasks_passed_diff,
                "tool_calls_diff": tools_diff,
                "turns_diff": turns_diff,
                "success_rate_diff": round(success_diff, 4),
                "gross_input_token_savings": gross_input_token_savings,
                "gross_output_token_savings": gross_output_token_savings,
                "gross_total_token_savings": gross_total_token_savings,
                "gross_token_savings": gross_input_token_savings,
                "net_input_token_savings": gross_input_token_savings - total_overhead,
                "net_total_token_savings": gross_total_token_savings - total_overhead,
                "net_token_savings": gross_input_token_savings - total_overhead,
                "base_compute_usd": f"{static_compute_usd:.6f}",
                "treatment_compute_usd": f"{tp_compute_usd:.6f}",
                "overhead_compute_usd": f"{overhead_compute_usd:.6f}",
                "gross_economic_savings_usd": f"{gross_economic_savings_usd:.6f}",
                "net_economic_savings_usd": f"{net_economic_savings_usd:.6f}",
                "cache_telemetry_complete": cache_complete_both,
                "cache_dependent_cost_complete": cache_complete_both,
                "savings_eligible": savings_eligible,
                "savings_ineligible_reasons": ineligible_reasons,
            }

        serialized_runs = [
            {
                **_reliability_fields(r),
                "attempt_id": r.attempt_id or f"run-{r.condition}-{r.task_id}-{r.repetition}",
                "adaptive_gate_interventions": getattr(r, "adaptive_gate_interventions", 0),
                "adaptive_gate_overhead_ms": getattr(r, "adaptive_gate_overhead_ms", 0.0),
                "adaptive_gate_state": getattr(r, "adaptive_gate_state", "NORMAL"),
                "adaptive_gate_strategy": getattr(r, "adaptive_gate_strategy", "none"),
                "adaptive_gate_triggered": getattr(r, "adaptive_gate_triggered", False),
                "repetition": r.repetition,
                "split": r.split,
                "task_id": r.task_id,
                "condition": r.condition,
                "effective_treatment": r.effective_treatment or r.condition,
                "success": r.success,
                "turns": r.turns,
                "tool_calls": r.tool_calls,
                "failed_tool_calls": r.failed_tool_calls,
                "modified_files": list(r.modified_files),
                "input_tokens": r.input_tokens,
                "cached_tokens": r.cached_tokens,
                "uncached_tokens": r.uncached_tokens,
                "output_tokens": r.output_tokens,
                "model": getattr(r, "model", None),
                "model_digest": getattr(r, "model_digest", None),
                "model_duration_ms": r.model_duration_ms,
                "wall_clock_ms": r.wall_clock_ms,
                "failure_reason": r.failure_reason,
                "integrity_verified": r.integrity_verified,
                "telemetry_complete": r.telemetry_complete,
                "cache_telemetry_complete": r.cache_telemetry_complete,
                "accessed_navigation_artifact": r.accessed_navigation_artifact,
                "navigation_artifact_access_count": r.navigation_artifact_access_count,
                "navigation_artifact_paths": list(r.navigation_artifact_paths),
                "turn_diagnostics": [asdict(d) for d in r.turn_diagnostics],
            }
            for r in all_runs
        ]

        candidate_record = overhead_info.get("candidate_selected")

        runtime_config = {
            "model": self.config.model,
            "endpoint": self.config.endpoint,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "max_turns": self.config.max_turns,
            "timeout_seconds": self.config.timeout_seconds,
            "allow_local_inference": self.config.allow_local_inference,
            "think": self.config.think,
            "max_truncation_recoveries": self.config.max_truncation_recoveries,
            "max_no_tool_recoveries": self.config.max_no_tool_recoveries,
            "max_invalid_arg_recoveries": self.config.max_invalid_arg_recoveries,
            "recovery_policy_version": self.config.recovery_policy_version,
            "parser_policy_version": self.config.parser_policy_version,
        }

        return BenchmarkReport(
            model=self.config.model,
            tasks=tuple(t.task_id for t in self.holdout_tasks),
            splits=splits_meta,
            conditions=summaries,
            runs=serialized_runs,
            per_task_results=per_task,
            optimization_overhead=overhead_info,
            tokenpilot_delta_vs_baseline=delta_vs_base,
            tokenpilot_delta_vs_static=delta_vs_static,
            selected_decision=selected_decision,
            selection_rationale=selection_rationale,
            validation_evaluations=validation_records,
            selected_candidate=candidate_record,
            measurable_run=measurable_run,
            comparison_eligible=comparison_eligible,
            benchmark_mode=benchmark_mode,
            materialized_artifacts=dict(self.materialized_artifacts),
            runtime_configuration=runtime_config,
            gate_decision=gate_decision_record or overhead_info.get("gate"),
        )
