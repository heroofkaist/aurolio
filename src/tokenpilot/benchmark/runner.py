"""Benchmark comparison runner across Baseline, Static, and TokenPilot conditions."""
from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx2

from ..ollama_agent import CodingAgentRun, OllamaAgentConfig, OllamaTargetAgent
from ..optimization.candidates import Candidate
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
from .tasks import BENCHMARK_TASKS, DEFAULT_REPO_SOURCE, CodingTask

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
) -> None:
    """Prepare a fresh, disposable benchmark workspace configured for the given arm."""
    if not repo_source.is_dir():
        raise FileNotFoundError(f"Repository source not found: {repo_source}")

    shutil.copytree(repo_source, target_workspace, dirs_exist_ok=True)

    if condition == "baseline":
        # Pure repo environment; no navigation index files added
        return

    snapshot = WorkspaceSnapshot.capture(target_workspace)

    if condition == "static":
        # Arm B: Cheap deterministic metadata index
        catalog_md = render_catalog_markdown(snapshot)
        catalog_path = target_workspace / "CATALOG.md"
        catalog_path.write_text(catalog_md, encoding="utf-8")

    elif condition == "tokenpilot":
        # Arm C: Genuine researcher-optimized proposal
        if selected_candidate is None:
            raise ValueError("TokenPilot condition requires a validated, selected Candidate from researcher")
        if selected_candidate.transform == "navigation_map":
            match_policy = selected_candidate.parameters.get("match_policy", "all")
            content_md = render_navigation_map_markdown(snapshot, match_policy=match_policy)
            file_path = target_workspace / "NAVIGATION.md"
        else:
            ranking = selected_candidate.parameters.get("ranking", "keyword_overlap")
            content_md = render_catalog_markdown(snapshot, ranking=ranking)
            file_path = target_workspace / "CATALOG.md"
        file_path.write_text(content_md, encoding="utf-8")

    elif condition == "static_navigation_map":
        # Fallback Arm C when researcher candidate is not active
        content_md = render_navigation_map_markdown(snapshot, match_policy="all")
        file_path = target_workspace / "NAVIGATION.md"
        file_path.write_text(content_md, encoding="utf-8")
    else:
        raise ValueError(f"Unknown condition: {condition}")


@dataclass(frozen=True)
class ConditionSummary:
    condition: str
    tasks_attempted: int
    tasks_passed: int
    success_rate: float
    total_input_tokens: int
    total_cached_tokens: int
    total_uncached_tokens: int
    total_output_tokens: int
    total_tool_calls: int
    failed_tool_calls: int
    total_turns: int
    wall_clock_seconds: float
    model_duration_seconds: float
    estimated_local_compute_usd: str
    external_api_billing_usd: str = "0.00"
    telemetry_complete: bool = True


@dataclass(frozen=True)
class BenchmarkReport:
    model: str
    tasks: tuple[str, ...]
    conditions: dict[str, ConditionSummary]
    runs: list[dict[str, Any]]
    per_task_results: dict[str, dict[str, Any]]
    optimization_overhead: dict[str, Any]
    tokenpilot_delta_vs_baseline: dict[str, Any]
    tokenpilot_delta_vs_static: dict[str, Any]
    selected_candidate: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "tasks": list(self.tasks),
            "conditions": {k: asdict(v) for k, v in self.conditions.items()},
            "runs": self.runs,
            "per_task_results": self.per_task_results,
            "optimization_overhead": self.optimization_overhead,
            "tokenpilot_delta_vs_baseline": self.tokenpilot_delta_vs_baseline,
            "tokenpilot_delta_vs_static": self.tokenpilot_delta_vs_static,
            "selected_candidate": self.selected_candidate,
        }


class BenchmarkRunner:
    """Executes paired coding trials across Baseline, Static, and TokenPilot arms."""

    def __init__(
        self,
        config: OllamaAgentConfig,
        *,
        repo_source: Path = DEFAULT_REPO_SOURCE,
        http_client: httpx2.Client | None = None,
        tasks: Sequence[CodingTask] = BENCHMARK_TASKS,
        local_compute_rate_usd_per_hour: Decimal = LOCAL_COMPUTE_USD_PER_HOUR,
    ):
        self.config = config
        self.repo_source = repo_source
        self.http_client = http_client
        self.tasks = tuple(tasks)
        self.compute_rate = local_compute_rate_usd_per_hour

    def run_arm(
        self,
        condition: str,
        *,
        selected_candidate: Candidate | None = None,
        deadline: float | None = None,
        allowed_source_prefixes: Sequence[str] | None = ("rsa/",),
        trusted_test_source: Path | None = None,
    ) -> list[CodingAgentRun]:
        runs: list[CodingAgentRun] = []
        test_source = trusted_test_source or self.repo_source
        with OllamaTargetAgent(self.config, http_client=self.http_client) as agent:
            for task in self.tasks:
                with tempfile.TemporaryDirectory(prefix=f"tp-bench-{condition}-{task.task_id}-") as td:
                    workspace = Path(td)
                    prepare_benchmark_workspace(
                        self.repo_source,
                        workspace,
                        condition,
                        selected_candidate=selected_candidate,
                    )
                    run_result = agent.run_task(
                        task_id=task.task_id,
                        issue_description=task.description,
                        test_command=task.test_command,
                        workspace=workspace,
                        condition=condition,
                        deadline=deadline,
                        allowed_source_prefixes=allowed_source_prefixes,
                        trusted_test_source=test_source,
                    )
                    runs.append(run_result)
        return runs

    def run_researcher(
        self,
        trace_events: Sequence[ToolEvent],
        *,
        deadline: float | None = None,
    ) -> tuple[Candidate | None, dict[str, Any]]:
        """Run the real LLM researcher to propose, validate, and select an optimization candidate."""
        events = list(trace_events)
        if not events:
            events.append(
                ToolEvent(
                    event_id="e-init",
                    task_id=self.tasks[0].task_id,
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

        diagnoses = diagnose_traces(events)
        snapshot = WorkspaceSnapshot.capture(self.repo_source)

        limits = ResearcherLimits(
            max_proposals_per_response=2,
            max_calls_per_optimization=2,
            max_context_bytes=64000,
            max_response_bytes=64000,
            max_input_tokens=8192,
            max_output_tokens=2048,
            max_reserved_exposure_usd=Decimal("0.50"),
            max_duration_seconds=120.0,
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
            remaining_candidates=2,
            remaining_evaluations=2,
            expected_reuse_runs=len(self.tasks),
            deadline=deadline,
        )

        run = researcher.propose(request)
        selected: Candidate | None = None
        if run.candidates:
            selected = run.candidates[0]

        overhead_tokens = 0
        if run.provider_usage:
            overhead_tokens = (
                run.provider_usage.uncached_input_tokens
                + run.provider_usage.cache_read_tokens
                + run.provider_usage.output_tokens
            )

        overhead_compute = (
            Decimal(str(run.elapsed_ms / 1000.0)) / Decimal(3600)
        ) * self.compute_rate

        candidate_data: dict[str, Any] | None = None
        if selected is not None:
            candidate_data = {
                "candidate_id": selected.candidate_id,
                "artifact_hash": selected.artifact_hash,
                "transform": selected.transform,
                "parameters": selected.parameters,
                "evidence_event_ids": list(selected.evidence_event_ids),
                "construction_tokens": overhead_tokens,
                "construction_cost_usd": f"{overhead_compute:.6f}",
                "application_status": "applied",
            }

        overhead_info = {
            "optimization_measured": True,
            "researcher_and_screening_tokens": overhead_tokens,
            "overhead_elapsed_ms": round(run.elapsed_ms, 2),
            "overhead_local_compute_usd": f"{overhead_compute:.6f}",
            "external_api_billing_usd": "0.00",
            "researcher_calls": run.calls,
            "candidate_selected": candidate_data,
        }
        return selected, overhead_info

    def run_comparison(
        self,
        *,
        conditions: Sequence[str] = ("baseline", "static", "tokenpilot"),
        repetitions: int = 1,
        selected_candidate: Candidate | None = None,
        optimization_overhead_tokens: int = 0,
        optimization_overhead_ms: float = 0.0,
        optimization_measured: bool = False,
    ) -> BenchmarkReport:
        effective_conditions = list(conditions)
        active_candidate = selected_candidate
        overhead_info: dict[str, Any] = {}

        # If tokenpilot is in requested conditions but no candidate is provided, run baseline first to collect traces, then run researcher
        wants_tokenpilot = "tokenpilot" in effective_conditions
        initial_baseline_runs: list[CodingAgentRun] = []
        if wants_tokenpilot and active_candidate is None:
            initial_baseline_runs = self.run_arm("baseline")
            events = [e for r in initial_baseline_runs for e in r.tool_events]
            active_candidate, overhead_info = self.run_researcher(events)
            if active_candidate is None:
                # Per Gate B: If researcher failed to propose/select a candidate, label third arm static_navigation_map
                effective_conditions = [
                    "static_navigation_map" if c == "tokenpilot" else c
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
                "external_api_billing_usd": "0.00",
                "candidate_selected": candidate_meta,
            }

        all_runs: list[CodingAgentRun] = []
        condition_runs: dict[str, list[CodingAgentRun]] = {c: [] for c in effective_conditions}

        for rep in range(repetitions):
            order = list(effective_conditions) if rep % 2 == 0 else list(reversed(effective_conditions))
            for condition in order:
                # Reuse the already executed baseline runs for repetition 0 if applicable
                if rep == 0 and condition == "baseline" and initial_baseline_runs:
                    arm_results = initial_baseline_runs
                    initial_baseline_runs = []
                else:
                    arm_results = self.run_arm(condition, selected_candidate=active_candidate)
                condition_runs[condition].extend(arm_results)
                all_runs.extend(arm_results)

        summaries: dict[str, ConditionSummary] = {}
        for cond, runs in condition_runs.items():
            attempted = len(runs)
            passed = sum(1 for r in runs if r.success)
            input_tokens = sum(r.input_tokens for r in runs)
            cached_tokens = sum(r.cached_tokens for r in runs)
            uncached_tokens = max(0, input_tokens - cached_tokens)
            output_tokens = sum(r.output_tokens for r in runs)
            tool_calls = sum(r.tool_calls for r in runs)
            failed_tool_calls = sum(r.failed_tool_calls for r in runs)
            turns = sum(r.turns for r in runs)
            wall_sec = sum(r.wall_clock_ms for r in runs) / 1000.0
            model_sec = sum(r.model_duration_ms for r in runs) / 1000.0
            compute_usd = (Decimal(str(wall_sec)) / Decimal(3600)) * self.compute_rate
            telemetry_complete = (
                attempted > 0 and all(r.input_tokens >= 0 and r.output_tokens >= 0 for r in runs)
            )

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
            )

        # Per-task breakdown across conditions
        per_task: dict[str, dict[str, Any]] = {}
        for task in self.tasks:
            per_task[task.task_id] = {}
            for cond in effective_conditions:
                t_runs = [r for r in condition_runs[cond] if r.task_id == task.task_id]
                t_att = len(t_runs)
                t_pass = sum(1 for r in t_runs if r.success)
                t_in = sum(r.input_tokens for r in t_runs)
                t_cache = sum(r.cached_tokens for r in t_runs)
                t_uncached = sum(r.uncached_tokens for r in t_runs)
                t_out = sum(r.output_tokens for r in t_runs)
                t_tools = sum(r.tool_calls for r in t_runs)
                per_task[task.task_id][cond] = {
                    "attempts": t_att,
                    "passed": t_pass,
                    "success_rate": t_pass / t_att if t_att else 0.0,
                    "input_tokens": t_in,
                    "cached_tokens": t_cache,
                    "uncached_tokens": t_uncached,
                    "output_tokens": t_out,
                    "tool_calls": t_tools,
                }

        # Delta calculations
        base_summary = summaries.get("baseline")
        tp_summary = summaries.get("tokenpilot") or summaries.get("static_navigation_map")
        static_summary = summaries.get("static")

        delta_vs_base: dict[str, Any] = {}
        if base_summary and tp_summary:
            input_diff = tp_summary.total_input_tokens - base_summary.total_input_tokens
            output_diff = tp_summary.total_output_tokens - base_summary.total_output_tokens
            tools_diff = tp_summary.total_tool_calls - base_summary.total_tool_calls
            turns_diff = tp_summary.total_turns - base_summary.total_turns
            input_pct = (
                (input_diff / base_summary.total_input_tokens) * 100.0
                if base_summary.total_input_tokens > 0
                else 0.0
            )
            success_diff = tp_summary.success_rate - base_summary.success_rate

            savings_eligible = True
            ineligible_reasons: list[str] = []
            if base_summary.tasks_passed == 0 and tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in both baseline and TokenPilot arms")
            elif tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in TokenPilot arm")
            if success_diff < 0:
                savings_eligible = False
                ineligible_reasons.append("Quality regression: TokenPilot success rate is lower than baseline")
            if not (base_summary.telemetry_complete and tp_summary.telemetry_complete):
                savings_eligible = False
                ineligible_reasons.append("Incomplete token telemetry")
            if not overhead_info.get("optimization_measured", False):
                savings_eligible = False
                ineligible_reasons.append("Optimization overhead was not measured")
            if active_candidate is None and "tokenpilot" in conditions:
                savings_eligible = False
                ineligible_reasons.append("Researcher candidate not selected; evaluated as static_navigation_map")

            delta_vs_base = {
                "input_tokens_diff": input_diff,
                "input_tokens_pct_change": round(input_pct, 2),
                "output_tokens_diff": output_diff,
                "tool_calls_diff": tools_diff,
                "turns_diff": turns_diff,
                "success_rate_diff": round(success_diff, 4),
                "savings_eligible": savings_eligible,
                "savings_ineligible_reasons": ineligible_reasons,
            }

        delta_vs_static: dict[str, Any] = {}
        if static_summary and tp_summary:
            input_diff = tp_summary.total_input_tokens - static_summary.total_input_tokens
            output_diff = tp_summary.total_output_tokens - static_summary.total_output_tokens
            tools_diff = tp_summary.total_tool_calls - static_summary.total_tool_calls
            turns_diff = tp_summary.total_turns - static_summary.total_turns
            input_pct = (
                (input_diff / static_summary.total_input_tokens) * 100.0
                if static_summary.total_input_tokens > 0
                else 0.0
            )
            success_diff = tp_summary.success_rate - static_summary.success_rate

            savings_eligible = True
            ineligible_reasons = []
            if static_summary.tasks_passed == 0 and tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in both static and TokenPilot arms")
            elif tp_summary.tasks_passed == 0:
                savings_eligible = False
                ineligible_reasons.append("Zero tasks passed in TokenPilot arm")
            if success_diff < 0:
                savings_eligible = False
                ineligible_reasons.append("Quality regression: TokenPilot success rate is lower than static arm")
            if not (static_summary.telemetry_complete and tp_summary.telemetry_complete):
                savings_eligible = False
                ineligible_reasons.append("Incomplete token telemetry")
            if not overhead_info.get("optimization_measured", False):
                savings_eligible = False
                ineligible_reasons.append("Optimization overhead was not measured")
            if active_candidate is None and "tokenpilot" in conditions:
                savings_eligible = False
                ineligible_reasons.append("Researcher candidate not selected; evaluated as static_navigation_map")

            delta_vs_static = {
                "input_tokens_diff": input_diff,
                "input_tokens_pct_change": round(input_pct, 2),
                "output_tokens_diff": output_diff,
                "tool_calls_diff": tools_diff,
                "turns_diff": turns_diff,
                "success_rate_diff": round(success_diff, 4),
                "savings_eligible": savings_eligible,
                "savings_ineligible_reasons": ineligible_reasons,
            }

        serialized_runs = [
            {
                "task_id": r.task_id,
                "condition": r.condition,
                "success": r.success,
                "turns": r.turns,
                "tool_calls": r.tool_calls,
                "failed_tool_calls": r.failed_tool_calls,
                "modified_files": list(r.modified_files),
                "input_tokens": r.input_tokens,
                "cached_tokens": r.cached_tokens,
                "uncached_tokens": r.uncached_tokens,
                "output_tokens": r.output_tokens,
                "model_duration_ms": r.model_duration_ms,
                "wall_clock_ms": r.wall_clock_ms,
                "failure_reason": r.failure_reason,
                "integrity_verified": r.integrity_verified,
                "turn_diagnostics": [asdict(d) for d in r.turn_diagnostics],
            }
            for r in all_runs
        ]

        candidate_record = overhead_info.get("candidate_selected")

        return BenchmarkReport(
            model=self.config.model,
            tasks=tuple(t.task_id for t in self.tasks),
            conditions=summaries,
            runs=serialized_runs,
            per_task_results=per_task,
            optimization_overhead=overhead_info,
            tokenpilot_delta_vs_baseline=delta_vs_base,
            tokenpilot_delta_vs_static=delta_vs_static,
            selected_candidate=candidate_record,
        )
