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
from ..optimization.navigation import build_metadata_catalog, build_navigation_map
from ..optimization.workspace import WorkspaceSnapshot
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
    tokenpilot_artifact_type: str = "metadata_catalog",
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
        # Arm C: Researcher-optimized navigation index
        if tokenpilot_artifact_type == "navigation_map":
            content_md = render_navigation_map_markdown(snapshot, match_policy="all")
            file_path = target_workspace / "NAVIGATION.md"
        else:
            content_md = render_catalog_markdown(snapshot, ranking="keyword_overlap")
            file_path = target_workspace / "CATALOG.md"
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
    total_output_tokens: int
    total_tool_calls: int
    failed_tool_calls: int
    total_turns: int
    wall_clock_seconds: float
    model_duration_seconds: float
    estimated_local_compute_usd: str
    external_api_billing_usd: str = "0.00"


@dataclass(frozen=True)
class BenchmarkReport:
    model: str
    tasks: tuple[str, ...]
    conditions: dict[str, ConditionSummary]
    runs: list[dict[str, Any]]
    optimization_overhead: dict[str, Any]
    tokenpilot_delta_vs_baseline: dict[str, Any]
    tokenpilot_delta_vs_static: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "tasks": list(self.tasks),
            "conditions": {k: asdict(v) for k, v in self.conditions.items()},
            "runs": self.runs,
            "optimization_overhead": self.optimization_overhead,
            "tokenpilot_delta_vs_baseline": self.tokenpilot_delta_vs_baseline,
            "tokenpilot_delta_vs_static": self.tokenpilot_delta_vs_static,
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
        tokenpilot_artifact_type: str = "metadata_catalog",
        deadline: float | None = None,
    ) -> list[CodingAgentRun]:
        runs: list[CodingAgentRun] = []
        with OllamaTargetAgent(self.config, http_client=self.http_client) as agent:
            for task in self.tasks:
                with tempfile.TemporaryDirectory(prefix=f"tp-bench-{condition}-{task.task_id}-") as td:
                    workspace = Path(td)
                    prepare_benchmark_workspace(
                        self.repo_source,
                        workspace,
                        condition,
                        tokenpilot_artifact_type=tokenpilot_artifact_type,
                    )
                    run_result = agent.run_task(
                        task_id=task.task_id,
                        issue_description=task.description,
                        test_command=task.test_command,
                        workspace=workspace,
                        condition=condition,
                        deadline=deadline,
                    )
                    runs.append(run_result)
        return runs

    def run_comparison(
        self,
        *,
        conditions: Sequence[str] = ("baseline", "static", "tokenpilot"),
        repetitions: int = 1,
        optimization_overhead_tokens: int = 0,
        optimization_overhead_ms: float = 0.0,
    ) -> BenchmarkReport:
        all_runs: list[CodingAgentRun] = []
        condition_runs: dict[str, list[CodingAgentRun]] = {c: [] for c in conditions}

        for _rep in range(repetitions):
            for condition in conditions:
                arm_results = self.run_arm(condition)
                condition_runs[condition].extend(arm_results)
                all_runs.extend(arm_results)

        summaries: dict[str, ConditionSummary] = {}
        for cond, runs in condition_runs.items():
            attempted = len(runs)
            passed = sum(1 for r in runs if r.success)
            input_tokens = sum(r.input_tokens for r in runs)
            cached_tokens = sum(r.cached_tokens for r in runs)
            output_tokens = sum(r.output_tokens for r in runs)
            tool_calls = sum(r.tool_calls for r in runs)
            failed_tool_calls = sum(r.failed_tool_calls for r in runs)
            turns = sum(r.turns for r in runs)
            wall_sec = sum(r.wall_clock_ms for r in runs) / 1000.0
            model_sec = sum(r.model_duration_ms for r in runs) / 1000.0
            compute_usd = (Decimal(str(wall_sec)) / Decimal(3600)) * self.compute_rate

            summaries[cond] = ConditionSummary(
                condition=cond,
                tasks_attempted=attempted,
                tasks_passed=passed,
                success_rate=passed / attempted if attempted else 0.0,
                total_input_tokens=input_tokens,
                total_cached_tokens=cached_tokens,
                total_output_tokens=output_tokens,
                total_tool_calls=tool_calls,
                failed_tool_calls=failed_tool_calls,
                total_turns=turns,
                wall_clock_seconds=round(wall_sec, 2),
                model_duration_seconds=round(model_sec, 2),
                estimated_local_compute_usd=f"{compute_usd:.6f}",
                external_api_billing_usd="0.00",
            )

        # Delta calculations
        base_summary = summaries.get("baseline")
        tp_summary = summaries.get("tokenpilot")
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
            delta_vs_base = {
                "input_tokens_diff": input_diff,
                "input_tokens_pct_change": round(input_pct, 2),
                "output_tokens_diff": output_diff,
                "tool_calls_diff": tools_diff,
                "turns_diff": turns_diff,
                "success_rate_diff": round(tp_summary.success_rate - base_summary.success_rate, 4),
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
            delta_vs_static = {
                "input_tokens_diff": input_diff,
                "input_tokens_pct_change": round(input_pct, 2),
                "output_tokens_diff": output_diff,
                "tool_calls_diff": tools_diff,
                "turns_diff": turns_diff,
                "success_rate_diff": round(tp_summary.success_rate - static_summary.success_rate, 4),
            }

        overhead_compute = (
            Decimal(str(optimization_overhead_ms / 1000.0)) / Decimal(3600)
        ) * self.compute_rate

        overhead_info = {
            "researcher_and_screening_tokens": optimization_overhead_tokens,
            "overhead_elapsed_ms": round(optimization_overhead_ms, 2),
            "overhead_local_compute_usd": f"{overhead_compute:.6f}",
            "external_api_billing_usd": "0.00",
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
                "output_tokens": r.output_tokens,
                "model_duration_ms": r.model_duration_ms,
                "wall_clock_ms": r.wall_clock_ms,
                "failure_reason": r.failure_reason,
            }
            for r in all_runs
        ]

        return BenchmarkReport(
            model=self.config.model,
            tasks=tuple(t.task_id for t in self.tasks),
            conditions=summaries,
            runs=serialized_runs,
            optimization_overhead=overhead_info,
            tokenpilot_delta_vs_baseline=delta_vs_base,
            tokenpilot_delta_vs_static=delta_vs_static,
        )
