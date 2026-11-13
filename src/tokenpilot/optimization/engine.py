"""Split-safe deterministic optimization over the offline fixture environment."""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..core import Environment, Task, load_tasks, run_task
from ..tools import EnvironmentToolExecutor, ToolEvent
from .candidates import Candidate, CandidateRegistry
from .proposals import generate_candidates
from .trace_analysis import diagnose_traces
from .workspace import WorkspaceSnapshot


@dataclass(frozen=True)
class OptimizationConfig:
    corpus_path: Path
    tasks_path: Path
    training_task_ids: tuple[str, ...]
    validation_task_ids: tuple[str, ...]
    holdout_task_ids: tuple[str, ...]
    grader_version: str
    minimum_validation_success_rate: float
    max_candidates: int
    max_evaluations: int
    max_duration_seconds: int
    config_sha256: str


def load_optimization_config(
    path: Path,
    *,
    project_root: Path | None = None,
) -> OptimizationConfig:
    config_path = path.resolve(strict=True)
    root = (project_root or config_path.parent).resolve(strict=True)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("optimization config schema_version must be 1")
    splits = {}
    for key in ("training_task_ids", "validation_task_ids", "holdout_task_ids"):
        value = payload.get(key)
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, str) and item.strip() for item in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError(f"{key} must contain unique non-empty task IDs")
        splits[key] = tuple(value)
    if (
        set(splits["training_task_ids"]) & set(splits["validation_task_ids"])
        or set(splits["training_task_ids"]) & set(splits["holdout_task_ids"])
        or set(splits["validation_task_ids"]) & set(splits["holdout_task_ids"])
    ):
        raise ValueError("training, validation, and holdout task IDs must be disjoint")
    rate = payload.get("minimum_validation_success_rate")
    if type(rate) not in {int, float} or not 0 <= rate <= 1:
        raise ValueError("minimum_validation_success_rate must be between 0 and 1")
    grader_version = payload.get("grader_version")
    if not isinstance(grader_version, str) or not grader_version.strip():
        raise ValueError("grader_version must be a non-empty string")
    limits = {}
    for name in ("max_candidates", "max_evaluations", "max_duration_seconds"):
        value = payload.get(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        limits[name] = value
    corpus_path = _config_path(root, payload.get("corpus_path"), "corpus_path")
    tasks_path = _config_path(root, payload.get("tasks_path"), "tasks_path")
    return OptimizationConfig(
        corpus_path=corpus_path,
        tasks_path=tasks_path,
        training_task_ids=splits["training_task_ids"],
        validation_task_ids=splits["validation_task_ids"],
        holdout_task_ids=splits["holdout_task_ids"],
        grader_version=grader_version,
        minimum_validation_success_rate=float(rate),
        max_candidates=limits["max_candidates"],
        max_evaluations=limits["max_evaluations"],
        max_duration_seconds=limits["max_duration_seconds"],
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
    )


def run_optimization(config: OptimizationConfig) -> dict[str, Any]:
    started = time.perf_counter()
    tasks = load_tasks(config.tasks_path)
    tasks_by_id = {task.id: task for task in tasks}
    split_ids = (
        *config.training_task_ids,
        *config.validation_task_ids,
        *config.holdout_task_ids,
    )
    missing = sorted(set(split_ids) - tasks_by_id.keys())
    if missing:
        raise ValueError(f"configured task IDs are missing: {', '.join(missing)}")
    training_tasks = [tasks_by_id[task_id] for task_id in config.training_task_ids]
    validation_tasks = [tasks_by_id[task_id] for task_id in config.validation_task_ids]
    holdout_tasks = [tasks_by_id[task_id] for task_id in config.holdout_task_ids]

    phase_ms: dict[str, float] = {}
    phase_started = time.perf_counter()
    snapshot = _answer_free_snapshot(config.corpus_path)
    phase_ms["snapshot"] = _elapsed_ms(phase_started)

    phase_started = time.perf_counter()
    events = _simulate_training_trace(config.corpus_path, training_tasks, snapshot.content_hash)
    diagnoses = diagnose_traces(events)
    phase_ms["trace_generation_and_analysis"] = _elapsed_ms(phase_started)

    phase_started = time.perf_counter()
    candidates = generate_candidates(snapshot, diagnoses)[: config.max_candidates]
    registry = CandidateRegistry(snapshot.content_hash)
    registered: list[Candidate] = []
    for candidate in candidates:
        registered_candidate, _created = registry.register(candidate)
        registered.append(registered_candidate)
    phase_ms["candidate_generation"] = _elapsed_ms(phase_started)

    phase_started = time.perf_counter()
    baseline_validation = _evaluate(config.corpus_path, validation_tasks, None)
    evaluation_count = 1
    candidate_results: list[dict[str, Any]] = []
    selected_index: dict[str, Any] | None = None
    selected_candidate: Candidate | None = None
    selected_validation = baseline_validation
    rollback_count = 0

    for candidate in registered:
        if evaluation_count >= config.max_evaluations:
            registry.update_status(candidate.candidate_id, "budget_stopped", "evaluation limit reached")
            candidate_results.append(
                _candidate_result(candidate, "budget_stopped", "evaluation limit reached", None)
            )
            continue
        if _elapsed_seconds(started) >= config.max_duration_seconds:
            registry.update_status(candidate.candidate_id, "budget_stopped", "duration limit reached")
            candidate_results.append(
                _candidate_result(candidate, "budget_stopped", "duration limit reached", None)
            )
            continue

        try:
            candidate_index = _candidate_index(candidate)
            candidate_validation = _evaluate(
                config.corpus_path,
                validation_tasks,
                candidate_index,
            )
        except (KeyError, TypeError, ValueError) as error:
            reason = f"candidate artifact invalid: {error}"
            registry.update_status(candidate.candidate_id, "invalid", reason)
            candidate_results.append(_candidate_result(candidate, "invalid", reason, None))
            rollback_count += 1
            continue

        evaluation_count += 1
        quality_met = (
            candidate_validation["success_rate"] >= config.minimum_validation_success_rate
            and candidate_validation["successes"] >= baseline_validation["successes"]
        )
        improved = (
            candidate_validation["input_token_proxy"]
            < selected_validation["input_token_proxy"]
        )
        if quality_met and improved:
            reason = "validation quality met and input token proxy decreased"
            registry.update_status(candidate.candidate_id, "accepted", reason)
            selected_index = candidate_index
            selected_candidate = candidate
            selected_validation = candidate_validation
            candidate_results.append(
                _candidate_result(
                    candidate,
                    "accepted",
                    reason,
                    candidate_validation,
                    quality_met=True,
                )
            )
        else:
            reason = (
                "validation quality constraint failed"
                if not quality_met
                else "input token proxy did not improve; previous environment restored"
            )
            registry.update_status(candidate.candidate_id, "rejected", reason)
            candidate_results.append(
                _candidate_result(
                    candidate,
                    "rejected",
                    reason,
                    candidate_validation,
                    quality_met=quality_met,
                )
            )
            rollback_count += 1

    phase_ms["candidate_validation_and_selection"] = _elapsed_ms(phase_started)
    optimization_overhead_ms = _elapsed_ms(started)

    holdout_result = _evaluate(config.corpus_path, holdout_tasks, selected_index)
    total_elapsed_ms = _elapsed_ms(started)
    manifest = registry.to_dict()
    return {
        "schema_version": 1,
        "measurement_type": "offline_proxy",
        "simulated": True,
        "simulation_details": [
            "The agent is a deterministic fixture evaluator, not an LLM.",
            "Training tool traces are generated by a scripted local navigation policy.",
            "Token counts are word/punctuation proxies, not model tokenization.",
            "Candidate evaluation uses synthetic fixture documents and exact-match grading.",
        ],
        "paid_api_requests_executed": False,
        "actual_provider_billing_usd": None,
        "estimated_api_cost_usd": None,
        "objective": "minimize validation input_token_proxy subject to validation quality constraint",
        "config_sha256": config.config_sha256,
        "grader_version": config.grader_version,
        "corpus_snapshot_hash": snapshot.content_hash,
        "training_task_ids": list(config.training_task_ids),
        "validation_task_ids": list(config.validation_task_ids),
        "holdout_task_ids": list(config.holdout_task_ids),
        "training_trace": {
            "simulated": True,
            "tool_events": len(events),
            "diagnoses": [
                {
                    "kind": diagnosis.kind,
                    "observation": diagnosis.observation,
                    "supporting_event_ids": list(diagnosis.supporting_event_ids),
                }
                for diagnosis in diagnoses
            ],
        },
        "candidate_proposals": len(candidates),
        "candidates": [
            {
                "candidate_id": item["candidate_id"],
                "transform": item["transform"],
                "parent_hash": item["parent_hash"],
                "artifact_hash": item["artifact_hash"],
                "evidence_event_ids": item["evidence_event_ids"],
                "status": item["status"],
                "status_reason": item["status_reason"],
            }
            for item in manifest["candidates"]
        ],
        "candidate_evaluations": candidate_results,
        "accepted_candidates": [
            result["candidate_id"]
            for result in candidate_results
            if result["status"] == "accepted"
        ],
        "rejected_candidates": [
            result["candidate_id"]
            for result in candidate_results
            if result["status"] == "rejected"
        ],
        "rollback_count": rollback_count,
        "candidate_manifest": manifest,
        "validation": {
            "baseline": baseline_validation,
            "selected": {
                **selected_validation,
                "quality_constraint_met": (
                    selected_validation["success_rate"]
                    >= config.minimum_validation_success_rate
                    and selected_validation["successes"] >= baseline_validation["successes"]
                ),
            },
            "selected_candidate_id": (
                selected_candidate.candidate_id if selected_candidate is not None else None
            ),
        },
        "holdout": {
            "evaluations": 1,
            "environment_candidate_id": (
                selected_candidate.candidate_id if selected_candidate is not None else None
            ),
            "result": holdout_result,
        },
        "optimization_overhead_ms": optimization_overhead_ms,
        "optimization_overhead_breakdown_ms": phase_ms,
        "total_run_elapsed_ms": total_elapsed_ms,
        "limits": {
            "max_candidates": config.max_candidates,
            "max_evaluations": config.max_evaluations,
            "max_duration_seconds": config.max_duration_seconds,
            "minimum_validation_success_rate": config.minimum_validation_success_rate,
        },
    }


def _config_path(root: Path, value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty relative path")
    candidate = (root / value).resolve(strict=True)
    if not candidate.is_relative_to(root):
        raise ValueError(f"{name} must stay within the project root")
    return candidate


def _answer_free_snapshot(corpus_path: Path) -> WorkspaceSnapshot:
    source = WorkspaceSnapshot.capture(corpus_path)
    files = []
    digest = hashlib.sha256()
    for item in source.files:
        content = b"".join(
            line
            for line in item.content.splitlines(keepends=True)
            if not line.lstrip().lower().startswith(b"answer:")
        )
        file = replace(item, content=content, size_bytes=len(content))
        files.append(file)
        name = file.path.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return WorkspaceSnapshot(digest.hexdigest(), tuple(files))


def _simulate_training_trace(
    corpus_path: Path,
    tasks: list[Task],
    environment_id: str,
) -> list[ToolEvent]:
    environment = Environment(corpus_path)
    events: list[ToolEvent] = []
    executor = EnvironmentToolExecutor(
        environment,
        hide_expected_answers=True,
        telemetry=events,
        environment_id=environment_id,
    )
    for task in tasks:
        executor.set_context(task.id, 0)
        first_search = executor.execute("search_files", {"query": task.question})
        filenames = first_search["files"]
        if not filenames:
            continue
        executor.execute("read_file", {"filename": filenames[0]})
        executor.execute("search_files", {"query": task.question})
        executor.execute("read_file", {"filename": filenames[0]})
    return events


def _candidate_index(candidate: Candidate) -> dict[str, Any] | None:
    payload = candidate.artifact_payload
    if candidate.transform == "metadata_catalog":
        entries = [
            {"filename": entry["path"], "keywords": entry["search_terms"]}
            for entry in payload["entries"]
        ]
    elif candidate.transform == "navigation_map":
        keywords_by_path: dict[str, list[str]] = {}
        for entry in payload["entries"]:
            for path in entry["paths"]:
                keywords_by_path.setdefault(path, []).append(entry["term"])
        entries = [
            {"filename": path, "keywords": sorted(keywords)}
            for path, keywords in sorted(keywords_by_path.items())
        ]
    elif candidate.transform == "json_tool_output_compaction":
        return None
    else:
        raise ValueError(f"unsupported candidate transform: {candidate.transform}")
    return {"entries": entries}


def _evaluate(
    corpus_path: Path,
    tasks: list[Task],
    index: dict[str, Any] | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="tokenpilot-evaluation-") as directory:
        index_path = None
        if index is not None:
            index_path = Path(directory) / "index.json"
            index_path.write_text(json.dumps(index), encoding="utf-8")
        environment = Environment(corpus_path, index_path)
        traces = [run_task(task, environment, "offline_candidate" if index else "baseline") for task in tasks]
    successes = sum(trace.success for trace in traces)
    task_count = len(traces)
    return {
        "tasks": task_count,
        "successes": successes,
        "success_rate": successes / task_count if task_count else 0.0,
        "all_tasks_completed": task_count == len(tasks),
        "input_token_proxy": sum(trace.input_token_proxy for trace in traces),
        "output_token_proxy": sum(trace.output_token_proxy for trace in traces),
        "files_read": sum(len(trace.files_read) for trace in traces),
        "tool_calls_simulated": sum(len(trace.files_read) + 1 for trace in traces),
        "elapsed_ms": _elapsed_ms(started),
        "billed_usd": None,
    }


def _candidate_result(
    candidate: Candidate,
    status: str,
    reason: str,
    evaluation: dict[str, Any] | None,
    *,
    quality_met: bool | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "transform": candidate.transform,
        "status": status,
        "reason": reason,
        "quality_constraint_met": quality_met,
        "validation": evaluation,
    }


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 4)


def _elapsed_seconds(started: float) -> float:
    return time.perf_counter() - started
