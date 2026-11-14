"""Split-safe deterministic optimization over the offline fixture environment."""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from ..budget import ExperimentBudgetGuard
from ..core import Environment, Task, Trace, build_index, load_tasks, run_task
from ..tools import ToolEvent, summarize_tool_events
from ..usage import PriceCard
from .candidates import Candidate, CandidateRegistry
from .researcher import (
    DeterministicResearcher,
    LLMResearcher,
    MockLLMProposalProvider,
    ResearcherLimits,
    ResearcherRun,
    ResearchRequest,
    create_live_researcher_provider,
)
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
    max_iterations: int
    max_evaluations: int
    max_duration_seconds: int
    expected_reuse_runs: int
    local_compute_usd_per_hour: Decimal | None
    max_local_compute_usd: Decimal | None
    researcher_mode: str
    max_researcher_proposals_per_response: int
    max_researcher_calls: int
    max_researcher_context_bytes: int
    max_researcher_response_bytes: int
    max_researcher_input_tokens: int
    max_researcher_output_tokens: int
    max_researcher_exposure_usd: Decimal
    config_sha256: str
    researcher_model: str = "qwen3:4b"
    researcher_endpoint: str = "http://127.0.0.1:11434"
    researcher_temperature: float = 0.0
    researcher_think: bool = False

    @property
    def max_researcher_tokens_per_response(self) -> int:
        return self.max_researcher_output_tokens

    def __post_init__(self) -> None:
        if self.grader_version != "exact-match-v1":
            raise ValueError("offline optimizer supports grader_version exact-match-v1 only")
        if type(self.expected_reuse_runs) is not int or self.expected_reuse_runs < 1:
            raise ValueError("expected_reuse_runs must be positive")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.max_iterations > 2:
            raise ValueError("max_iterations currently supports a maximum of 2")
        if self.local_compute_usd_per_hour is not None and (
            not isinstance(self.local_compute_usd_per_hour, Decimal)
            or not self.local_compute_usd_per_hour.is_finite()
            or self.local_compute_usd_per_hour < 0
        ):
            raise ValueError("local_compute_usd_per_hour must be finite and non-negative")
        if self.max_local_compute_usd is not None and (
            not isinstance(self.max_local_compute_usd, Decimal)
            or not self.max_local_compute_usd.is_finite()
            or self.max_local_compute_usd < 0
        ):
            raise ValueError("max_local_compute_usd must be finite and non-negative")
        if self.max_local_compute_usd is not None and self.local_compute_usd_per_hour is None:
            raise ValueError("max_local_compute_usd requires local compute pricing")
        if not isinstance(self.researcher_mode, str) or self.researcher_mode not in {
            "deterministic",
            "mock_llm",
            "anthropic",
            "ollama",
        }:
            raise ValueError(
                "researcher mode must be deterministic, mock_llm, anthropic, or ollama"
            )
        for name in (
            "max_researcher_proposals_per_response",
            "max_researcher_calls",
            "max_researcher_context_bytes",
            "max_researcher_response_bytes",
            "max_researcher_input_tokens",
            "max_researcher_output_tokens",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(self.max_researcher_exposure_usd, Decimal)
            or not self.max_researcher_exposure_usd.is_finite()
            or self.max_researcher_exposure_usd < 0
        ):
            raise ValueError(
                "max_researcher_exposure_usd must be a finite non-negative Decimal"
            )
        if self.max_researcher_proposals_per_response > self.max_candidates:
            raise ValueError(
                "max_researcher_proposals_per_response cannot exceed max_candidates"
            )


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
    for name in (
        "max_candidates",
        "max_iterations",
        "max_evaluations",
        "max_duration_seconds",
    ):
        value = payload.get(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        limits[name] = value
    expected_reuse_runs = payload.get("expected_reuse_runs", 1)
    if type(expected_reuse_runs) is not int or expected_reuse_runs < 1:
        raise ValueError("expected_reuse_runs must be a positive integer")
    local_rate_value = payload.get("local_compute_usd_per_hour")
    if local_rate_value is not None and not isinstance(local_rate_value, str):
        raise ValueError("local_compute_usd_per_hour must be a decimal string or null")
    try:
        local_rate = Decimal(local_rate_value) if local_rate_value is not None else None
    except InvalidOperation as error:
        raise ValueError("local_compute_usd_per_hour must be a valid decimal string") from error
    if local_rate is not None and (not local_rate.is_finite() or local_rate < 0):
        raise ValueError("local_compute_usd_per_hour must be finite and non-negative")
    local_budget_value = payload.get("max_local_compute_usd")
    if local_budget_value is not None and not isinstance(local_budget_value, str):
        raise ValueError("max_local_compute_usd must be a decimal string or null")
    try:
        local_budget = Decimal(local_budget_value) if local_budget_value is not None else None
    except InvalidOperation as error:
        raise ValueError("max_local_compute_usd must be a valid decimal string") from error
    if local_budget is not None and (not local_budget.is_finite() or local_budget < 0):
        raise ValueError("max_local_compute_usd must be finite and non-negative")
    if local_budget is not None and local_rate is None:
        raise ValueError("max_local_compute_usd requires local_compute_usd_per_hour")
    researcher_config = payload.get("researcher", {})
    if not isinstance(researcher_config, dict):
        raise TypeError("researcher must be an object")
    allowed_researcher_keys = {
        "mode",
        "provider",
        "model",
        "endpoint",
        "temperature",
        "think",
        "max_calls",
        "max_duration_seconds",
        "max_proposals_per_response",
        "max_calls_per_optimization",
        "max_context_bytes",
        "max_response_bytes",
        "max_input_tokens",
        "max_output_tokens",
        "max_tokens_per_response",
        "max_reserved_exposure_usd",
    }
    if set(researcher_config) - allowed_researcher_keys:
        raise ValueError("researcher contains unsupported configuration fields")
    researcher_mode = researcher_config.get("mode", "deterministic")
    if not isinstance(researcher_mode, str) or researcher_mode not in {
        "deterministic",
        "mock_llm",
        "anthropic",
        "ollama",
    }:
        raise ValueError("researcher.mode must be deterministic, mock_llm, anthropic, or ollama")
    researcher_model = str(researcher_config.get("model", "qwen3:4b"))
    researcher_endpoint = str(researcher_config.get("endpoint", "http://127.0.0.1:11434"))
    researcher_temperature = float(researcher_config.get("temperature", 0.0))
    researcher_think = bool(researcher_config.get("think", False))
    max_response_bytes = researcher_config.get("max_response_bytes", 16_384)
    max_context_bytes = researcher_config.get("max_context_bytes", max_response_bytes)
    max_input_tokens = researcher_config.get("max_input_tokens", 4096)
    max_output_tokens = researcher_config.get(
        "max_output_tokens",
        researcher_config.get("max_tokens_per_response", 512),
    )
    max_proposals = researcher_config.get(
        "max_proposals_per_response", min(4, limits["max_candidates"])
    )
    max_calls = researcher_config.get(
        "max_calls_per_optimization",
        researcher_config.get("max_calls", 2),
    )
    for name, value in (
        ("max_proposals_per_response", max_proposals),
        ("max_calls_per_optimization", max_calls),
        ("max_context_bytes", max_context_bytes),
        ("max_response_bytes", max_response_bytes),
        ("max_input_tokens", max_input_tokens),
        ("max_output_tokens", max_output_tokens),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"researcher.{name} must be a positive integer")
    exposure_value = researcher_config.get("max_reserved_exposure_usd", "0")
    if not isinstance(exposure_value, str):
        raise TypeError("researcher.max_reserved_exposure_usd must be a decimal string")
    try:
        researcher_exposure = Decimal(exposure_value)
    except InvalidOperation as error:
        raise ValueError(
            "researcher.max_reserved_exposure_usd must be a valid decimal string"
        ) from error
    if not researcher_exposure.is_finite() or researcher_exposure < 0:
        raise ValueError(
            "researcher.max_reserved_exposure_usd must be finite and non-negative"
        )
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
        max_iterations=limits["max_iterations"],
        max_evaluations=limits["max_evaluations"],
        max_duration_seconds=limits["max_duration_seconds"],
        expected_reuse_runs=expected_reuse_runs,
        local_compute_usd_per_hour=local_rate,
        max_local_compute_usd=local_budget,
        researcher_mode=researcher_mode,
        max_researcher_proposals_per_response=max_proposals,
        max_researcher_calls=max_calls,
        max_researcher_context_bytes=max_context_bytes,
        max_researcher_response_bytes=max_response_bytes,
        max_researcher_input_tokens=max_input_tokens,
        max_researcher_output_tokens=max_output_tokens,
        max_researcher_exposure_usd=researcher_exposure,
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        researcher_model=researcher_model,
        researcher_endpoint=researcher_endpoint,
        researcher_temperature=researcher_temperature,
        researcher_think=researcher_think,
    )


def run_optimization(
    config: OptimizationConfig,
    *,
    researcher: Any | None = None,
    confirm_paid: bool = False,
    allow_local_inference: bool = False,
    budget_guard: ExperimentBudgetGuard | None = None,
    prices: PriceCard | None = None,
    http_client: Any | None = None,
) -> dict[str, Any]:
    if researcher is not None:
        active_researcher = researcher
    else:
        active_researcher = _make_researcher(
            config,
            confirm_paid=confirm_paid,
            allow_local_inference=allow_local_inference,
            budget_guard=budget_guard,
            prices=prices,
            http_client=http_client,
        )
    if getattr(active_researcher, "mode", None) != config.researcher_mode:
        raise ValueError("injected researcher mode must match optimization config")
    started = time.perf_counter()
    duration_deadline = started + config.max_duration_seconds
    local_compute_deadline = None
    if config.local_compute_usd_per_hour and config.max_local_compute_usd is not None:
        local_compute_deadline = started + float(
            config.max_local_compute_usd / config.local_compute_usd_per_hour * Decimal(3600)
        )
    deadline = min(
        duration_deadline,
        local_compute_deadline if local_compute_deadline is not None else duration_deadline,
    )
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
    researcher_runs: list[ResearcherRun] = []
    researcher_proposal_outcomes: list[dict[str, Any]] = []
    phase_started = time.perf_counter()
    snapshot = _answer_free_snapshot(config.corpus_path)
    phase_ms["snapshot"] = _elapsed_ms(phase_started)

    phase_started = time.perf_counter()
    events, training_traces = _run_training_tasks(
        config.corpus_path,
        training_tasks,
        snapshot.content_hash,
        deadline,
    )
    training_baseline = _trace_summary(training_traces, events, len(training_tasks))
    diagnoses = diagnose_traces(events)
    all_training_events = list(events)
    training_runs = [training_baseline]
    diagnostics_by_iteration = [diagnoses]
    iterations = [
        {
            "iteration": 1,
            "parent_environment_hash": snapshot.content_hash,
            "training_tasks_completed": training_baseline["tasks"],
            "training_tool_events": len(events),
        }
    ]
    phase_ms["trace_generation_and_analysis"] = _elapsed_ms(phase_started)

    phase_started = time.perf_counter()
    training_stop_reason = _deadline_stop_reason(
        deadline,
        duration_deadline,
        local_compute_deadline,
    ) if not training_baseline["all_tasks_completed"] or _deadline_reached(deadline) else None
    if training_stop_reason is None:
        first_research = active_researcher.propose(
            ResearchRequest(
                snapshot=snapshot,
                events=tuple(events),
                diagnoses=diagnoses,
                previous_outcomes=(),
                remaining_candidates=config.max_candidates,
                remaining_evaluations=max(1, config.max_evaluations - 1),
                expected_reuse_runs=config.expected_reuse_runs,
                deadline=deadline,
            )
        )
        first_research = _reject_no_behavior_changes(
            first_research,
            config.corpus_path,
            training_tasks,
            baseline_index=None,
        )
    else:
        first_research = _empty_research_run(config.researcher_mode)
    researcher_runs.append(first_research)
    researcher_proposal_outcomes.extend(
        _proposal_outcome_dict(item, iteration=1) for item in first_research.outcomes
    )
    candidates = first_research.candidates[: config.max_candidates]
    candidate_proposals = len(first_research.outcomes)
    iterations[0]["candidate_proposals"] = candidate_proposals
    registry = CandidateRegistry(snapshot.content_hash)
    registered: list[Candidate] = []
    for candidate in candidates:
        registered_candidate, _created = registry.register(candidate)
        registered.append(registered_candidate)
    phase_ms["candidate_generation"] = _elapsed_ms(phase_started)

    phase_started = time.perf_counter()
    selection_started = phase_started
    baseline_validation = None
    static_index_validation = None
    static_index_error = None
    evaluation_count = 1 if training_traces else 0
    candidate_results: list[dict[str, Any]] = []
    iteration_manifests: list[dict[str, Any]] = []
    selected_index: dict[str, Any] | None = None
    selected_candidate: Candidate | None = None
    selected_validation = None
    rollback_count = 0
    stop_reason = training_stop_reason

    if stop_reason is None and evaluation_count >= config.max_evaluations:
        stop_reason = "evaluation_limit"
    if stop_reason is None:
        baseline_validation = _evaluate(
            config.corpus_path,
            validation_tasks,
            None,
            deadline=deadline,
            evaluation_id="validation:baseline",
        )
        evaluation_count += 1
        if not baseline_validation["all_tasks_completed"] or _deadline_reached(deadline):
            stop_reason = _deadline_stop_reason(
                deadline,
                duration_deadline,
                local_compute_deadline,
            )
        else:
            selected_validation = baseline_validation

    if stop_reason is None and evaluation_count >= config.max_evaluations:
        stop_reason = "evaluation_limit"
    if stop_reason is None:
        static_started = time.perf_counter()
        try:
            static_index = _build_static_index(config.corpus_path)
            phase_ms["static_index_build"] = _elapsed_ms(static_started)
            static_index_validation = _evaluate(
                config.corpus_path,
                validation_tasks,
                static_index,
                deadline=deadline,
                evaluation_id="validation:static-index",
            )
            evaluation_count += 1
            if not static_index_validation["all_tasks_completed"] or _deadline_reached(deadline):
                stop_reason = _deadline_stop_reason(
                    deadline,
                    duration_deadline,
                    local_compute_deadline,
                )
        except (OSError, KeyError, TypeError, ValueError) as error:
            phase_ms["static_index_build"] = _elapsed_ms(static_started)
            static_index_error = f"{type(error).__name__}: {error}"

    for candidate in registered:
        if stop_reason is not None:
            registry.update_status(candidate.candidate_id, "budget_stopped", f"{stop_reason} reached")
            candidate_results.append(
                _candidate_result(candidate, "budget_stopped", f"{stop_reason} reached", None)
            )
            continue
        if evaluation_count + 2 > config.max_evaluations:
            stop_reason = "evaluation_limit"
            registry.update_status(
                candidate.candidate_id,
                "budget_stopped",
                "insufficient evaluation budget for training screen and validation",
            )
            candidate_results.append(
                _candidate_result(
                    candidate,
                    "budget_stopped",
                    "insufficient evaluation budget for training screen and validation",
                    None,
                )
            )
            continue
        if _deadline_reached(deadline):
            stop_reason = _deadline_stop_reason(
                deadline,
                duration_deadline,
                local_compute_deadline,
            )
            reason = f"{stop_reason} reached"
            registry.update_status(candidate.candidate_id, "budget_stopped", reason)
            candidate_results.append(
                _candidate_result(candidate, "budget_stopped", reason, None)
            )
            continue

        try:
            candidate_index = _candidate_index(candidate)
            candidate_training = _evaluate(
                config.corpus_path,
                training_tasks,
                candidate_index,
                deadline=deadline,
                evaluation_id=f"training:{candidate.candidate_id}",
                grade=False,
            )
        except (KeyError, TypeError, ValueError) as error:
            reason = f"candidate artifact invalid: {error}"
            registry.update_status(candidate.candidate_id, "invalid", reason)
            candidate_results.append(
                _candidate_result(candidate, "invalid", reason, None)
            )
            rollback_count += 1
            continue

        evaluation_count += 1
        training_screen = {
            "tasks": candidate_training["tasks"],
            "input_token_proxy": candidate_training["input_token_proxy"],
            "response_consistent": (
                candidate_training["_response_hashes"]
                == training_baseline["_response_hashes"]
            ),
            "proxy_improved": (
                candidate_training["input_token_proxy"]
                < training_baseline["input_token_proxy"]
            ),
            "tool_calls": candidate_training["tool_calls"],
            "tool_output_bytes": candidate_training["tool_output_bytes"],
            "tool_output_proxy_tokens": candidate_training["tool_output_proxy_tokens"],
            "elapsed_ms": candidate_training["elapsed_ms"],
        }
        if not candidate_training["all_tasks_completed"] or _deadline_reached(deadline):
            stop_reason = _deadline_stop_reason(
                deadline,
                duration_deadline,
                local_compute_deadline,
            )
            reason = f"{stop_reason} reached during training screen"
            registry.update_status(candidate.candidate_id, "budget_stopped", reason)
            candidate_results.append(
                _candidate_result(
                    candidate,
                    "budget_stopped",
                    reason,
                    None,
                    training_screen=training_screen,
                )
            )
            continue
        if not training_screen["response_consistent"] or not training_screen["proxy_improved"]:
            reason = (
                "training response consistency failed"
                if not training_screen["response_consistent"]
                else "training input token proxy did not improve"
            )
            registry.update_status(candidate.candidate_id, "rejected", reason)
            candidate_results.append(
                _candidate_result(
                    candidate,
                    "rejected",
                    reason,
                    None,
                    training_screen=training_screen,
                )
            )
            rollback_count += 1
            continue
        if evaluation_count >= config.max_evaluations:
            stop_reason = "evaluation_limit"
            reason = "evaluation limit reached before validation"
            registry.update_status(candidate.candidate_id, "budget_stopped", reason)
            candidate_results.append(
                _candidate_result(
                    candidate,
                    "budget_stopped",
                    reason,
                    None,
                    training_screen=training_screen,
                )
            )
            continue

        try:
            candidate_validation = _evaluate(
                config.corpus_path,
                validation_tasks,
                candidate_index,
                deadline=deadline,
                evaluation_id=f"validation:{candidate.candidate_id}",
            )
        except (KeyError, TypeError, ValueError) as error:
            reason = f"candidate artifact invalid: {error}"
            registry.update_status(candidate.candidate_id, "invalid", reason)
            candidate_results.append(
                _candidate_result(
                    candidate,
                    "invalid",
                    reason,
                    None,
                    training_screen=training_screen,
                )
            )
            rollback_count += 1
            continue

        evaluation_count += 1
        if not candidate_validation["all_tasks_completed"] or _deadline_reached(deadline):
            stop_reason = _deadline_stop_reason(
                deadline,
                duration_deadline,
                local_compute_deadline,
            )
            reason = f"{stop_reason} reached during validation; previous environment restored"
            registry.update_status(candidate.candidate_id, "budget_stopped", reason)
            candidate_results.append(
                _candidate_result(
                    candidate,
                    "budget_stopped",
                    reason,
                    candidate_validation,
                    training_screen=training_screen,
                )
            )
            rollback_count += 1
            continue

        quality_met = (
            candidate_validation["success_rate"] >= config.minimum_validation_success_rate
            and selected_validation is not None
            and candidate_validation["successes"] >= selected_validation["successes"]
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
                    training_screen=training_screen,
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
                    training_screen=training_screen,
                )
            )
            rollback_count += 1

    iteration_manifests.append(registry.to_dict())
    iterations[0]["accepted_candidates"] = [
        result["candidate_id"]
        for result in candidate_results
        if result.get("iteration", 1) == 1 and result["status"] == "accepted"
    ]
    iterations[0]["rejected_candidates"] = [
        result["candidate_id"]
        for result in candidate_results
        if result.get("iteration", 1) == 1 and result["status"] == "rejected"
    ]

    if (
        selected_candidate is not None
        and config.max_iterations > 1
        and stop_reason is None
    ):
        iteration_number = 2
        parent_hash = hashlib.sha256(
            f"{selected_candidate.parent_hash}:{selected_candidate.candidate_id}".encode()
        ).hexdigest()
        iteration = {
            "iteration": iteration_number,
            "parent_environment_hash": parent_hash,
        }
        iterations.append(iteration)
        if evaluation_count >= config.max_evaluations:
            stop_reason = "evaluation_limit"
            iteration["termination_reason"] = "evaluation_limit"
        elif _deadline_reached(deadline):
            stop_reason = _deadline_stop_reason(
                deadline,
                duration_deadline,
                local_compute_deadline,
            )
            iteration["termination_reason"] = stop_reason
        else:
            iteration_phase_started = time.perf_counter()
            next_events, next_traces = _run_training_tasks(
                config.corpus_path,
                training_tasks,
                parent_hash,
                deadline,
                selected_index,
            )
            evaluation_count += 1
            all_training_events.extend(next_events)
            next_training = _trace_summary(next_traces, next_events, len(training_tasks))
            training_runs.append(next_training)
            next_diagnoses = diagnose_traces(next_events)
            diagnostics_by_iteration.append(next_diagnoses)
            phase_ms["trace_generation_and_analysis"] += _elapsed_ms(iteration_phase_started)
            iteration["training_tasks_completed"] = next_training["tasks"]
            iteration["training_tool_events"] = len(next_events)
            if not next_training["all_tasks_completed"] or _deadline_reached(deadline):
                stop_reason = _deadline_stop_reason(
                    deadline,
                    duration_deadline,
                    local_compute_deadline,
                )
                iteration["termination_reason"] = stop_reason
            else:
                iteration_phase_started = time.perf_counter()
                next_snapshot = replace(snapshot, content_hash=parent_hash)
                next_research = active_researcher.propose(
                    ResearchRequest(
                        snapshot=next_snapshot,
                        events=tuple(next_events),
                        diagnoses=next_diagnoses,
                        previous_outcomes=tuple(candidate_results),
                        remaining_candidates=config.max_candidates,
                        remaining_evaluations=max(
                            1,
                            config.max_evaluations - evaluation_count,
                        ),
                        expected_reuse_runs=config.expected_reuse_runs,
                        deadline=deadline,
                    )
                )
                next_research = _reject_no_behavior_changes(
                    next_research,
                    config.corpus_path,
                    training_tasks,
                    baseline_index=selected_index,
                )
                researcher_runs.append(next_research)
                researcher_proposal_outcomes.extend(
                    _proposal_outcome_dict(item, iteration=iteration_number)
                    for item in next_research.outcomes
                )
                next_candidates = next_research.candidates[: config.max_candidates]
                phase_ms["candidate_generation"] += _elapsed_ms(iteration_phase_started)
                candidate_proposals += len(next_research.outcomes)
                iteration["candidate_proposals"] = len(next_research.outcomes)
                if not next_candidates:
                    iteration["termination_reason"] = "no_candidates"
                    stop_reason = "no_candidates"
                else:
                    next_registry = CandidateRegistry(parent_hash)
                    for candidate in next_candidates:
                        registered_candidate, _created = next_registry.register(candidate)
                        if stop_reason is not None:
                            status = "budget_stopped"
                            reason = f"{stop_reason} reached"
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                status,
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(registered_candidate, status, reason, None),
                                "iteration": iteration_number,
                            })
                            continue
                        if evaluation_count + 2 > config.max_evaluations:
                            stop_reason = "evaluation_limit"
                            status = "budget_stopped"
                            reason = "insufficient evaluation budget for training screen and validation"
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                status,
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(registered_candidate, status, reason, None),
                                "iteration": iteration_number,
                            })
                            continue
                        if _deadline_reached(deadline):
                            stop_reason = _deadline_stop_reason(
                                deadline,
                                duration_deadline,
                                local_compute_deadline,
                            )
                            status = "budget_stopped"
                            reason = f"{stop_reason} reached"
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                status,
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(registered_candidate, status, reason, None),
                                "iteration": iteration_number,
                            })
                            continue
                        try:
                            candidate_index = _candidate_index(registered_candidate)
                            candidate_training = _evaluate(
                                config.corpus_path,
                                training_tasks,
                                candidate_index,
                                deadline=deadline,
                                evaluation_id=(
                                    f"training:{iteration_number}:"
                                    f"{registered_candidate.candidate_id}"
                                ),
                                grade=False,
                            )
                        except (KeyError, TypeError, ValueError) as error:
                            reason = f"candidate artifact invalid: {error}"
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                "invalid",
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(
                                    registered_candidate,
                                    "invalid",
                                    reason,
                                    None,
                                ),
                                "iteration": iteration_number,
                            })
                            rollback_count += 1
                            continue
                        evaluation_count += 1
                        training_screen = {
                            "tasks": candidate_training["tasks"],
                            "input_token_proxy": candidate_training["input_token_proxy"],
                            "response_consistent": (
                                candidate_training["_response_hashes"]
                                == next_training["_response_hashes"]
                            ),
                            "proxy_improved": (
                                candidate_training["input_token_proxy"]
                                < next_training["input_token_proxy"]
                            ),
                            "tool_calls": candidate_training["tool_calls"],
                            "tool_output_bytes": candidate_training["tool_output_bytes"],
                            "tool_output_proxy_tokens": (
                                candidate_training["tool_output_proxy_tokens"]
                            ),
                            "elapsed_ms": candidate_training["elapsed_ms"],
                        }
                        if (
                            not candidate_training["all_tasks_completed"]
                            or _deadline_reached(deadline)
                        ):
                            stop_reason = _deadline_stop_reason(
                                deadline,
                                duration_deadline,
                                local_compute_deadline,
                            )
                            reason = f"{stop_reason} reached during training screen"
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                "budget_stopped",
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(
                                    registered_candidate,
                                    "budget_stopped",
                                    reason,
                                    None,
                                    training_screen=training_screen,
                                ),
                                "iteration": iteration_number,
                            })
                            continue
                        if not training_screen["response_consistent"] or not training_screen["proxy_improved"]:
                            reason = (
                                "training response consistency failed"
                                if not training_screen["response_consistent"]
                                else "training input token proxy did not improve"
                            )
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                "rejected",
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(
                                    registered_candidate,
                                    "rejected",
                                    reason,
                                    None,
                                    training_screen=training_screen,
                                ),
                                "iteration": iteration_number,
                            })
                            rollback_count += 1
                            continue
                        if evaluation_count >= config.max_evaluations:
                            stop_reason = "evaluation_limit"
                            reason = "evaluation limit reached before validation"
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                "budget_stopped",
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(
                                    registered_candidate,
                                    "budget_stopped",
                                    reason,
                                    None,
                                    training_screen=training_screen,
                                ),
                                "iteration": iteration_number,
                            })
                            continue
                        candidate_validation = _evaluate(
                            config.corpus_path,
                            validation_tasks,
                            candidate_index,
                            deadline=deadline,
                            evaluation_id=(
                                f"validation:{iteration_number}:"
                                f"{registered_candidate.candidate_id}"
                            ),
                        )
                        evaluation_count += 1
                        if (
                            not candidate_validation["all_tasks_completed"]
                            or _deadline_reached(deadline)
                        ):
                            stop_reason = _deadline_stop_reason(
                                deadline,
                                duration_deadline,
                                local_compute_deadline,
                            )
                            reason = (
                                f"{stop_reason} reached during validation; "
                                "previous environment restored"
                            )
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                "budget_stopped",
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(
                                    registered_candidate,
                                    "budget_stopped",
                                    reason,
                                    candidate_validation,
                                    training_screen=training_screen,
                                ),
                                "iteration": iteration_number,
                            })
                            rollback_count += 1
                            continue
                        quality_met = (
                            candidate_validation["success_rate"]
                            >= config.minimum_validation_success_rate
                            and selected_validation is not None
                            and candidate_validation["successes"]
                            >= selected_validation["successes"]
                        )
                        improved = (
                            selected_validation is not None
                            and candidate_validation["input_token_proxy"]
                            < selected_validation["input_token_proxy"]
                        )
                        if quality_met and improved:
                            reason = (
                                "validation quality met and input token proxy decreased"
                            )
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                "accepted",
                                reason,
                            )
                            selected_index = candidate_index
                            selected_candidate = registered_candidate
                            selected_validation = candidate_validation
                            candidate_results.append({
                                **_candidate_result(
                                    registered_candidate,
                                    "accepted",
                                    reason,
                                    candidate_validation,
                                    quality_met=True,
                                    training_screen=training_screen,
                                ),
                                "iteration": iteration_number,
                            })
                        else:
                            reason = (
                                "validation quality constraint failed"
                                if not quality_met
                                else "input token proxy did not improve; "
                                "previous environment restored"
                            )
                            next_registry.update_status(
                                registered_candidate.candidate_id,
                                "rejected",
                                reason,
                            )
                            candidate_results.append({
                                **_candidate_result(
                                    registered_candidate,
                                    "rejected",
                                    reason,
                                    candidate_validation,
                                    quality_met=quality_met,
                                    training_screen=training_screen,
                                ),
                                "iteration": iteration_number,
                            })
                            rollback_count += 1
                    iteration_manifests.append(next_registry.to_dict())
                    iteration["accepted_candidates"] = [
                        result["candidate_id"]
                        for result in candidate_results
                        if result["iteration"] == iteration_number
                        and result["status"] == "accepted"
                    ]
                    iteration["rejected_candidates"] = [
                        result["candidate_id"]
                        for result in candidate_results
                        if result["iteration"] == iteration_number
                        and result["status"] == "rejected"
                    ]
                    if stop_reason in {"evaluation_limit", "duration_limit", "local_compute_budget"}:
                        iteration["termination_reason"] = stop_reason
                    elif iteration["accepted_candidates"]:
                        stop_reason = "max_iterations"
                        iteration["termination_reason"] = "max_iterations"
                    else:
                        stop_reason = "no_validation_improvement"
                        iteration["termination_reason"] = "no_validation_improvement"
        if not iteration.get("accepted_candidates"):
            iteration["accepted_candidates"] = []
        if not iteration.get("rejected_candidates"):
            iteration["rejected_candidates"] = []

    if stop_reason is None and not candidates:
        stop_reason = "no_candidates"
    elif stop_reason is None and selected_candidate is None:
        stop_reason = "no_validation_improvement"
    if not iterations[0].get("termination_reason"):
        if stop_reason in {"duration_limit", "evaluation_limit", "local_compute_budget"}:
            iterations[0]["termination_reason"] = stop_reason
        elif not candidates:
            iterations[0]["termination_reason"] = "no_candidates"
        elif selected_candidate is None:
            iterations[0]["termination_reason"] = "no_validation_improvement"
        else:
            iterations[0]["termination_reason"] = "candidate_evaluation_complete"

    phase_ms["candidate_validation_and_selection"] = _elapsed_ms(selection_started)
    optimization_overhead_ms = _elapsed_ms(started)

    if _deadline_reached(deadline):
        stop_reason = _deadline_stop_reason(
            deadline,
            duration_deadline,
            local_compute_deadline,
        )
    holdout_result = None
    holdout_reason = None
    holdout_evaluations = 0
    if stop_reason in {"duration_limit", "evaluation_limit", "local_compute_budget"}:
        holdout_reason = f"{stop_reason} reached before holdout"
    elif evaluation_count >= config.max_evaluations:
        stop_reason = "evaluation_limit"
        holdout_reason = "evaluation limit reached before holdout"
    else:
        holdout_result = _evaluate(
            config.corpus_path,
            holdout_tasks,
            selected_index,
            deadline=deadline,
        )
        holdout_evaluations = 1
        evaluation_count += 1
        if not holdout_result["all_tasks_completed"] or _deadline_reached(deadline):
            stop_reason = _deadline_stop_reason(
                deadline,
                duration_deadline,
                local_compute_deadline,
            )
            holdout_reason = f"{stop_reason} reached during holdout"

    total_elapsed_ms = _elapsed_ms(started)
    manifest = {
        "schema_version": 1,
        "candidate_registries": iteration_manifests,
        "candidates": [
            {**candidate, "iteration": index + 1}
            for index, item in enumerate(iteration_manifests)
            for candidate in item["candidates"]
        ],
        "history": [
            {**event, "iteration": index + 1}
            for index, item in enumerate(iteration_manifests)
            for event in item["history"]
        ],
    }
    all_tool_summary = summarize_tool_events(all_training_events)
    researcher_limits = {
        "max_proposals_per_response": config.max_researcher_proposals_per_response,
        "max_calls": config.max_researcher_calls,
        "max_context_bytes": config.max_researcher_context_bytes,
        "max_input_tokens": config.max_researcher_input_tokens,
        "max_output_tokens": config.max_researcher_output_tokens,
        "max_tokens_per_response": config.max_researcher_tokens_per_response,
        "max_response_bytes": config.max_researcher_response_bytes,
        "max_reserved_exposure_usd": str(config.max_researcher_exposure_usd),
    }
    researcher_report = _researcher_report(
        config.researcher_mode,
        researcher_runs,
        researcher_proposal_outcomes,
        limits=researcher_limits,
    )
    if config.researcher_mode == "mock_llm":
        simulation_details = [
            "The agent is a deterministic fixture evaluator, not an LLM.",
            "Research proposals are fixed local mock responses, not model output.",
            "Training tool events are recorded during actual local tool-executor calls.",
            "Token counts are word/punctuation proxies, not model tokenization.",
            "Candidate evaluation uses synthetic fixture documents and exact-match grading.",
        ]
    else:
        simulation_details = [
            "The agent is a deterministic fixture evaluator, not an LLM.",
            "Training tool events are recorded during actual local tool-executor calls.",
            "Token counts are word/punctuation proxies, not model tokenization.",
            "Candidate evaluation uses synthetic fixture documents and exact-match grading.",
        ]
    return {
        "schema_version": 1,
        "measurement_type": "offline_proxy",
        "simulated": True,
        "simulation_details": simulation_details,
        "paid_api_requests_executed": researcher_report["paid_provider_requests_executed"] > 0,
        "actual_provider_billing_usd": None,
        "estimated_api_cost_usd": None,
        "objective": "minimize validation input_token_proxy subject to validation quality constraint",
        "config_sha256": config.config_sha256,
        "termination_reason": stop_reason or "completed",
        "evaluations_used": evaluation_count,
        "optimization_iterations": len(iterations),
        "iterations": iterations,
        "grader_version": config.grader_version,
        "corpus_snapshot_hash": snapshot.content_hash,
        "training_task_ids": list(config.training_task_ids),
        "validation_task_ids": list(config.validation_task_ids),
        "holdout_task_ids": list(config.holdout_task_ids),
        "training_baseline": _public_evaluation(training_baseline),
        "training_trace": {
            "simulated": True,
            "event_source": "recorded deterministic fixture-agent tool execution",
            "completed_tasks": sum(run["tasks"] for run in training_runs),
            "all_tasks_completed": all(run["all_tasks_completed"] for run in training_runs),
            "tool_events": len(all_training_events),
            "tool_output_bytes": all_tool_summary["tool_output_bytes"],
            "tool_output_proxy_tokens": all_tool_summary["tool_output_proxy_tokens"],
            "tool_names": sorted({event.tool_name for event in all_training_events}),
            "diagnoses": [
                {
                    "iteration": iteration_number,
                    "kind": diagnosis.kind,
                    "observation": diagnosis.observation,
                    "supporting_event_ids": list(diagnosis.supporting_event_ids),
                }
                for iteration_number, iteration_diagnoses in enumerate(
                    diagnostics_by_iteration,
                    start=1,
                )
                for diagnosis in iteration_diagnoses
            ],
            "runs": [_public_evaluation(run) for run in training_runs],
        },
        "researcher": researcher_report,
        "researcher_proposal_outcomes": researcher_proposal_outcomes,
        "candidate_proposals": candidate_proposals,
        "candidates": [
            {
                "candidate_id": item["candidate_id"],
                "iteration": item["iteration"],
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
            "baseline": _public_evaluation(baseline_validation),
            "static_index": _public_evaluation(static_index_validation),
            "static_index_error": static_index_error,
            "selected": (
                {
                    **_public_evaluation(selected_validation),
                    "quality_constraint_met": (
                        selected_validation["success_rate"]
                        >= config.minimum_validation_success_rate
                        and baseline_validation is not None
                        and selected_validation["successes"] >= baseline_validation["successes"]
                    ),
                }
                if selected_validation is not None
                else None
            ),
            "selected_candidate_id": (
                selected_candidate.candidate_id if selected_candidate is not None else None
            ),
        },
        "comparisons": {
            "baseline": _public_evaluation(baseline_validation),
            "static_index": _public_evaluation(static_index_validation),
            "best_environment_candidate": _public_evaluation(selected_validation),
            "output_compaction_only": {
                "evaluated": False,
                "reason": "no large-output diagnosis was observed in the training traces",
            },
            "environment_plus_compaction": {
                "evaluated": False,
                "reason": "no compaction candidate was generated",
            },
        },
        "holdout": {
            "evaluations": holdout_evaluations,
            "reason": holdout_reason,
            "environment_candidate_id": (
                selected_candidate.candidate_id if selected_candidate is not None else None
            ),
            "result": _public_evaluation(holdout_result),
        },
        "optimization_overhead_ms": optimization_overhead_ms,
        "optimization_overhead_breakdown_ms": phase_ms,
        "total_run_elapsed_ms": total_elapsed_ms,
        "cost_report": _cost_report(
            config,
            optimization_overhead_ms,
            candidate_results,
            holdout_result,
            total_elapsed_ms,
            stop_reason,
            researcher_report,
        ),
        "limits": {
            "max_candidates": config.max_candidates,
            "max_iterations": config.max_iterations,
            "max_evaluations": config.max_evaluations,
            "max_duration_seconds": config.max_duration_seconds,
            "max_researcher_proposals_per_response": (
                config.max_researcher_proposals_per_response
            ),
            "max_researcher_calls": config.max_researcher_calls,
            "max_researcher_context_bytes": config.max_researcher_context_bytes,
            "max_researcher_response_bytes": config.max_researcher_response_bytes,
            "max_researcher_input_tokens": config.max_researcher_input_tokens,
            "max_researcher_output_tokens": config.max_researcher_output_tokens,
            "max_researcher_tokens_per_response": (
                config.max_researcher_tokens_per_response
            ),
            "max_researcher_exposure_usd": str(config.max_researcher_exposure_usd),
            "max_local_compute_usd": (
                str(config.max_local_compute_usd)
                if config.max_local_compute_usd is not None
                else None
            ),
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


def _make_researcher(
    config: OptimizationConfig,
    *,
    confirm_paid: bool = False,
    allow_local_inference: bool = False,
    budget_guard: ExperimentBudgetGuard | None = None,
    prices: PriceCard | None = None,
    http_client: Any | None = None,
) -> Any:
    if config.researcher_mode == "deterministic":
        return DeterministicResearcher(config.max_candidates)
    limits = ResearcherLimits(
        max_proposals_per_response=config.max_researcher_proposals_per_response,
        max_calls_per_optimization=config.max_researcher_calls,
        max_context_bytes=config.max_researcher_context_bytes,
        max_response_bytes=config.max_researcher_response_bytes,
        max_input_tokens=config.max_researcher_input_tokens,
        max_output_tokens=config.max_researcher_output_tokens,
        max_reserved_exposure_usd=config.max_researcher_exposure_usd,
        max_duration_seconds=float(config.max_duration_seconds),
    )
    if config.researcher_mode == "mock_llm":
        return LLMResearcher(MockLLMProposalProvider(), limits, mode="mock_llm")
    if config.researcher_mode == "anthropic":
        if not confirm_paid:
            raise PermissionError(
                "live Anthropic researcher mode requires explicit confirm_paid authorization; "
                "no provider request was made"
            )
        if budget_guard is None:
            raise ValueError("live Anthropic researcher requires an active ExperimentBudgetGuard")
        if prices is None:
            raise ValueError("live Anthropic researcher requires a verified matching PriceCard")
        provider = create_live_researcher_provider(
            model=prices.model,
            prices=prices,
            budget_guard=budget_guard,
            limits=limits,
            confirm_paid=confirm_paid,
            http_client=http_client,
        )
        return LLMResearcher(provider, limits, mode="anthropic")
    if config.researcher_mode == "ollama":
        if not allow_local_inference:
            raise PermissionError(
                "local Ollama researcher mode requires explicit allow_local_inference authorization; "
                "no inference request was made"
            )
        from .ollama_provider import create_ollama_researcher_provider
        provider = create_ollama_researcher_provider(
            model=config.researcher_model,
            endpoint=config.researcher_endpoint,
            temperature=config.researcher_temperature,
            think=config.researcher_think,
            limits=limits,
            allow_local_inference=allow_local_inference,
            http_client=http_client,
            local_compute_usd_per_hour=config.local_compute_usd_per_hour,
        )
        return LLMResearcher(provider, limits, mode="ollama")
    raise ValueError(f"unsupported researcher_mode {config.researcher_mode!r}")


def _empty_research_run(mode: str) -> ResearcherRun:
    return ResearcherRun(
        mode=mode,
        candidates=(),
        outcomes=(),
        calls=0,
        attempts=0,
        retries=0,
        elapsed_ms=0.0,
        usage_source="not_applicable",
        provider_usage=None,
        estimated_list_price_usd=None,
    )


def _proposal_outcome_dict(outcome: Any, *, iteration: int) -> dict[str, Any]:
    return {
        "iteration": iteration,
        "proposal_index": outcome.proposal_index,
        "transformation": outcome.transformation,
        "status": outcome.status,
        "reason": outcome.reason,
        "candidate_id": outcome.candidate_id,
        "rationale": outcome.rationale,
    }


def _researcher_report(
    mode: str,
    runs: list[ResearcherRun],
    proposal_outcomes: list[dict[str, Any]],
    *,
    limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    provider_runs = [
        run
        for run in runs
        if run.mode in {"anthropic", "ollama"} and run.attempts > 0
    ]
    provider_usage_complete = bool(provider_runs) and all(
        run.usage_source == "provider_reported" and run.provider_usage is not None
        for run in provider_runs
    )
    provider_cost_complete = provider_usage_complete and all(
        run.estimated_list_price_usd is not None for run in provider_runs
    )
    provider_usage = None
    estimated_cost = None
    if provider_usage_complete:
        usages = [run.provider_usage for run in provider_runs if run.provider_usage is not None]
        provider_usage = {
            "uncached_input_tokens": sum(item.uncached_input_tokens for item in usages),
            "cache_write_5m_tokens": sum(item.cache_write_5m_tokens for item in usages),
            "cache_write_1h_tokens": sum(item.cache_write_1h_tokens for item in usages),
            "cache_read_tokens": sum(item.cache_read_tokens for item in usages),
            "output_tokens": sum(item.output_tokens for item in usages),
        }
    if provider_cost_complete:
        estimated_cost = str(
            sum(
                (
                    run.estimated_list_price_usd
                    for run in provider_runs
                    if run.estimated_list_price_usd is not None
                ),
                Decimal(0),
            )
        )

    simulated_runs = [run for run in runs if run.mode == "mock_llm"]
    simulated_inputs = [
        run.simulated_input_token_proxy
        for run in simulated_runs
        if run.simulated_input_token_proxy is not None
    ]
    simulated_outputs = [
        run.simulated_output_token_proxy
        for run in simulated_runs
        if run.simulated_output_token_proxy is not None
    ]
    if mode == "mock_llm":
        measurement_type = "simulated_token_proxy"
    elif provider_runs:
        measurement_type = "provider_reported" if provider_usage_complete else "unknown"
    else:
        measurement_type = "not_applicable"
    http_requests = sum(
        run.token_count_requests + run.messages_requests for run in provider_runs
    )
    paid_requests = sum(
        run.token_count_requests + run.messages_requests
        for run in provider_runs
        if run.mode == "anthropic"
    )
    return {
        "mode": mode,
        "limits": limits or {},
        "calls": sum(run.calls for run in runs),
        "attempts": sum(run.attempts for run in runs),
        "retries": sum(run.retries for run in runs),
        "failed_attempts": sum(
            run.attempts
            for run in runs
            if run.failure_reason is not None
        ),
        "candidate_generation_ms": sum(run.elapsed_ms for run in runs),
        "valid_proposals": sum(item["status"] == "valid" for item in proposal_outcomes),
        "invalid_proposals": sum(item["status"] == "invalid" for item in proposal_outcomes),
        "duplicate_proposals": sum(
            item["status"] == "duplicate" for item in proposal_outcomes
        ),
        "proposed_transformations": [
            item["transformation"]
            for item in proposal_outcomes
            if item["transformation"] is not None
        ],
        "proposal_outcomes": proposal_outcomes,
        "http_requests": http_requests,
        "token_count_requests": sum(run.token_count_requests for run in provider_runs),
        "messages_requests": sum(run.messages_requests for run in provider_runs),
        "paid_provider_requests_executed": paid_requests,
        "actual_provider_billing_usd": None,
        "usage": {
            "measurement_type": measurement_type,
            "provider_reported": provider_usage_complete,
            "provider_tokens": provider_usage,
            "simulated_input_token_proxy": (
                sum(simulated_inputs) if simulated_inputs else None
            ),
            "simulated_output_token_proxy": (
                sum(simulated_outputs) if simulated_outputs else None
            ),
            "estimated_list_price_usd": estimated_cost,
            "list_price_cost_complete": provider_cost_complete,
        },
        "cost_ledgers": [run.cost_ledger for run in runs if run.cost_ledger is not None],
        "pricing_versions": sorted(
            {run.pricing_version for run in runs if run.pricing_version is not None}
        ),
    }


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


def _run_training_tasks(
    corpus_path: Path,
    tasks: list[Task],
    environment_id: str,
    deadline: float,
    index: dict[str, Any] | None = None,
) -> tuple[list[ToolEvent], list[Trace]]:
    events: list[ToolEvent] = []
    traces = []
    with tempfile.TemporaryDirectory(prefix="tokenpilot-training-") as directory:
        index_path = None
        if index is not None:
            index_path = Path(directory) / "index.json"
            index_path.write_text(json.dumps(index), encoding="utf-8")
        environment = Environment(corpus_path, index_path)
        for task in tasks:
            if _deadline_reached(deadline):
                break
            traces.append(
                run_task(
                    task,
                    environment,
                    "training",
                    telemetry=events,
                    environment_id=f"{environment_id}:training",
                    grade=False,
                )
            )
            if _deadline_reached(deadline):
                break
    return events, traces


def _trace_summary(
    traces: list[Trace],
    events: list[ToolEvent],
    expected_tasks: int,
) -> dict[str, Any]:
    tool_summary = summarize_tool_events(events)
    return {
        "tasks": len(traces),
        "all_tasks_completed": len(traces) == expected_tasks,
        "input_token_proxy": sum(trace.input_token_proxy for trace in traces),
        "output_token_proxy": sum(trace.output_token_proxy for trace in traces),
        "files_read": sum(len(trace.files_read) for trace in traces),
        "tool_calls": len(events),
        "tool_output_bytes": tool_summary["tool_output_bytes"],
        "tool_output_proxy_tokens": tool_summary["tool_output_proxy_tokens"],
        "elapsed_ms": sum(trace.elapsed_ms for trace in traces),
        "_response_hashes": [
            hashlib.sha256(trace.response.encode("utf-8")).hexdigest()
            for trace in traces
        ],
    }


def _build_static_index(corpus_path: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="tokenpilot-static-index-") as directory:
        return build_index(corpus_path, Path(directory) / "index.json")


def _candidate_index(candidate: Candidate) -> dict[str, Any] | None:
    payload = candidate.artifact_payload
    if candidate.transform == "metadata_catalog":
        entries = [
            {"filename": entry["path"], "keywords": entry["search_terms"]}
            for entry in payload["entries"]
        ]
        index: dict[str, Any] = {"entries": entries}
        if "ranking" in payload:
            index["ranking"] = payload["ranking"]
        return index
    elif candidate.transform == "navigation_map":
        index = {"strategy": "term_postings", "entries": payload["entries"]}
        if "match_policy" in payload:
            index["match_policy"] = payload["match_policy"]
        return index
    elif candidate.transform == "json_tool_output_compaction":
        return None
    else:
        raise ValueError(f"unsupported candidate transform: {candidate.transform}")


def _reject_no_behavior_changes(
    research: ResearcherRun,
    corpus_path: Path,
    training_tasks: list[Task],
    *,
    baseline_index: dict[str, Any] | None,
) -> ResearcherRun:
    if research.mode == "deterministic" or not research.candidates:
        return research
    kept: list[Candidate] = []
    rejected_ids: set[str] = set()
    for candidate in research.candidates:
        candidate_index = _candidate_index(candidate)
        if candidate_index is None or not _changes_training_retrieval(
            corpus_path,
            training_tasks,
            baseline_index,
            candidate_index,
        ):
            rejected_ids.add(candidate.candidate_id)
        else:
            kept.append(candidate)
    if not rejected_ids:
        return research
    outcomes = tuple(
        replace(
            outcome,
            status="invalid",
            reason="no_training_behavior_change",
        )
        if outcome.candidate_id in rejected_ids
        else outcome
        for outcome in research.outcomes
    )
    return replace(research, candidates=tuple(kept), outcomes=outcomes)


def _changes_training_retrieval(
    corpus_path: Path,
    training_tasks: list[Task],
    baseline_index: dict[str, Any] | None,
    candidate_index: dict[str, Any],
) -> bool:
    with tempfile.TemporaryDirectory(prefix="tokenpilot-research-check-") as directory:
        root = Path(directory)
        baseline_path = None
        if baseline_index is not None:
            baseline_path = root / "baseline.json"
            baseline_path.write_text(json.dumps(baseline_index), encoding="utf-8")
        candidate_path = root / "candidate.json"
        candidate_path.write_text(json.dumps(candidate_index), encoding="utf-8")
        baseline_environment = Environment(corpus_path, baseline_path)
        candidate_environment = Environment(corpus_path, candidate_path)
        for task in training_tasks:
            baseline_files, _ = baseline_environment.select(task.question)
            candidate_files, _ = candidate_environment.select(task.question)
            if tuple(path.name for path in baseline_files) != tuple(
                path.name for path in candidate_files
            ):
                return True
    return False


def _evaluate(
    corpus_path: Path,
    tasks: list[Task],
    index: dict[str, Any] | None,
    *,
    deadline: float | None = None,
    evaluation_id: str = "evaluation",
    grade: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    events: list[ToolEvent] = []
    with tempfile.TemporaryDirectory(prefix="tokenpilot-evaluation-") as directory:
        index_path = None
        if index is not None:
            index_path = Path(directory) / "index.json"
            index_path.write_text(json.dumps(index), encoding="utf-8")
        environment = Environment(corpus_path, index_path)
        traces = []
        for task in tasks:
            if deadline is not None and _deadline_reached(deadline):
                break
            traces.append(
                run_task(
                    task,
                    environment,
                    "offline_candidate" if index else "baseline",
                    telemetry=events,
                    environment_id=evaluation_id,
                    grade=grade,
                )
            )
            if deadline is not None and _deadline_reached(deadline):
                break
    successes = sum(trace.success is True for trace in traces)
    task_count = len(traces)
    tool_summary = summarize_tool_events(events)
    return {
        "tasks": task_count,
        "successes": successes,
        "success_rate": successes / task_count if task_count and grade else None,
        "all_tasks_completed": task_count == len(tasks),
        "input_token_proxy": sum(trace.input_token_proxy for trace in traces),
        "output_token_proxy": sum(trace.output_token_proxy for trace in traces),
        "files_read": sum(len(trace.files_read) for trace in traces),
        "tool_calls": len(events),
        "tool_output_bytes": tool_summary["tool_output_bytes"],
        "tool_output_proxy_tokens": tool_summary["tool_output_proxy_tokens"],
        "tool_events": tool_summary,
        "elapsed_ms": _elapsed_ms(started),
        "agent_elapsed_ms": sum(trace.elapsed_ms for trace in traces),
        "_response_hashes": [
            hashlib.sha256(trace.response.encode("utf-8")).hexdigest()
            for trace in traces
        ],
        "billed_usd": None,
    }


def _candidate_result(
    candidate: Candidate,
    status: str,
    reason: str,
    evaluation: dict[str, Any] | None,
    *,
    quality_met: bool | None = None,
    training_screen: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "iteration": 1,
        "candidate_id": candidate.candidate_id,
        "transform": candidate.transform,
        "status": status,
        "reason": reason,
        "quality_constraint_met": quality_met,
        "training_screen": training_screen,
        "validation": _public_evaluation(evaluation),
    }


def _public_evaluation(evaluation: dict[str, Any] | None) -> dict[str, Any] | None:
    if evaluation is None:
        return None
    return {
        key: value
        for key, value in evaluation.items()
        if key != "_response_hashes"
    }


def _cost_report(
    config: OptimizationConfig,
    optimization_overhead_ms: float,
    candidate_results: list[dict[str, Any]],
    holdout_result: dict[str, Any] | None,
    total_elapsed_ms: float,
    termination_reason: str | None,
    researcher_report: dict[str, Any],
) -> dict[str, Any]:
    optimization_local_cost = _local_compute_cost(
        optimization_overhead_ms,
        config.local_compute_usd_per_hour,
    )
    rejected_overhead_ms = sum(
        (result.get("training_screen") or {}).get("elapsed_ms", 0.0)
        + (result.get("validation") or {}).get("elapsed_ms", 0.0)
        for result in candidate_results
        if result["status"] in {"rejected", "invalid", "budget_stopped"}
    )
    return {
        "measurement_type": "offline_proxy",
        "optimization_overhead_ms": optimization_overhead_ms,
        "rejected_candidate_evaluation_overhead_ms": round(rejected_overhead_ms, 4),
        "local_compute_usd_per_hour": (
            str(config.local_compute_usd_per_hour)
            if config.local_compute_usd_per_hour is not None
            else None
        ),
        "max_local_compute_usd": (
            str(config.max_local_compute_usd)
            if config.max_local_compute_usd is not None
            else None
        ),
        "optimization_local_compute_usd_estimate": optimization_local_cost,
        "amortized_optimization_local_compute_usd_per_reuse_run": (
            _amortized_local_cost(optimization_local_cost, config.expected_reuse_runs)
        ),
        "total_local_compute_usd_estimate": _local_compute_cost(
            total_elapsed_ms,
            config.local_compute_usd_per_hour,
        ),
        "local_compute_budget_reached": termination_reason == "local_compute_budget",
        "holdout_evaluation_ms": (
            holdout_result["elapsed_ms"] if holdout_result is not None else None
        ),
        "holdout_local_compute_usd_estimate": (
            _local_compute_cost(
                holdout_result["elapsed_ms"],
                config.local_compute_usd_per_hour,
            )
            if holdout_result is not None
            else None
        ),
        "expected_reuse_runs": config.expected_reuse_runs,
        "target_agent_api_cost_usd": None,
        "researcher_estimated_list_price_usd": (
            researcher_report["usage"]["estimated_list_price_usd"]
        ),
        "researcher_usage_complete": (
            researcher_report["usage"]["list_price_cost_complete"]
        ),
        "cost_complete": False,
        "savings_eligible": False,
        "projected_lifecycle_cost_usd": None,
        "break_even_reuse_count": None,
        "expected_savings_usd": None,
        "unavailable_reasons": [
            "The offline target reports proxy tokens, not provider usage.",
            "Proxy tokens are not monetized as API cost or billed savings.",
            "Target-agent provider pricing and billing are unavailable in this offline run.",
        ],
    }


def _local_compute_cost(elapsed_ms: float, rate: Decimal | None) -> str | None:
    if rate is None:
        return None
    cost = Decimal(str(elapsed_ms)) * rate / Decimal(3_600_000)
    return str(cost)


def _amortized_local_cost(cost: str | None, reuse_runs: int) -> str | None:
    if cost is None:
        return None
    return str(Decimal(cost) / Decimal(reuse_runs))


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 4)


def _elapsed_seconds(started: float) -> float:
    return time.perf_counter() - started


def _deadline_reached(deadline: float) -> bool:
    return time.perf_counter() >= deadline


def _deadline_stop_reason(
    deadline: float,
    duration_deadline: float,
    local_compute_deadline: float | None,
) -> str:
    if local_compute_deadline is not None and local_compute_deadline <= duration_deadline:
        return "local_compute_budget"
    if _deadline_reached(deadline):
        return "duration_limit"
    return "evaluation_incomplete"
