"""Controlled two-arm experiments using the Anthropic Messages agent interface."""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from .anthropic_agent import AgentAttempt, AgentRun, AnthropicAgentConfig
from .budget import ExperimentBudgetGuard, ExperimentLimits
from .core import Environment, Task, build_index, load_tasks
from .costs import OptimizationCostLedger
from .pricing import load_price_card
from .snapshots import EnvironmentSnapshot
from .tools import (
    EnvironmentToolExecutor,
    ToolEvent,
    ToolOutputMeasurement,
    summarize_tool_events,
)
from .usage import PriceCard, TokenUsage

AgentFactory = Callable[[AnthropicAgentConfig, PriceCard, EnvironmentToolExecutor], Any]


class Grader(Protocol):
    version: str

    def __call__(self, answer: str, expected: str) -> bool: ...


@dataclass(frozen=True)
class VersionedGrader:
    version: str
    evaluate: Callable[[str, str], bool]

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("grader version must be non-empty")
        if not callable(self.evaluate):
            raise TypeError("grader evaluate must be callable")

    def __call__(self, answer: str, expected: str) -> bool:
        return self.evaluate(answer, expected)


EXACT_MATCH_GRADER = VersionedGrader(
    "exact-match-v1",
    lambda answer, expected: answer.strip().casefold() == expected.strip().casefold(),
)


@dataclass(frozen=True)
class ExperimentConfig:
    corpus_path: Path
    tasks_path: Path
    price_card: PriceCard
    agent_config: AnthropicAgentConfig
    task_ids: tuple[str, ...]
    grader_version: str
    cache_condition: str = "disabled"
    expected_reuse_runs: int = 1
    local_compute_usd_per_hour: Decimal | None = None
    safety_limits: ExperimentLimits | None = None
    telemetry_enabled: bool = False
    trial_count: int = 1

    def __post_init__(self) -> None:
        if not self.task_ids or len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids must be a non-empty sequence of unique IDs")
        if not self.grader_version.strip():
            raise ValueError("grader_version must be non-empty")
        if type(self.telemetry_enabled) is not bool:
            raise ValueError("telemetry_enabled must be a boolean")
        if type(self.trial_count) is not int or self.trial_count < 1:
            raise ValueError("trial_count must be a positive integer")
        if self.cache_condition not in {"disabled", "cold", "warm"}:
            raise ValueError("cache_condition must be disabled, cold, or warm")
        if self.agent_config.cache_enabled != (self.cache_condition != "disabled"):
            raise ValueError("agent cache settings must match cache_condition")
        if type(self.expected_reuse_runs) is not int or self.expected_reuse_runs < 1:
            raise ValueError("expected_reuse_runs must be a positive integer")
        if self.local_compute_usd_per_hour is not None and (
            not isinstance(self.local_compute_usd_per_hour, Decimal)
            or not self.local_compute_usd_per_hour.is_finite()
            or self.local_compute_usd_per_hour < 0
        ):
            raise ValueError("local_compute_usd_per_hour must be a finite non-negative Decimal")
        if self.safety_limits is not None:
            if self.agent_config.max_tokens > self.safety_limits.max_output_tokens:
                raise ValueError("agent max_tokens exceeds safety_limits.max_output_tokens")
            if self.agent_config.max_retries > self.safety_limits.max_retries:
                raise ValueError("agent max_retries exceeds safety_limits.max_retries")


@dataclass(frozen=True)
class TaskOutcome:
    task_id: str
    success: bool
    usage_complete: bool
    usage: TokenUsage | None
    estimated_cost_usd: Decimal | None
    retry_cost_usd: Decimal | None
    tool_calls: int
    attempts: int
    retries: int
    failures: int
    timeouts: int
    elapsed_ms: float
    tool_time_ms: float
    error_code: str | None
    cache_states: tuple[str, ...]
    cache_usage_nonzero: bool
    initialization_ms: float
    validation_ms: float
    attempt_details: tuple[AgentAttempt, ...]
    execution_status: str = "completed"
    tool_events: tuple[ToolEvent, ...] = ()
    tool_output_measurements: tuple[ToolOutputMeasurement, ...] = ()
    trial_index: int = 1


@dataclass(frozen=True)
class ArmReport:
    snapshot_hash: str
    outcomes: tuple[TaskOutcome, ...]

    @property
    def task_count(self) -> int:
        return len(self.outcomes)

    @property
    def successes(self) -> int:
        return sum(outcome.success for outcome in self.outcomes)

    @property
    def task_failures(self) -> int:
        return self.task_count - self.successes

    @property
    def usage_complete(self) -> bool:
        return self.task_count > 0 and all(outcome.usage_complete for outcome in self.outcomes)

    @property
    def api_cost_usd(self) -> Decimal | None:
        if not self.usage_complete or any(
            outcome.estimated_cost_usd is None for outcome in self.outcomes
        ):
            return None
        return sum(
            (
                outcome.estimated_cost_usd
                for outcome in self.outcomes
                if outcome.estimated_cost_usd is not None
            ),
            Decimal(0),
        )

    @property
    def tool_calls(self) -> int:
        return sum(outcome.tool_calls for outcome in self.outcomes)

    @property
    def attempts(self) -> int:
        return sum(outcome.attempts for outcome in self.outcomes)

    @property
    def retries(self) -> int:
        return sum(outcome.retries for outcome in self.outcomes)

    @property
    def failures(self) -> int:
        return sum(outcome.failures for outcome in self.outcomes)

    @property
    def timeouts(self) -> int:
        return sum(outcome.timeouts for outcome in self.outcomes)

    @property
    def retry_cost_usd(self) -> Decimal | None:
        if any(outcome.retry_cost_usd is None for outcome in self.outcomes):
            return None
        return sum(
            (
                outcome.retry_cost_usd
                for outcome in self.outcomes
                if outcome.retry_cost_usd is not None
            ),
            Decimal(0),
        )

    @property
    def elapsed_ms(self) -> float:
        return sum(outcome.elapsed_ms for outcome in self.outcomes)


@dataclass(frozen=True)
class ExperimentReport:
    task_ids: tuple[str, ...]
    grader_version: str
    tasks_sha256: str
    cache_condition: str
    telemetry_enabled: bool
    agent_config: AnthropicAgentConfig
    price_card: PriceCard
    expected_reuse_runs: int
    local_compute_usd_per_hour: Decimal | None
    standard: ArmReport
    optimized: ArmReport
    execution_only_savings_usd: Decimal | None
    net_savings_eligible: bool
    amortized_net_savings_per_task_usd: Decimal | None
    contamination_sources: tuple[str, ...]
    shared_setup_duration_ms: float
    shared_setup_cost_usd: Decimal | None
    standard_lifecycle_cost_usd: Decimal | None
    optimized_lifecycle_cost_usd: Decimal | None
    incremental_optimization_overhead_usd: Decimal | None
    standard_lifecycle_ledger: OptimizationCostLedger
    optimization_ledger: OptimizationCostLedger
    trial_orders: tuple[tuple[str, ...], ...]
    budget_guard: ExperimentBudgetGuard | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "billing_basis": "estimated_list_price",
            "actual_provider_billing_usd": None,
            "budget": self.budget_guard.to_dict() if self.budget_guard is not None else None,
            "task_ids": list(self.task_ids),
            "tasks_sha256": self.tasks_sha256,
            "grader_version": self.grader_version,
            "expected_reuse_runs": self.expected_reuse_runs,
            "local_compute_usd_per_hour": _decimal(self.local_compute_usd_per_hour),
            "experiment_config_sha256": _experiment_config_sha256(self),
            "trial_count": len(self.trial_orders),
            "trials": [
                {"trial_index": index, "order": list(order)}
                for index, order in enumerate(self.trial_orders, start=1)
            ],
            "cache_condition": self.cache_condition,
            "telemetry_enabled": self.telemetry_enabled,
            "agent": {
                "model": self.agent_config.model,
                "max_tokens": self.agent_config.max_tokens,
                "timeout_seconds": self.agent_config.timeout_seconds,
                "max_retries": self.agent_config.max_retries,
                "max_turns": self.agent_config.max_turns,
                "cache_enabled": self.agent_config.cache_enabled,
                "cache_ttl": self.agent_config.cache_ttl,
                "compact_tool_outputs": self.agent_config.compact_tool_outputs,
                "system_prompt_sha256": hashlib.sha256(
                    self.agent_config.system_prompt.encode("utf-8")
                ).hexdigest(),
            },
            "pricing": {
                "provider": self.price_card.provider,
                "model": self.price_card.model,
                "service_variant": self.price_card.service_variant,
                "pricing_version": self.price_card.pricing_version,
                "effective_date": self.price_card.effective_date,
                "source_url": self.price_card.source_url,
                "rates_usd_per_million": {
                    "uncached_input": str(self.price_card.uncached_input_usd_per_million),
                    "cache_write_5m": str(self.price_card.cache_write_5m_usd_per_million),
                    "cache_write_1h": str(self.price_card.cache_write_1h_usd_per_million),
                    "cache_read": str(self.price_card.cache_read_usd_per_million),
                    "output": str(self.price_card.output_usd_per_million),
                },
            },
            "standard": _arm_to_dict(self.standard),
            "optimized": _arm_to_dict(self.optimized),
            "execution_only_savings_usd": _decimal(self.execution_only_savings_usd),
            "net_savings_eligible": self.net_savings_eligible,
            "amortized_net_savings_per_task_usd": _decimal(
                self.amortized_net_savings_per_task_usd
            ),
            "contamination_sources": list(self.contamination_sources),
            "shared_setup_duration_ms": self.shared_setup_duration_ms,
            "shared_setup_cost_usd": _decimal(self.shared_setup_cost_usd),
            "standard_lifecycle_cost_usd": _decimal(self.standard_lifecycle_cost_usd),
            "optimized_lifecycle_cost_usd": _decimal(self.optimized_lifecycle_cost_usd),
            "incremental_optimization_overhead_usd": _decimal(
                self.incremental_optimization_overhead_usd
            ),
            "lifecycle_ledgers": {
                "standard": self.standard_lifecycle_ledger.to_dict(),
                "optimized": self.optimization_ledger.to_dict(),
            },
        }


def load_experiment_config(path: Path, *, project_root: Path) -> ExperimentConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported experiment config schema")

    def project_path(key: str) -> Path:
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path string")
        candidate = Path(value)
        return candidate if candidate.is_absolute() else project_root.resolve() / candidate

    agent_data = payload.get("agent")
    if not isinstance(agent_data, dict):
        raise TypeError("agent must be an object")
    cache_condition = payload.get("cache_condition", "disabled")
    cache_enabled = agent_data.get("cache_enabled", cache_condition != "disabled")
    if type(cache_enabled) is not bool:
        raise ValueError("agent.cache_enabled must be a boolean")
    ttl = payload.get("cache_ttl")
    if not cache_enabled and ttl is not None:
        raise ValueError("cache_ttl requires agent.cache_enabled")
    agent_config = AnthropicAgentConfig(
        model=agent_data["model"],
        max_tokens=agent_data["max_tokens"],
        system_prompt=agent_data["system_prompt"],
        cache_enabled=cache_enabled,
        cache_ttl=ttl if cache_enabled else None,
        timeout_seconds=agent_data.get("timeout_seconds", 60.0),
        max_retries=agent_data.get("max_retries", 2),
        max_turns=agent_data.get("max_turns", 8),
        compact_tool_outputs=agent_data.get("compact_tool_outputs", False),
    )
    task_ids = payload.get("task_ids")
    if not isinstance(task_ids, list) or not all(isinstance(item, str) for item in task_ids):
        raise ValueError("task_ids must be an array of strings")
    rate_value = payload.get("local_compute_usd_per_hour")
    if rate_value is not None and not isinstance(rate_value, str):
        raise ValueError("local_compute_usd_per_hour must be a decimal string or null")
    limits_data = payload.get("safety_limits")
    safety_limits = None
    if limits_data is not None:
        if not isinstance(limits_data, dict):
            raise TypeError("safety_limits must be an object")
        expected_limit_fields = {
            "budget_usd",
            "max_requests",
            "max_input_tokens",
            "max_output_tokens",
            "max_retries",
            "max_duration_seconds",
        }
        if set(limits_data) != expected_limit_fields:
            raise ValueError(
                "safety_limits must define exactly: "
                + ", ".join(sorted(expected_limit_fields))
            )
        budget_value = limits_data["budget_usd"]
        if not isinstance(budget_value, str):
            raise ValueError("safety_limits.budget_usd must be a decimal string")
        safety_limits = ExperimentLimits(
            budget_usd=Decimal(budget_value),
            max_requests=limits_data["max_requests"],
            max_input_tokens=limits_data["max_input_tokens"],
            max_output_tokens=limits_data["max_output_tokens"],
            max_retries=limits_data["max_retries"],
            max_duration_seconds=limits_data["max_duration_seconds"],
        )
    telemetry_enabled = payload.get("telemetry_enabled", False)
    if type(telemetry_enabled) is not bool:
        raise ValueError("telemetry_enabled must be a boolean")
    trial_count = payload.get("trial_count", 1)
    if type(trial_count) is not int or trial_count < 1:
        raise ValueError("trial_count must be a positive integer")
    return ExperimentConfig(
        corpus_path=project_path("corpus_path"),
        tasks_path=project_path("tasks_path"),
        price_card=load_price_card(
            project_path("price_card_path"),
            expected_provider="anthropic",
            expected_model=agent_config.model,
        ),
        agent_config=agent_config,
        task_ids=tuple(task_ids),
        grader_version=payload["grader_version"],
        cache_condition=cache_condition,
        expected_reuse_runs=payload["expected_reuse_runs"],
        local_compute_usd_per_hour=Decimal(rate_value) if rate_value is not None else None,
        safety_limits=safety_limits,
        telemetry_enabled=telemetry_enabled,
        trial_count=trial_count,
    )


def run_experiment(
    config: ExperimentConfig,
    agent_factory: AgentFactory,
    grader: Grader,
    *,
    budget_guard: ExperimentBudgetGuard | None = None,
) -> ExperimentReport:
    _validate_grader_version(config, grader)
    if config.safety_limits is not None and (
        budget_guard is None or budget_guard.limits != config.safety_limits
    ):
        raise ValueError("safety_limits require a matching budget_guard")

    snapshot_started = time.perf_counter()
    snapshot = EnvironmentSnapshot.capture(config.corpus_path)
    snapshot_capture_ms = _elapsed(snapshot_started)
    tasks_by_id = {task.id: task for task in load_tasks(config.tasks_path)}
    missing = [task_id for task_id in config.task_ids if task_id not in tasks_by_id]
    if missing:
        raise ValueError(f"configured task IDs are missing: {', '.join(missing)}")
    tasks = [tasks_by_id[task_id] for task_id in config.task_ids]
    contamination: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="tokenpilot-experiment-") as temporary:
        work = Path(temporary)
        materialize_started = time.perf_counter()
        standard_corpus = snapshot.materialize(work / "standard")
        standard_materialize_ms = _elapsed(materialize_started)
        materialize_started = time.perf_counter()
        optimized_corpus = snapshot.materialize(work / "optimized")
        optimized_materialize_ms = _elapsed(materialize_started)
        index_path = work / "topic-index.json"
        index_started = time.perf_counter()
        index_build_error = False
        try:
            build_index(optimized_corpus, index_path)
        except (OSError, ValueError):
            index_build_error = True
            contamination.add("index_build_failure")
        index_duration_ms = _elapsed(index_started)

        standard_outcomes: list[TaskOutcome] = []
        optimized_outcomes: list[TaskOutcome] = []
        trial_orders = []
        for trial_index in range(1, config.trial_count + 1):
            order = (
                ("standard", "optimized")
                if trial_index % 2 == 1
                else ("optimized", "standard")
            )
            trial_orders.append(order)
            for arm_name in order:
                if arm_name == "standard":
                    arm = _run_arm(
                        tasks,
                        snapshot,
                        standard_corpus,
                        None,
                        config,
                        agent_factory,
                        grader,
                        contamination,
                        budget_guard,
                        trial_index=trial_index,
                        arm_name=arm_name,
                    )
                    standard_outcomes.extend(arm.outcomes)
                else:
                    arm = (
                        _failed_arm(
                            tasks,
                            snapshot,
                            "index_build_error",
                            trial_index=trial_index,
                        )
                        if index_build_error
                        else _run_arm(
                            tasks,
                            snapshot,
                            optimized_corpus,
                            index_path,
                            config,
                            agent_factory,
                            grader,
                            contamination,
                            budget_guard,
                            trial_index=trial_index,
                            arm_name=arm_name,
                        )
                    )
                    optimized_outcomes.extend(arm.outcomes)
        standard = ArmReport(snapshot.content_hash, tuple(standard_outcomes))
        optimized = ArmReport(snapshot.content_hash, tuple(optimized_outcomes))

    if standard.snapshot_hash != optimized.snapshot_hash:
        contamination.add("snapshot_hash_mismatch")
    _check_cache_conditions(config, standard, optimized, contamination)

    standard_ledger = _lifecycle_ledger(
        config,
        standard,
        indexing_ms=None,
        environment_setup_ms=standard_materialize_ms,
    )
    optimized_ledger = _lifecycle_ledger(
        config,
        optimized,
        indexing_ms=index_duration_ms,
        environment_setup_ms=optimized_materialize_ms,
        indexing_failed=index_build_error,
    )
    standard_lifecycle = standard_ledger.total_usd
    optimized_lifecycle = optimized_ledger.total_usd
    incremental_overhead = (
        optimized_lifecycle - standard_lifecycle
        if optimized_lifecycle is not None and standard_lifecycle is not None
        else None
    )
    execution_savings = None
    if standard.api_cost_usd is not None and optimized.api_cost_usd is not None:
        execution_savings = standard.api_cost_usd - optimized.api_cost_usd

    expected_task_sequence = config.task_ids * config.trial_count
    same_tasks = tuple(outcome.task_id for outcome in standard.outcomes) == tuple(
        outcome.task_id for outcome in optimized.outcomes
    ) == expected_task_sequence
    eligible = (
        same_tasks
        and standard.usage_complete
        and optimized.usage_complete
        and optimized.successes >= standard.successes
        and not contamination
        and standard_lifecycle is not None
        and optimized_lifecycle is not None
    )
    net_per_task = None
    if (
        eligible
        and execution_savings is not None
        and standard_lifecycle is not None
        and optimized_lifecycle is not None
        and tasks
    ):
        incremental_lifecycle = optimized_lifecycle - standard_lifecycle
        net_per_task = (
            execution_savings
            - incremental_lifecycle / config.expected_reuse_runs
        ) / len(tasks)

    return ExperimentReport(
        task_ids=config.task_ids,
        grader_version=config.grader_version,
        tasks_sha256=hashlib.sha256(config.tasks_path.read_bytes()).hexdigest(),
        cache_condition=config.cache_condition,
        telemetry_enabled=config.telemetry_enabled,
        agent_config=config.agent_config,
        price_card=config.price_card,
        expected_reuse_runs=config.expected_reuse_runs,
        local_compute_usd_per_hour=config.local_compute_usd_per_hour,
        standard=standard,
        optimized=optimized,
        execution_only_savings_usd=execution_savings,
        net_savings_eligible=eligible,
        amortized_net_savings_per_task_usd=net_per_task,
        contamination_sources=tuple(sorted(contamination)),
        shared_setup_duration_ms=snapshot_capture_ms,
        shared_setup_cost_usd=_local_cost(
            snapshot_capture_ms, config.local_compute_usd_per_hour
        ),
        standard_lifecycle_cost_usd=standard_lifecycle,
        optimized_lifecycle_cost_usd=optimized_lifecycle,
        incremental_optimization_overhead_usd=incremental_overhead,
        standard_lifecycle_ledger=standard_ledger,
        optimization_ledger=optimized_ledger,
        trial_orders=tuple(trial_orders),
        budget_guard=budget_guard,
    )


def run_smoke(
    config: ExperimentConfig,
    agent_factory: AgentFactory,
    grader: Grader,
    *,
    budget_guard: ExperimentBudgetGuard,
) -> dict[str, Any]:
    _validate_grader_version(config, grader)
    if len(config.task_ids) != 1:
        raise ValueError("smoke config must contain exactly one task")
    if config.cache_condition != "disabled":
        raise ValueError("smoke config must disable prompt caching")
    if config.safety_limits is None or budget_guard.limits != config.safety_limits:
        raise ValueError("smoke config and budget guard must use the same explicit limits")

    snapshot = EnvironmentSnapshot.capture(config.corpus_path)
    tasks_by_id = {task.id: task for task in load_tasks(config.tasks_path)}
    task_id = config.task_ids[0]
    if task_id not in tasks_by_id:
        raise ValueError(f"configured task ID is missing: {task_id}")
    task = tasks_by_id[task_id]

    with tempfile.TemporaryDirectory(prefix="tokenpilot-smoke-") as temporary:
        corpus = snapshot.materialize(Path(temporary) / "standard")
        arm = _run_arm(
            [task],
            snapshot,
            corpus,
            None,
            config,
            agent_factory,
            grader,
            set(),
            budget_guard,
        )

    outcome = arm.outcomes[0]
    valid_response = outcome.error_code is None and outcome.attempts > 0
    usage_complete = outcome.usage_complete
    cost_estimated = outcome.estimated_cost_usd is not None
    tool_executed = outcome.tool_calls > 0
    errors_handled = (
        outcome.error_code is None
        or bool(outcome.attempt_details)
        or budget_guard.stopped
    )
    validation = {
        "valid_response": valid_response,
        "usage_complete": usage_complete,
        "cost_estimated": cost_estimated,
        "tool_executed": tool_executed,
        "errors_handled": errors_handled,
        "passed": (
            valid_response
            and usage_complete
            and cost_estimated
            and tool_executed
            and errors_handled
            and not budget_guard.stopped
        ),
    }
    return {
        "experiment_type": "anthropic_smoke",
        "measurement_type": "provider_usage_list_price_estimate",
        "billing_basis": "estimated_list_price",
        "actual_provider_billing_usd": None,
        "tool_output_measurement_type": "offline_token_proxy",
        "paid_api_requests_executed": budget_guard.to_dict()["requests_used"] > 0,
        "model": config.agent_config.model,
        "grader_version": config.grader_version,
        "cache_condition": config.cache_condition,
        "compact_tool_outputs": config.agent_config.compact_tool_outputs,
        "task_id": task_id,
        "environment_snapshot_sha256": snapshot.content_hash,
        "pricing_version": config.price_card.pricing_version,
        "validation": validation,
        "budget": budget_guard.to_dict(),
        "task": _arm_to_dict(arm),
    }


def _run_arm(
    tasks: list[Task],
    snapshot: EnvironmentSnapshot,
    corpus: Path,
    index: Path | None,
    config: ExperimentConfig,
    agent_factory: AgentFactory,
    grader: Grader,
    contamination: set[str],
    budget_guard: ExperimentBudgetGuard | None = None,
    *,
    trial_index: int = 1,
    arm_name: str = "standard",
) -> ArmReport:
    outcomes: list[TaskOutcome] = []
    for task_index, task in enumerate(tasks):
        if budget_guard is not None and budget_guard.stopped:
            stop_reason = budget_guard.stop_reason or "budget_stop"
            outcomes.extend(
                _not_run_outcome(remaining_task, stop_reason, trial_index=trial_index)
                for remaining_task in tasks[task_index:]
            )
            break
        init_started = time.perf_counter()
        run: AgentRun | None = None
        tool_events: list[ToolEvent] = []
        grade_started: float | None = None
        grade_duration_ms = 0.0
        try:
            if not snapshot.verify(corpus):
                contamination.add("snapshot_mutated")
                raise RuntimeError("environment snapshot changed before task execution")
            environment = Environment(corpus, index)
            tools = EnvironmentToolExecutor(
                environment,
                hide_expected_answers=True,
                telemetry=tool_events if config.telemetry_enabled else None,
                environment_id=(
                    f"{snapshot.content_hash}:{arm_name}:trial-{trial_index}"
                    if config.telemetry_enabled
                    else None
                ),
            )
            if config.telemetry_enabled:
                tools.set_context(task.id, 0)
            agent = agent_factory(config.agent_config, config.price_card, tools)
            init_duration_ms = _elapsed(init_started)
            run = agent.run(task.id, task.question)
            grade_started = time.perf_counter()
            success = run.error_code is None and bool(grader(run.answer, task.expected))
            if not snapshot.verify(corpus):
                contamination.add("snapshot_mutated")
                success = False
            grade_duration_ms = _elapsed(grade_started)
        except Exception as error:  # noqa: BLE001 - each task failure must be recorded
            init_duration_ms = _elapsed(init_started)
            if run is None:
                error_code = type(error).__name__
                success = False
            else:
                error_code = run.error_code or type(error).__name__
                success = False
            if grade_started is not None:
                grade_duration_ms = _elapsed(grade_started)
        else:
            error_code = run.error_code

        attempts = run.attempts if run is not None else ()
        cache_states = tuple(
            attempt.usage_observation.cache_state
            for attempt in attempts
            if attempt.usage_observation is not None
        )
        usage_complete = bool(attempts) and all(
            attempt.usage is not None
            and attempt.estimated_cost_usd is not None
            and attempt.usage_observation is not None
            and attempt.usage_observation.complete
            for attempt in attempts
        )
        total_usage = (
            _sum_usage(attempt.usage for attempt in attempts if attempt.usage is not None)
            if usage_complete
            else None
        )
        cost = (
            sum(
                (
                    attempt.estimated_cost_usd
                    for attempt in attempts
                    if attempt.estimated_cost_usd is not None
                ),
                Decimal(0),
            )
            if usage_complete
            else None
        )
        retry_attempts = [attempt for attempt in attempts if attempt.is_retry]
        retry_cost = (
            sum(
                (
                    attempt.estimated_cost_usd
                    for attempt in retry_attempts
                    if attempt.estimated_cost_usd is not None
                ),
                Decimal(0),
            )
            if all(attempt.estimated_cost_usd is not None for attempt in retry_attempts)
            else None
        )
        cache_usage_nonzero = any(
            observation is not None
            and any(
                value not in {None, 0}
                for value in (
                    observation.cache_read_tokens,
                    observation.cache_write_5m_tokens,
                    observation.cache_write_1h_tokens,
                )
            )
            for observation in (attempt.usage_observation for attempt in attempts)
        ) or any(
            attempt.usage is not None
            and any(
                value != 0
                for value in (
                    attempt.usage.cache_read_tokens,
                    attempt.usage.cache_write_5m_tokens,
                    attempt.usage.cache_write_1h_tokens,
                )
            )
            for attempt in attempts
        )
        outcomes.append(
            TaskOutcome(
                task.id,
                success,
                usage_complete,
                total_usage,
                cost,
                retry_cost,
                run.tool_calls if run is not None else 0,
                len(attempts),
                run.retry_count if run is not None else 0,
                sum(attempt.outcome != "success" for attempt in attempts),
                sum(attempt.timed_out for attempt in attempts),
                run.elapsed_ms if run is not None else init_duration_ms,
                run.tool_time_ms if run is not None else 0.0,
                error_code,
                cache_states,
                cache_usage_nonzero,
                init_duration_ms,
                grade_duration_ms,
                tuple(attempts),
                "completed",
                tuple(tool_events),
                run.tool_output_measurements if run is not None else (),
                trial_index,
            )
        )
    return ArmReport(snapshot.content_hash, tuple(outcomes))


def _validate_grader_version(config: ExperimentConfig, grader: Grader) -> None:
    grader_version = getattr(grader, "version", None)
    if not isinstance(grader_version, str) or not grader_version.strip():
        raise ValueError("grader must declare a grader version")
    if grader_version != config.grader_version:
        raise ValueError("configured grader version does not match the grader version")


def _lifecycle_ledger(
    config: ExperimentConfig,
    arm: ArmReport,
    *,
    indexing_ms: float | None,
    environment_setup_ms: float,
    indexing_failed: bool = False,
) -> OptimizationCostLedger:
    ledger = OptimizationCostLedger()
    local_rate = config.local_compute_usd_per_hour
    total_init_ms = environment_setup_ms + sum(
        outcome.initialization_ms for outcome in arm.outcomes
    )
    ledger.record_local("environment_initialization", total_init_ms, local_rate)
    if indexing_ms is None:
        ledger.mark_not_applicable("indexing", "standard arm uses no index")
    else:
        ledger.record_local(
            "indexing",
            indexing_ms,
            local_rate,
            outcome="failure" if indexing_failed else "success",
        )
    ledger.mark_not_applicable("optimization_agent", "static deterministic index; no API optimizer")
    ledger.record_local(
        "validation",
        sum(outcome.validation_ms for outcome in arm.outcomes),
        local_rate,
    )
    ledger.record_local(
        "ongoing",
        sum(outcome.tool_time_ms for outcome in arm.outcomes),
        local_rate,
    )
    return ledger


def _failed_arm(
    tasks: list[Task],
    snapshot: EnvironmentSnapshot,
    error_code: str,
    *,
    trial_index: int = 1,
) -> ArmReport:
    return ArmReport(
        snapshot.content_hash,
        tuple(
            TaskOutcome(
                task_id=task.id,
                success=False,
                usage_complete=False,
                usage=None,
                estimated_cost_usd=None,
                retry_cost_usd=Decimal(0),
                tool_calls=0,
                attempts=0,
                retries=0,
                failures=0,
                timeouts=0,
                elapsed_ms=0.0,
                tool_time_ms=0.0,
                error_code=error_code,
                cache_states=(),
                cache_usage_nonzero=False,
                initialization_ms=0.0,
                validation_ms=0.0,
                attempt_details=(),
                execution_status="not_run",
                trial_index=trial_index,
            )
            for task in tasks
        ),
    )


def _not_run_outcome(task: Task, reason: str, *, trial_index: int = 1) -> TaskOutcome:
    return TaskOutcome(
        task_id=task.id,
        success=False,
        usage_complete=False,
        usage=None,
        estimated_cost_usd=None,
        retry_cost_usd=None,
        tool_calls=0,
        attempts=0,
        retries=0,
        failures=0,
        timeouts=0,
        elapsed_ms=0.0,
        tool_time_ms=0.0,
        error_code=reason,
        cache_states=(),
        cache_usage_nonzero=False,
        initialization_ms=0.0,
        validation_ms=0.0,
        attempt_details=(),
        execution_status="not_run",
        trial_index=trial_index,
    )


def _check_cache_conditions(
    config: ExperimentConfig,
    standard: ArmReport,
    optimized: ArmReport,
    contamination: set[str],
) -> None:
    for arm in (standard, optimized):
        for outcome in arm.outcomes:
            if not config.agent_config.cache_enabled and (
                outcome.cache_usage_nonzero
                or any(state != "disabled" for state in outcome.cache_states)
            ):
                contamination.add("cache_usage_when_disabled")
    if config.cache_condition != "disabled":
        expected_state = config.cache_condition
        for arm in (standard, optimized):
            for outcome in arm.outcomes:
                if not outcome.cache_states or outcome.cache_states[0] != expected_state:
                    contamination.add("cache_condition_mismatch")
        standard_states = {
            (outcome.trial_index, outcome.task_id): outcome.cache_states
            for outcome in standard.outcomes
        }
        optimized_states = {
            (outcome.trial_index, outcome.task_id): outcome.cache_states
            for outcome in optimized.outcomes
        }
        if standard_states != optimized_states:
            contamination.add("cache_state_mismatch")


def _arm_to_dict(arm: ArmReport) -> dict[str, Any]:
    tool_events = tuple(
        event for outcome in arm.outcomes for event in outcome.tool_events
    )
    tool_output_measurements = tuple(
        measurement
        for outcome in arm.outcomes
        for measurement in outcome.tool_output_measurements
    )
    return {
        "snapshot_hash": arm.snapshot_hash,
        "task_count": arm.task_count,
        "successes": arm.successes,
        "task_failures": arm.task_failures,
        "usage_complete": arm.usage_complete,
        "api_cost_usd": _decimal(arm.api_cost_usd),
        "tool_calls": arm.tool_calls,
        "attempts": arm.attempts,
        "retries": arm.retries,
        "api_failures": arm.failures,
        "timeouts": arm.timeouts,
        "retry_cost_usd": _decimal(arm.retry_cost_usd),
        "elapsed_ms": arm.elapsed_ms,
        "tool_time_ms": sum(outcome.tool_time_ms for outcome in arm.outcomes),
        "telemetry_measurement_type": "offline_token_proxy",
        "telemetry": summarize_tool_events(tool_events),
        "tool_events": [_tool_event_to_dict(event) for event in tool_events],
        "tool_output_compaction": _compaction_summary(tool_output_measurements),
        "tasks": [
            {
                "task_id": outcome.task_id,
                "trial_index": outcome.trial_index,
                "execution_status": outcome.execution_status,
                "success": outcome.success,
                "usage_complete": outcome.usage_complete,
                "usage": _usage_to_dict(outcome.usage),
                "estimated_cost_usd": _decimal(outcome.estimated_cost_usd),
                "retry_cost_usd": _decimal(outcome.retry_cost_usd),
                "tool_calls": outcome.tool_calls,
                "attempts": outcome.attempts,
                "retries": outcome.retries,
                "api_failures": outcome.failures,
                "timeouts": outcome.timeouts,
                "elapsed_ms": outcome.elapsed_ms,
                "tool_time_ms": outcome.tool_time_ms,
                "error_code": outcome.error_code,
                "cache_states": list(outcome.cache_states),
                "cache_usage_nonzero": outcome.cache_usage_nonzero,
                "initialization_ms": outcome.initialization_ms,
                "validation_ms": outcome.validation_ms,
                "attempt_details": [
                    _attempt_to_dict(attempt) for attempt in outcome.attempt_details
                ],
                "telemetry": summarize_tool_events(outcome.tool_events),
                "tool_events": [
                    _tool_event_to_dict(event) for event in outcome.tool_events
                ],
                "tool_output_compaction": _compaction_summary(
                    outcome.tool_output_measurements
                ),
            }
            for outcome in arm.outcomes
        ],
    }


def _compaction_summary(
    measurements: tuple[ToolOutputMeasurement, ...],
) -> dict[str, Any]:
    original_bytes = sum(item.original_bytes for item in measurements)
    sent_bytes = sum(item.sent_bytes for item in measurements)
    original_proxy_tokens = sum(item.original_proxy_tokens for item in measurements)
    sent_proxy_tokens = sum(item.sent_proxy_tokens for item in measurements)
    return {
        "measurement_type": "offline_token_proxy",
        "tool_results": len(measurements),
        "original_bytes": original_bytes,
        "sent_bytes": sent_bytes,
        "bytes_saved": original_bytes - sent_bytes,
        "original_proxy_tokens": original_proxy_tokens,
        "sent_proxy_tokens": sent_proxy_tokens,
        "proxy_tokens_saved": original_proxy_tokens - sent_proxy_tokens,
        "compaction_duration_ms": sum(
            item.compaction_duration_ms for item in measurements
        ),
    }


def _tool_event_to_dict(event: ToolEvent) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "task_id": event.task_id,
        "turn_index": event.turn_index,
        "environment_id": event.environment_id,
        "tool_name": event.tool_name,
        "arguments_sha256": event.arguments_sha256,
        "result_bytes": event.result_bytes,
        "result_proxy_tokens": event.result_proxy_tokens,
        "result_item_count": event.result_item_count,
        "duration_ms": event.duration_ms,
        "success": event.success,
        "error_type": event.error_type,
    }


def _decimal(value: Decimal | None) -> str | None:
    return str(value) if value is not None else None


def _experiment_config_sha256(report: ExperimentReport) -> str:
    config = {
        "task_ids": list(report.task_ids),
        "grader_version": report.grader_version,
        "tasks_sha256": report.tasks_sha256,
        "cache_condition": report.cache_condition,
        "telemetry_enabled": report.telemetry_enabled,
        "trials": [list(order) for order in report.trial_orders],
        "expected_reuse_runs": report.expected_reuse_runs,
        "local_compute_usd_per_hour": _decimal(report.local_compute_usd_per_hour),
        "environment_snapshot_sha256": report.standard.snapshot_hash,
        "agent": {
            "model": report.agent_config.model,
            "max_tokens": report.agent_config.max_tokens,
            "timeout_seconds": report.agent_config.timeout_seconds,
            "max_retries": report.agent_config.max_retries,
            "max_turns": report.agent_config.max_turns,
            "cache_enabled": report.agent_config.cache_enabled,
            "cache_ttl": report.agent_config.cache_ttl,
            "compact_tool_outputs": report.agent_config.compact_tool_outputs,
            "system_prompt_sha256": hashlib.sha256(
                report.agent_config.system_prompt.encode("utf-8")
            ).hexdigest(),
        },
        "pricing": {
            "provider": report.price_card.provider,
            "model": report.price_card.model,
            "service_variant": report.price_card.service_variant,
            "pricing_version": report.price_card.pricing_version,
            "effective_date": report.price_card.effective_date,
            "rates": {
                "uncached_input": str(
                    report.price_card.uncached_input_usd_per_million
                ),
                "cache_write_5m": str(
                    report.price_card.cache_write_5m_usd_per_million
                ),
                "cache_write_1h": str(
                    report.price_card.cache_write_1h_usd_per_million
                ),
                "cache_read": str(report.price_card.cache_read_usd_per_million),
                "output": str(report.price_card.output_usd_per_million),
            },
        },
        "safety_limits": (
            {
                "budget_usd": str(report.budget_guard.limits.budget_usd),
                "max_requests": report.budget_guard.limits.max_requests,
                "max_input_tokens": report.budget_guard.limits.max_input_tokens,
                "max_output_tokens": report.budget_guard.limits.max_output_tokens,
                "max_retries": report.budget_guard.limits.max_retries,
                "max_duration_seconds": report.budget_guard.limits.max_duration_seconds,
            }
            if report.budget_guard is not None
            else None
        ),
    }
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _local_cost(duration_ms: float, usd_per_hour: Decimal | None) -> Decimal | None:
    if usd_per_hour is None:
        return None
    return Decimal(str(duration_ms)) * usd_per_hour / Decimal(3_600_000)


def _sum_usage(usages: Any) -> TokenUsage:
    usage_list = tuple(usages)
    return TokenUsage(
        uncached_input_tokens=sum(item.uncached_input_tokens for item in usage_list),
        cache_write_5m_tokens=sum(item.cache_write_5m_tokens for item in usage_list),
        cache_write_1h_tokens=sum(item.cache_write_1h_tokens for item in usage_list),
        cache_read_tokens=sum(item.cache_read_tokens for item in usage_list),
        output_tokens=sum(item.output_tokens for item in usage_list),
    )


def _usage_to_dict(usage: TokenUsage | None) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "uncached_input_tokens": usage.uncached_input_tokens,
        "cache_write_5m_tokens": usage.cache_write_5m_tokens,
        "cache_write_1h_tokens": usage.cache_write_1h_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "output_tokens": usage.output_tokens,
    }


def _attempt_to_dict(attempt: AgentAttempt) -> dict[str, Any]:
    observation = attempt.usage_observation
    return {
        "attempt_number": attempt.attempt_number,
        "is_retry": attempt.is_retry,
        "outcome": attempt.outcome,
        "duration_ms": attempt.duration_ms,
        "error_type": attempt.error_type,
        "status_code": attempt.status_code,
        "timed_out": attempt.timed_out,
        "request_id": attempt.request_id,
        "model": attempt.model,
        "stop_reason": attempt.stop_reason,
        "usage_complete": observation.complete if observation is not None else False,
        "usage_observation": (
            {
                "uncached_input_tokens": observation.uncached_input_tokens,
                "output_tokens": observation.output_tokens,
                "cache_read_tokens": observation.cache_read_tokens,
                "cache_write_5m_tokens": observation.cache_write_5m_tokens,
                "cache_write_1h_tokens": observation.cache_write_1h_tokens,
                "cache_state": observation.cache_state,
                "missing_fields": list(observation.missing_fields),
            }
            if observation is not None
            else None
        ),
        "estimated_cost_usd": _decimal(attempt.estimated_cost_usd),
    }


def _elapsed(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 4)
