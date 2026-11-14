"""Stage 5B isolated researcher smoke test execution and verification."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .budget import ExperimentBudgetGuard, ExperimentLimits
from .core import load_tasks
from .optimization.engine import (
    _answer_free_snapshot,
    _candidate_index,
    _run_training_tasks,
)
from .optimization.ollama_provider import (
    create_ollama_researcher_provider,
    validate_local_endpoint,
)
from .optimization.proposal_validation import validate_and_build_proposals
from .optimization.researcher import (
    ProposalProvider,
    ResearcherLimits,
    create_live_researcher_provider,
)
from .optimization.researcher_context import build_research_context
from .optimization.trace_analysis import diagnose_traces
from .pricing import load_price_card
from .usage import PriceCard


def local_ollama_price_card(model: str = "qwen3:4b") -> PriceCard:
    """Zero-cost local price card for local Ollama execution."""
    return PriceCard(
        provider="ollama",
        model=model,
        service_variant="local",
        effective_date="2026-01-01T00:00:00Z",
        source_url="http://127.0.0.1:11434",
        uncached_input_usd_per_million=Decimal("0.00"),
        cache_write_5m_usd_per_million=Decimal("0.00"),
        cache_write_1h_usd_per_million=Decimal("0.00"),
        cache_read_usd_per_million=Decimal("0.00"),
        output_usd_per_million=Decimal("0.00"),
        pricing_version="local_ollama_v1",
    )


@dataclass(frozen=True)
class ResearcherSmokeConfig:
    corpus_path: Path
    tasks_path: Path
    price_card_path: Path | None
    price_card: PriceCard | None
    training_task_ids: tuple[str, ...]
    provider: str
    model: str
    max_proposals_per_response: int
    max_calls: int
    max_context_bytes: int
    max_response_bytes: int
    max_input_tokens: int
    max_output_tokens: int
    max_reserved_exposure_usd: Decimal
    safety_limits: ExperimentLimits
    config_sha256: str
    endpoint: str = "http://127.0.0.1:11434"
    temperature: float = 0.0
    think: bool = False

    def __post_init__(self) -> None:
        if not self.training_task_ids:
            raise ValueError("training_task_ids must not be empty")
        if self.provider not in {"anthropic", "ollama"}:
            raise ValueError(
                f"unsupported provider {self.provider!r}; must be 'anthropic' or 'ollama'"
            )
        if self.max_calls != 1:
            raise ValueError("researcher smoke test requires max_calls == 1")
        if self.max_proposals_per_response < 1:
            raise ValueError("max_proposals_per_response must be positive")
        if self.provider == "anthropic":
            if self.max_reserved_exposure_usd <= Decimal(0):
                raise ValueError("max_reserved_exposure_usd must be positive")
            if self.price_card is None:
                raise ValueError("price_card is required for anthropic provider")
        elif self.provider == "ollama":
            validate_local_endpoint(self.endpoint)


def load_researcher_smoke_config(
    path: Path,
    *,
    project_root: Path,
    provider: str | None = None,
    model: str | None = None,
    endpoint: str | None = None,
) -> ResearcherSmokeConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported researcher smoke config schema")

    def resolve_path(key: str) -> Path:
        val = payload.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{key} must be a non-empty path string")
        candidate = Path(val)
        return candidate if candidate.is_absolute() else (project_root / candidate).resolve()

    corpus_path = resolve_path("corpus_path")
    tasks_path = resolve_path("tasks_path")

    researcher_data = payload.get("researcher")
    if not isinstance(researcher_data, dict):
        raise TypeError("researcher must be an object")

    effective_provider = provider or researcher_data.get("provider", "anthropic")
    effective_model = model or researcher_data.get("model", "claude-haiku-4-5")
    effective_endpoint = endpoint or researcher_data.get("endpoint", "http://127.0.0.1:11434")
    effective_temperature = float(researcher_data.get("temperature", 0.0))
    effective_think = bool(researcher_data.get("think", False))

    price_card_path: Path | None = None
    price_card: PriceCard | None = None
    if effective_provider == "ollama":
        price_card = local_ollama_price_card(effective_model)
    else:
        price_card_path = resolve_path("price_card_path")
        price_card = load_price_card(
            price_card_path,
            expected_provider=effective_provider,
            expected_model=effective_model,
        )

    training_task_ids = payload.get("training_task_ids")
    if not isinstance(training_task_ids, list) or not all(
        isinstance(t, str) for t in training_task_ids
    ):
        raise ValueError("training_task_ids must be an array of strings")

    exposure_raw = researcher_data.get(
        "max_reserved_exposure_usd",
        "0.00" if effective_provider == "ollama" else "0.50",
    )
    try:
        max_reserved_exposure = Decimal(str(exposure_raw))
    except InvalidOperation as error:
        raise ValueError("invalid max_reserved_exposure_usd") from error

    limits_data = payload.get("safety_limits")
    if not isinstance(limits_data, dict):
        raise TypeError("safety_limits must be an object")

    try:
        budget_usd = Decimal(
            str(limits_data.get("budget_usd", "0.00" if effective_provider == "ollama" else "0.50"))
        )
    except InvalidOperation as error:
        raise ValueError("invalid safety_limits.budget_usd") from error

    safety_limits = ExperimentLimits(
        budget_usd=budget_usd,
        max_requests=int(limits_data.get("max_requests", 4)),
        max_input_tokens=int(limits_data.get("max_input_tokens", 4096)),
        max_output_tokens=int(limits_data.get("max_output_tokens", 512)),
        max_retries=int(limits_data.get("max_retries", 0)),
        max_duration_seconds=int(limits_data.get("max_duration_seconds", 120)),
    )

    return ResearcherSmokeConfig(
        corpus_path=corpus_path,
        tasks_path=tasks_path,
        price_card_path=price_card_path,
        price_card=price_card,
        training_task_ids=tuple(training_task_ids),
        provider=effective_provider,
        model=effective_model,
        max_proposals_per_response=int(researcher_data.get("max_proposals_per_response", 3)),
        max_calls=int(researcher_data.get("max_calls", 1)),
        max_context_bytes=int(researcher_data.get("max_context_bytes", 16384)),
        max_response_bytes=int(researcher_data.get("max_response_bytes", 16384)),
        max_input_tokens=int(researcher_data.get("max_input_tokens", 4096)),
        max_output_tokens=int(researcher_data.get("max_output_tokens", 512)),
        max_reserved_exposure_usd=max_reserved_exposure,
        safety_limits=safety_limits,
        config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        endpoint=effective_endpoint,
        temperature=effective_temperature,
        think=effective_think,
    )


def run_researcher_smoke(
    config: ResearcherSmokeConfig,
    *,
    confirm_paid: bool = False,
    allow_local_inference: bool = False,
    budget_guard: ExperimentBudgetGuard | None = None,
    http_client: Any | None = None,
    provider: ProposalProvider | None = None,
) -> dict[str, Any]:
    """Execute a single-call, isolated LLM researcher proposal generation smoke test."""
    started_at = time.perf_counter()
    effective_card = config.price_card or local_ollama_price_card(config.model)
    guard = budget_guard or ExperimentBudgetGuard(
        config.safety_limits,
        effective_card,
        component_prices={
            "researcher": effective_card,
            "agent": effective_card,
        },
    )

    limits = ResearcherLimits(
        max_proposals_per_response=config.max_proposals_per_response,
        max_calls_per_optimization=config.max_calls,
        max_context_bytes=config.max_context_bytes,
        max_response_bytes=config.max_response_bytes,
        max_input_tokens=config.max_input_tokens,
        max_output_tokens=config.max_output_tokens,
        max_reserved_exposure_usd=config.max_reserved_exposure_usd,
        max_duration_seconds=float(config.safety_limits.max_duration_seconds),
    )

    if config.provider == "anthropic":
        if not confirm_paid:
            raise PermissionError(
                "live experiments require --confirm-paid; use --dry-run for an offline preview"
            )
        active_provider = provider or create_live_researcher_provider(
            model=config.model,
            prices=effective_card,
            budget_guard=guard,
            limits=limits,
            confirm_paid=confirm_paid,
            http_client=http_client,
        )
    elif config.provider == "ollama":
        if provider is None and not allow_local_inference:
            raise PermissionError(
                "local inference requires --allow-local-inference; use --dry-run for an offline preview"
            )
        active_provider = provider or create_ollama_researcher_provider(
            model=config.model,
            endpoint=config.endpoint,
            temperature=config.temperature,
            think=config.think,
            limits=limits,
            allow_local_inference=allow_local_inference,
            http_client=http_client,
        )
    else:
        raise ValueError(f"unsupported provider {config.provider!r}")

    # 1. Load frozen synthetic training snapshot without answer lines
    snapshot = _answer_free_snapshot(config.corpus_path)

    # 2. Run training tasks locally using deterministic fixture evaluator
    all_tasks = load_tasks(config.tasks_path)
    tasks_by_id = {t.id: t for t in all_tasks}
    missing_tasks = [t_id for t_id in config.training_task_ids if t_id not in tasks_by_id]
    if missing_tasks:
        raise ValueError(f"configured training tasks missing: {missing_tasks}")
    training_tasks = [tasks_by_id[t_id] for t_id in config.training_task_ids]

    deadline = time.perf_counter() + config.safety_limits.max_duration_seconds
    events, _traces = _run_training_tasks(
        config.corpus_path,
        training_tasks,
        environment_id="baseline",
        deadline=deadline,
        index=None,
    )
    diagnoses = diagnose_traces(events)

    # 3. Build bounded research context
    context = build_research_context(
        snapshot,
        events,
        diagnoses,
        previous_outcomes=[],
        remaining_candidates=config.max_proposals_per_response,
        remaining_evaluations=1,
        expected_reuse_runs=1,
        max_payload_bytes=config.max_context_bytes,
    )

    # 4. Verify no hidden answers are exposed
    serialized_lower = context.serialized.lower()
    answer_leakage_detected = "answer:" in serialized_lower
    if answer_leakage_detected:
        raise RuntimeError("Security violation: hidden answer leakage detected in research context")

    # 5, 6, 7. Preflight token counting, limit enforcement, and single Messages request
    response = active_provider.generate(
        context.serialized,
        max_tokens=limits.max_output_tokens,
        max_response_bytes=limits.max_response_bytes,
        deadline=deadline,
    )

    # 8, 9, 10. Parse tool-use response, validate transformations, construct artifacts locally
    constructed_artifacts: list[dict[str, Any]] = []
    proposal_outcomes: list[dict[str, Any]] = []
    proposals_returned: list[dict[str, Any]] = []

    if response.failure_reason is None and response.raw_content is not None:
        try:
            raw_payload = json.loads(response.raw_content)
            if isinstance(raw_payload, dict) and isinstance(raw_payload.get("proposals"), list):
                proposals_returned = raw_payload["proposals"]
        except json.JSONDecodeError:
            proposals_returned = []

        validation = validate_and_build_proposals(
            response.raw_content,
            snapshot,
            context.evidence_aliases,
            max_proposals=limits.max_proposals_per_response,
            max_response_bytes=limits.max_response_bytes,
        )

        for outcome in validation.outcomes:
            proposal_outcomes.append({
                "proposal_index": outcome.proposal_index,
                "transformation": outcome.transformation,
                "status": outcome.status,
                "reason": outcome.reason,
                "candidate_id": outcome.candidate_id,
                "rationale": outcome.rationale,
            })

        for candidate in validation.candidates:
            # Verify candidate index builds locally
            _candidate_index(candidate)
            constructed_artifacts.append({
                "candidate_id": candidate.candidate_id,
                "transform": candidate.transform,
                "parameters": candidate.parameters,
                "artifact_hash": candidate.artifact_hash,
                "artifact_payload": candidate.artifact_payload,
            })

    elapsed_ms = round((time.perf_counter() - started_at) * 1000, 4)
    total_http_requests = response.token_count_requests + response.messages_requests
    passed = (
        response.failure_reason is None
        and len(constructed_artifacts) > 0
        and not answer_leakage_detected
    )

    return {
        "schema_version": 1,
        "experiment": "researcher-smoke",
        "status": "success" if passed else "failed",
        "passed": passed,
        "failure_reason": response.failure_reason,
        "provider": config.provider,
        "model": config.model,
        "pricing_version": effective_card.pricing_version,
        "paid_api_requests_executed": (
            total_http_requests > 0 if config.provider == "anthropic" else False
        ),
        "http_requests": total_http_requests,
        "token_count_requests": response.token_count_requests,
        "messages_requests": response.messages_requests,
        "provider_tokens": (
            {
                "uncached_input_tokens": response.provider_usage.uncached_input_tokens,
                "cache_write_5m_tokens": response.provider_usage.cache_write_5m_tokens,
                "cache_write_1h_tokens": response.provider_usage.cache_write_1h_tokens,
                "cache_read_tokens": response.provider_usage.cache_read_tokens,
                "output_tokens": response.provider_usage.output_tokens,
            }
            if response.provider_usage is not None
            else None
        ),
        "estimated_list_price_usd": (
            str(response.estimated_list_price_usd)
            if response.estimated_list_price_usd is not None
            else None
        ),
        "actual_provider_billing_usd": None,
        "proposals_returned": proposals_returned,
        "proposal_outcomes": proposal_outcomes,
        "candidate_artifacts": constructed_artifacts,
        "candidate_count": len(constructed_artifacts),
        "candidate_evaluation_launched": False,
        "context_verification": {
            "answer_leakage_detected": answer_leakage_detected,
            "context_bytes": len(context.serialized.encode("utf-8")),
            "evidence_count": len(context.evidence_aliases),
        },
        "budget_guard": guard.to_dict(),
        "elapsed_ms": elapsed_ms,
    }
