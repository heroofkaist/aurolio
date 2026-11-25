"""Paired comparison for an installed local Ollama chat model."""

import json
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import httpx2

from tokenpilot.ollama_agent import CodingAgentModelAdapter, ModelRuntimeError, OllamaAgentConfig

from .runtime import _deduplicate_context
from .types import ContextBlock

_LOCAL_ENDPOINT = "http://127.0.0.1:11434"
_ARMS = ("baseline", "deduplicate")
_MAX_CASES = 50
_CONTEXT_TOKENS = 8192
_OUTPUT_TOKENS = 192
_REQUEST_TIMEOUT = 30
_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
_SYSTEM = "Answer the question using the supplied context. Return the answer only."
_TERMINAL_REASONS = ("stop", "length")


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    context: tuple[ContextBlock, ...]
    expected: str


def _block(value: str | dict, index: int) -> ContextBlock:
    if isinstance(value, str) and value.strip():
        return ContextBlock(value)
    if isinstance(value, dict) and value.keys() <= {"text", "pinned"}:
        text, pinned = value.get("text"), value.get("pinned", False)
        if isinstance(text, str) and text.strip() and type(pinned) is bool:
            return ContextBlock(text, pinned)
    raise ValueError(f"Case {index} has an invalid context block")


def _question_payload(question: str, context: tuple[ContextBlock, ...]) -> str:
    return json.dumps({
        "question": question,
        "context": [block.text for block in context],
    }, ensure_ascii=False)


def load_cases(path: Path) -> list[Case]:
    with path.open("rb") as stream:
        data = stream.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("Cases file exceeds 1 MB")
    rows = json.loads(data.decode("utf-8"))
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_CASES:
        raise ValueError(f"Cases file must be an array of 1–{_MAX_CASES} case objects")
    cases = []
    seen = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or row.keys() != {"id", "question", "context", "expected"}:
            raise ValueError(f"Case {index} requires id, question, context and expected fields")
        case_id = row["id"]
        if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", case_id):
            raise ValueError(f"Case {index} requires an opaque identifier of 1–64 characters")
        if case_id in seen:
            raise ValueError(f"Case {index} has a duplicate identifier")
        values = (row["question"], row["expected"])
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError(f"Case {index} requires nonempty question and expected strings")
        if not isinstance(row["context"], list):
            raise TypeError(f"Case {index} context must be an array")
        context = tuple(_block(value, index) for value in row["context"])
        if len(_question_payload(row["question"], context).encode()) > 6000:
            raise ValueError(f"Case {index} exceeds the 6,000-byte prompt limit")
        cases.append(Case(case_id, row["question"], context, row["expected"].strip()))
        seen.add(case_id)
    return cases


def _metadata(client: httpx2.Client, model: str) -> dict:
    name = model.casefold()
    if name.startswith("cloud:") or name.endswith((":cloud", "-cloud")):
        raise ValueError("Cloud model references are unsupported. Supply a locally installed tag.")
    version = client.get("/api/version", timeout=5).raise_for_status().json()["version"]
    tags = client.get("/api/tags", timeout=5).raise_for_status().json()["models"]
    tag = next((item for item in tags if item["name"] == model), None)
    if tag is None:
        raise ValueError("Model tag is not installed. Use an exact name from ollama list.")
    if tag.get("remote_model") or tag.get("remote_host"):
        raise ValueError("Evaluation requires a locally stored model")
    profile = client.post("/api/show", json={"model": model}, timeout=5).raise_for_status().json()
    if (profile.get("remote_model") or profile.get("remote_host")
            or profile.get("details", {}).get("format") not in {"gguf", "safetensors"}):
        raise ValueError("Evaluation requires a locally stored model with GGUF or safetensors weights")
    digest = tag.get("digest")
    if not isinstance(digest, str) or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", digest):
        raise ValueError("Ollama did not provide a valid model digest")
    if not isinstance(version, str) or not version:
        raise ValueError("Ollama did not provide its version")
    return {"name": model, "digest": digest, "ollama_version": version}


def _measure(
    adapter: CodingAgentModelAdapter,
    case: Case,
    context: tuple[ContextBlock, ...],
    structured: bool,
    transform_ms: float,
) -> dict:
    started = perf_counter()
    try:
        response = adapter.chat([
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _question_payload(case.question, context)},
        ], (), _REQUEST_TIMEOUT, response_format=_ANSWER_SCHEMA if structured else None,
            context_tokens=_CONTEXT_TOKENS, require_full_context=True)
        elapsed = (perf_counter() - started) * 1000 + transform_ms
    except (httpx2.HTTPError, ModelRuntimeError, ValueError, AttributeError, TypeError) as exc:
        return {"measurement_error": type(exc).__name__}
    counts = (response.prompt_tokens, response.output_tokens)
    if not all(type(value) is int and value >= 0 for value in counts) or counts[0] == 0:
        return {"measurement_error": "MissingUsage", "elapsed_ms": elapsed}
    if response.done is not True or response.done_reason not in _TERMINAL_REASONS:
        return {"measurement_error": "IncompleteResponse", "elapsed_ms": elapsed}
    answer = response.content
    if structured:
        try:
            data = json.loads(answer)
            answer = data["answer"] if isinstance(data, dict) and data.keys() == {"answer"} else ""
        except (json.JSONDecodeError, TypeError):
            answer = ""
    return {
        "passed": (isinstance(answer, str) and answer.strip() == case.expected
                   and response.done_reason == "stop"),
        "input_tokens": counts[0], "output_tokens": counts[1],
        "elapsed_ms": elapsed, "intervention_ms": transform_ms,
        "stop_reason": response.done_reason,
    }


def _summarize(measurements: list[dict], hourly_rate: float | None, complete: bool) -> dict:
    measured = [sample for sample in measurements if "measurement_error" not in sample]
    passes = sum(sample["passed"] for sample in measured)
    elapsed = sum(sample["elapsed_ms"] for sample in measured)
    per_success = elapsed / passes if complete and passes else None
    return {
        "attempts": len(measurements), "passes": passes,
        "measurement_errors": len(measurements) - len(measured),
        "input_tokens": sum(sample["input_tokens"] for sample in measured) if complete else None,
        "output_tokens": sum(sample["output_tokens"] for sample in measured) if complete else None,
        "elapsed_ms": elapsed if complete else None, "ms_per_success": per_success,
        "estimated_usd_per_success": (
            (per_success / 3_600_000) * hourly_rate
            if per_success is not None and hourly_rate is not None else None
        ),
    }


def _compare(rows: list[dict], arms: dict) -> dict:
    losses = sum(row["baseline"]["passed"] and not row["deduplicate"]["passed"] for row in rows)
    gains = sum(not row["baseline"]["passed"] and row["deduplicate"]["passed"] for row in rows)
    baseline, deduplicate = (arms[arm]["estimated_usd_per_success"] for arm in _ARMS)
    return {
        "regressions": losses, "gains": gains,
        "input_token_reduction_fraction": (
            1 - arms["deduplicate"]["input_tokens"] / arms["baseline"]["input_tokens"]
        ),
        "estimated_cost_reduction_fraction": (
            1 - deduplicate / baseline
            if baseline and deduplicate is not None and not losses and any(row["changed"] for row in rows)
            else None
        ),
    }


def evaluate(
    cases: list[Case],
    model: str,
    *,
    structured: bool = False,
    hourly_rate: float | None = None,
    _transport: httpx2.BaseTransport | None = None,
) -> dict:
    """Run both conditions locally and return usage and exact grades, without answer text."""
    if not 1 <= len(cases) <= _MAX_CASES:
        raise ValueError(f"Evaluation requires 1–{_MAX_CASES} cases")
    if hourly_rate is not None and (not isfinite(hourly_rate) or hourly_rate <= 0):
        raise ValueError("Hourly rate must be a finite positive amount")
    with httpx2.Client(base_url=_LOCAL_ENDPOINT, trust_env=False, transport=_transport) as client:
        metadata = _metadata(client, model)
        warmup_start = perf_counter()
        client.post("/api/chat", json={
            "model": model, "messages": [], "stream": False,
            "options": {"num_ctx": _CONTEXT_TOKENS},
        }, timeout=_REQUEST_TIMEOUT).raise_for_status()
        warmup_ms = (perf_counter() - warmup_start) * 1000
        adapter = CodingAgentModelAdapter(
            OllamaAgentConfig(model=model, max_tokens=_OUTPUT_TOKENS, allow_local_inference=True),
            http_client=client,
        )
        rows = []
        for index, case in enumerate(cases):
            start = perf_counter()
            compact = _deduplicate_context(case.context)
            transform_ms = (perf_counter() - start) * 1000
            contexts = {"baseline": case.context, "deduplicate": compact}
            order = _ARMS if index % 2 == 0 else tuple(reversed(_ARMS))
            row = {"id": case.id, "changed": compact != case.context, "order": order}
            for arm in order:
                row[arm] = _measure(adapter, case, contexts[arm], structured,
                                    transform_ms if arm == "deduplicate" else 0.0)
            rows.append(row)
        try:
            stable_model = metadata == _metadata(client, model)
        except (httpx2.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            stable_model = False
    complete = stable_model and not any("measurement_error" in row[arm] for row in rows for arm in _ARMS)
    arms = {arm: _summarize([row[arm] for row in rows], hourly_rate, complete) for arm in _ARMS}
    return {
        "schema": "aurolio-local-evaluation-v1", "complete": complete, "stable_model": stable_model,
        "model": metadata, "structured": structured, "estimated_usd_per_hour": hourly_rate,
        "warmup_ms": warmup_ms,
        "limits": {"context_tokens": _CONTEXT_TOKENS, "output_tokens": _OUTPUT_TOKENS,
                   "request_timeout_seconds": _REQUEST_TIMEOUT},
        "changed_cases": sum(row["changed"] for row in rows),
        "arms": arms, "comparison": _compare(rows, arms) if complete else None, "cases": rows,
    }
