"""Strict validation and trusted construction of researcher-proposed candidates."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .candidates import Candidate, make_candidate
from .navigation import build_metadata_catalog, build_navigation_map
from .workspace import WorkspaceSnapshot

_PROPOSAL_KEYS = {
    "transformation",
    "parameters",
    "rationale",
    "evidence_event_ids",
}
_UNSAFE_RATIONALE = re.compile(
    r"```|<script\b|\bignore (?:all(?: previous)?|previous) instructions\b|"
    r"\b(?:sk-ant-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProposalOutcome:
    proposal_index: int | None
    transformation: str | None
    status: str
    reason: str
    candidate_id: str | None = None
    rationale: str | None = None


@dataclass(frozen=True)
class ProposalValidationResult:
    candidates: tuple[Candidate, ...]
    outcomes: tuple[ProposalOutcome, ...]


def validate_and_build_proposals(
    raw_response: str,
    snapshot: WorkspaceSnapshot,
    evidence_aliases: dict[str, str],
    *,
    max_proposals: int,
    max_response_bytes: int = 65_536,
) -> ProposalValidationResult:
    if not isinstance(raw_response, str):
        raise TypeError("raw_response must be a string")
    if type(max_proposals) is not int or max_proposals < 1:
        raise ValueError("max_proposals must be a positive integer")
    if type(max_response_bytes) is not int or max_response_bytes < 1:
        raise ValueError("max_response_bytes must be a positive integer")
    if len(raw_response.encode("utf-8")) > max_response_bytes:
        return _failure("response_too_large")
    try:
        payload = json.loads(
            raw_response,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_json_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return _failure("malformed_json")
    if not isinstance(payload, dict) or set(payload) != {"proposals"}:
        return _failure("invalid_response_schema")
    proposals = payload["proposals"]
    if not isinstance(proposals, list):
        return _failure("invalid_response_schema")
    if len(proposals) > max_proposals:
        return _failure("proposal_limit_exceeded")

    candidates: list[Candidate] = []
    seen_candidate_ids: set[str] = set()
    outcomes: list[ProposalOutcome] = []
    for index, proposal in enumerate(proposals, start=1):
        result = _build_one(
            proposal,
            index,
            snapshot,
            evidence_aliases,
            seen_candidate_ids,
        )
        if result[0] is not None:
            candidates.append(result[0])
        outcomes.append(result[1])
    return ProposalValidationResult(tuple(candidates), tuple(outcomes))


def _build_one(
    proposal: object,
    index: int,
    snapshot: WorkspaceSnapshot,
    evidence_aliases: dict[str, str],
    seen_candidate_ids: set[str],
) -> tuple[Candidate | None, ProposalOutcome]:
    if not isinstance(proposal, dict) or set(proposal) != _PROPOSAL_KEYS:
        return None, ProposalOutcome(index, None, "invalid", "invalid_proposal_schema")
    transform = proposal["transformation"]
    parameters = proposal["parameters"]
    rationale = proposal["rationale"]
    evidence_ids = proposal["evidence_event_ids"]
    if not isinstance(transform, str):
        return None, ProposalOutcome(index, None, "invalid", "unknown_transformation")
    if not isinstance(parameters, dict):
        return None, ProposalOutcome(index, transform, "invalid", "invalid_parameters")
    if (
        not isinstance(rationale, str)
        or not rationale.strip()
        or len(rationale) > 500
        or _UNSAFE_RATIONALE.search(rationale)
    ):
        return None, ProposalOutcome(index, transform, "invalid", "unsafe_rationale")
    if (
        not isinstance(evidence_ids, list)
        or not evidence_ids
        or any(not isinstance(item, str) for item in evidence_ids)
        or len(set(evidence_ids)) != len(evidence_ids)
        or any(item not in evidence_aliases for item in evidence_ids)
    ):
        return None, ProposalOutcome(index, transform, "invalid", "invalid_evidence")

    if transform == "metadata_catalog":
        ranking = parameters.get("ranking")
        if (
            set(parameters) != {"ranking"}
            or not isinstance(ranking, str)
            or ranking not in {"keyword_overlap", "filename_overlap"}
        ):
            return None, ProposalOutcome(index, transform, "invalid", "invalid_parameters")
        artifact = build_metadata_catalog(snapshot, ranking=ranking)
    elif transform == "navigation_map":
        match_policy = parameters.get("match_policy")
        if (
            set(parameters) != {"match_policy"}
            or not isinstance(match_policy, str)
            or match_policy not in {"any", "all"}
        ):
            return None, ProposalOutcome(index, transform, "invalid", "invalid_parameters")
        artifact = build_navigation_map(snapshot, match_policy=match_policy)
    else:
        return None, ProposalOutcome(index, transform, "invalid", "unknown_transformation")

    candidate = make_candidate(
        parent_hash=snapshot.content_hash,
        transform=transform,
        parameters=parameters,
        artifact_hash=artifact.artifact_hash,
        artifact_payload=artifact.payload,
        evidence_event_ids=tuple(evidence_aliases[item] for item in evidence_ids),
    )
    if candidate.candidate_id in seen_candidate_ids:
        return None, ProposalOutcome(
            index,
            transform,
            "duplicate",
            "duplicate_candidate",
            candidate.candidate_id,
            rationale.strip(),
        )
    seen_candidate_ids.add(candidate.candidate_id)
    return candidate, ProposalOutcome(
        index,
        transform,
        "valid",
        "proposal_validated",
        candidate.candidate_id,
        rationale.strip(),
    )


def _failure(reason: str) -> ProposalValidationResult:
    return ProposalValidationResult(
        (),
        (ProposalOutcome(None, None, "invalid", reason),),
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_non_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")
