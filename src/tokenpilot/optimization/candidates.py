"""Versioned candidate records and an auditable in-memory manifest."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

_STATUSES = {"proposed", "accepted", "rejected", "invalid", "budget_stopped"}
_TERMINAL_STATUSES = {"accepted", "rejected", "invalid", "budget_stopped"}


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    parent_hash: str
    transform: str
    parameters: dict[str, Any]
    artifact_hash: str
    artifact_payload: dict[str, Any]
    evidence_event_ids: tuple[str, ...]
    status: str = "proposed"
    status_reason: str | None = None


class CandidateRegistry:
    def __init__(self, parent_hash: str):
        if not isinstance(parent_hash, str) or not parent_hash:
            raise ValueError("parent_hash must be a non-empty string")
        self.parent_hash = parent_hash
        self._candidates: dict[str, Candidate] = {}
        self._history: list[dict[str, Any]] = []

    def register(self, candidate: Candidate) -> tuple[Candidate, bool]:
        if candidate.parent_hash != self.parent_hash:
            raise ValueError("candidate parent_hash does not match registry")
        expected_id = candidate_identity(
            candidate.parent_hash,
            candidate.transform,
            candidate.parameters,
            candidate.artifact_hash,
        )
        if candidate.candidate_id != expected_id:
            raise ValueError("candidate_id does not match candidate identity")
        existing = self._candidates.get(candidate.candidate_id)
        if existing is not None:
            merged_evidence = tuple(
                dict.fromkeys((*existing.evidence_event_ids, *candidate.evidence_event_ids))
            )
            added_evidence = tuple(
                item for item in merged_evidence if item not in existing.evidence_event_ids
            )
            updated = replace(existing, evidence_event_ids=merged_evidence)
            self._candidates[candidate.candidate_id] = updated
            if added_evidence:
                self._history.append(
                    {
                        "sequence": len(self._history) + 1,
                        "event": "evidence_added",
                        "candidate_id": candidate.candidate_id,
                        "event_ids": list(added_evidence),
                    }
                )
            return updated, False
        if candidate.status != "proposed":
            raise ValueError("new candidates must start in proposed status")
        self._candidates[candidate.candidate_id] = candidate
        self._history.append(
            {
                "sequence": len(self._history) + 1,
                "event": "registered",
                "candidate_id": candidate.candidate_id,
                "from_status": None,
                "to_status": "proposed",
                "reason": "candidate generated",
            }
        )
        return candidate, True

    def update_status(self, candidate_id: str, status: str, reason: str) -> Candidate:
        if status not in _STATUSES - {"proposed"}:
            raise ValueError("status must be accepted, rejected, invalid, or budget_stopped")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("status reason must be non-empty")
        candidate = self._candidates.get(candidate_id)
        if candidate is None:
            raise KeyError("candidate is not registered")
        if candidate.status in _TERMINAL_STATUSES:
            raise ValueError("terminal candidate status cannot be changed")
        updated = replace(candidate, status=status, status_reason=reason)
        self._candidates[candidate_id] = updated
        self._history.append(
            {
                "sequence": len(self._history) + 1,
                "event": "status_change",
                "candidate_id": candidate_id,
                "from_status": candidate.status,
                "to_status": status,
                "reason": reason,
            }
        )
        return updated

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "parent_hash": self.parent_hash,
            "candidates": [
                {
                    "candidate_id": candidate.candidate_id,
                    "parent_hash": candidate.parent_hash,
                    "transform": candidate.transform,
                    "parameters": candidate.parameters,
                    "artifact_hash": candidate.artifact_hash,
                    "evidence_event_ids": list(candidate.evidence_event_ids),
                    "status": candidate.status,
                    "status_reason": candidate.status_reason,
                }
                for candidate in sorted(
                    self._candidates.values(), key=lambda item: item.candidate_id
                )
            ],
            "history": list(self._history),
        }

    def write_manifest(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary.write(content)
                temporary_path = Path(temporary.name)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def candidate_identity(
    parent_hash: str,
    transform: str,
    parameters: dict[str, Any],
    artifact_hash: str,
) -> str:
    identity = {
        "parent_hash": parent_hash,
        "transform": transform,
        "parameters": parameters,
        "artifact_hash": artifact_hash,
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_candidate(
    *,
    parent_hash: str,
    transform: str,
    parameters: dict[str, Any],
    artifact_hash: str,
    artifact_payload: dict[str, Any],
    evidence_event_ids: tuple[str, ...],
) -> Candidate:
    return Candidate(
        candidate_id=candidate_identity(
            parent_hash,
            transform,
            parameters,
            artifact_hash,
        ),
        parent_hash=parent_hash,
        transform=transform,
        parameters=parameters,
        artifact_hash=artifact_hash,
        artifact_payload=artifact_payload,
        evidence_event_ids=evidence_event_ids,
    )
