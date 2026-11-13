"""Deterministic candidate generation from sanitized trajectory diagnoses."""
from __future__ import annotations

import hashlib
import json

from .candidates import Candidate, make_candidate
from .navigation import build_metadata_catalog, build_navigation_map
from .trace_analysis import TraceDiagnosis
from .workspace import WorkspaceSnapshot

_NAVIGATION_DIAGNOSES = {
    "broad_search",
    "empty_search",
    "navigation_loop",
    "repeated_file_read",
    "repeated_search",
}


def generate_candidates(
    snapshot: WorkspaceSnapshot,
    diagnoses: tuple[TraceDiagnosis, ...] | list[TraceDiagnosis],
) -> tuple[Candidate, ...]:
    candidates: list[Candidate] = []
    navigation_diagnoses = [
        diagnosis for diagnosis in diagnoses if diagnosis.kind in _NAVIGATION_DIAGNOSES
    ]
    if navigation_diagnoses:
        evidence = _unique_event_ids(navigation_diagnoses)
        catalog = build_metadata_catalog(snapshot)
        candidates.append(
            make_candidate(
                parent_hash=snapshot.content_hash,
                transform="metadata_catalog",
                parameters={"catalog_schema_version": 1},
                artifact_hash=catalog.artifact_hash,
                artifact_payload=catalog.payload,
                evidence_event_ids=evidence,
            )
        )
        navigation_map = build_navigation_map(snapshot)
        candidates.append(
            make_candidate(
                parent_hash=snapshot.content_hash,
                transform="navigation_map",
                parameters={"navigation_schema_version": 1},
                artifact_hash=navigation_map.artifact_hash,
                artifact_payload=navigation_map.payload,
                evidence_event_ids=evidence,
            )
        )

    output_diagnoses = [
        diagnosis for diagnosis in diagnoses if diagnosis.kind == "large_tool_output"
    ]
    if output_diagnoses:
        parameters = {
            "compact_tool_outputs": True,
            "serializer_version": 1,
        }
        payload = {"compact_tool_outputs": True}
        identity = {
            "parent_hash": snapshot.content_hash,
            "transform": "json_tool_output_compaction",
            "parameters": parameters,
            "payload": payload,
        }
        artifact_hash = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        candidates.append(
            make_candidate(
                parent_hash=snapshot.content_hash,
                transform="json_tool_output_compaction",
                parameters=parameters,
                artifact_hash=artifact_hash,
                artifact_payload=payload,
                evidence_event_ids=_unique_event_ids(output_diagnoses),
            )
        )
    return tuple(candidates)


def _unique_event_ids(diagnoses: list[TraceDiagnosis]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            event_id
            for diagnosis in diagnoses
            for event_id in diagnosis.supporting_event_ids
        )
    )
