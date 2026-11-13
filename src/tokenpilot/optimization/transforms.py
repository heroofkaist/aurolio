"""Deterministic, semantics-preserving harness-side transformations."""
from __future__ import annotations

import json
from typing import Any


def compact_json_tool_output(raw_json: str) -> str:
    """Return compact JSON while preserving the decoded value."""
    if not isinstance(raw_json, str):
        raise TypeError("raw_json must be a string")

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    def reject_non_json_constant(value: str) -> None:
        raise ValueError(f"invalid JSON constant: {value}")

    try:
        value = json.loads(
            raw_json,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_non_json_constant,
        )
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (json.JSONDecodeError, ValueError, OverflowError) as error:
        raise ValueError("tool output must be valid JSON") from error
