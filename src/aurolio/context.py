"""Exact deduplication for caller-designated context blocks."""

import json
from collections.abc import Iterable, Sequence

from .types import ContextBlock


def _retained_indices(blocks: Sequence[ContextBlock]) -> list[int]:
    retained = []
    seen: set[str] = set()
    for index, block in enumerate(blocks):
        if block.pinned:
            retained.append(index)
        elif block.text not in seen:
            retained.append(index)
            seen.add(block.text)
    return retained


def compact_context(blocks: Iterable[ContextBlock]) -> tuple[ContextBlock, ...]:
    """Keep each pinned block and the first unpinned occurrence of each exact text."""
    source = tuple(blocks)
    return tuple(source[index] for index in _retained_indices(source))


def parse_context_block(value: object, label: str) -> ContextBlock:
    if isinstance(value, str) and value.strip():
        return ContextBlock(value)
    if isinstance(value, dict) and value.keys() <= {"text", "pinned"}:
        text, pinned = value.get("text"), value.get("pinned", False)
        if isinstance(text, str) and text.strip() and type(pinned) is bool:
            return ContextBlock(text, pinned)
    raise ValueError(f"Invalid {label}: expected nonblank text and an optional boolean pinned flag")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON object key")
        obj[key] = value
    return obj


def compact_json_context(data: str, *, stats: bool = False) -> tuple[list, dict[str, int]]:
    """Compact the CLI's JSON array while preserving each retained block's representation."""
    source = json.loads(data, object_pairs_hook=_unique_keys)
    if not isinstance(source, list):
        raise TypeError("Context must be a JSON array")
    blocks = [parse_context_block(value, f"context block {index}")
              for index, value in enumerate(source, start=1)]
    text_sizes = []
    for index, block in enumerate(blocks, start=1):
        try:
            text_sizes.append(len(block.text.encode("utf-8")))
        except UnicodeEncodeError as error:
            raise ValueError(f"Invalid context block {index}: text must be valid UTF-8") from error
    kept = _retained_indices(blocks)
    output = [source[index] for index in kept]
    if not stats:
        return output, {}
    removed_bytes = sum(text_sizes) - sum(text_sizes[index] for index in kept)
    return output, {
        "input_blocks": len(blocks),
        "output_blocks": len(output),
        "removed_blocks": len(blocks) - len(output),
        "removed_text_utf8_bytes": removed_bytes,
    }
