"""Diagnose only patterns observable in sanitized tool events."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..tools import READ_TOOL_NAMES, SEARCH_TOOL_NAMES, ToolEvent


@dataclass(frozen=True)
class TraceDiagnosis:
    kind: str
    supporting_event_ids: tuple[str, ...]
    observation: int


def diagnose_traces(
    events: tuple[ToolEvent, ...] | list[ToolEvent],
    *,
    broad_search_threshold: int = 5,
    large_output_bytes: int = 4096,
) -> tuple[TraceDiagnosis, ...]:
    if type(broad_search_threshold) is not int or broad_search_threshold < 1:
        raise ValueError("broad_search_threshold must be a positive integer")
    if type(large_output_bytes) is not int or large_output_bytes < 1:
        raise ValueError("large_output_bytes must be a positive integer")

    successful = [event for event in events if event.success]
    diagnoses: list[TraceDiagnosis] = []
    # 1. Repeated searches across normalized search/list tool names
    search_groups: dict[tuple[str, str], list[ToolEvent]] = defaultdict(list)
    for event in successful:
        if event.tool_name in SEARCH_TOOL_NAMES:
            search_groups[(event.tool_name, event.arguments_sha256)].append(event)
    repeated_search_events: list[ToolEvent] = []
    for s_group in search_groups.values():
        if len(s_group) > 1:
            repeated_search_events.extend(s_group)
    if repeated_search_events:
        diagnoses.append(
            TraceDiagnosis(
                "repeated_search",
                tuple(event.event_id for event in repeated_search_events),
                len(repeated_search_events),
            )
        )

    # 2. Repeated file reads
    read_groups: dict[str, list[ToolEvent]] = defaultdict(list)
    for event in successful:
        if event.tool_name in READ_TOOL_NAMES:
            read_groups[event.arguments_sha256].append(event)
    repeated_read_events: list[ToolEvent] = []
    for r_group in read_groups.values():
        if len(r_group) > 1:
            repeated_read_events.extend(r_group)
    if repeated_read_events:
        diagnoses.append(
            TraceDiagnosis(
                "repeated_file_read",
                tuple(event.event_id for event in repeated_read_events),
                len(repeated_read_events),
            )
        )

    # 3. Broad searches
    broad = [
        event
        for event in successful
        if event.tool_name in SEARCH_TOOL_NAMES
        and event.result_item_count >= broad_search_threshold
    ]
    if broad:
        diagnoses.append(
            TraceDiagnosis(
                "broad_search",
                tuple(event.event_id for event in broad),
                max(event.result_item_count for event in broad),
            )
        )

    # 4. Navigation loops
    by_task: dict[str, list[ToolEvent]] = defaultdict(list)
    for event in successful:
        by_task[event.task_id].append(event)
    loop_events: dict[str, ToolEvent] = {}
    for task_events in by_task.values():
        for index in range(len(task_events) - 3):
            first = task_events[index : index + 2]
            second = task_events[index + 2 : index + 4]
            first_signature = tuple(
                (event.tool_name, event.arguments_sha256) for event in first
            )
            second_signature = tuple(
                (event.tool_name, event.arguments_sha256) for event in second
            )
            tool_names = {event.tool_name for event in first}
            has_search = any(name in SEARCH_TOOL_NAMES for name in tool_names)
            has_read = any(name in READ_TOOL_NAMES for name in tool_names)
            if first_signature == second_signature and has_search and has_read:
                loop_events.update((event.event_id, event) for event in (*first, *second))
    if loop_events:
        diagnoses.append(
            TraceDiagnosis(
                "navigation_loop",
                tuple(loop_events),
                len(loop_events) // 2,
            )
        )

    # 5. Empty searches
    empty = [
        event
        for event in successful
        if event.tool_name in SEARCH_TOOL_NAMES and event.result_item_count == 0
    ]
    if empty:
        diagnoses.append(
            TraceDiagnosis("empty_search", tuple(event.event_id for event in empty), len(empty))
        )

    failures = [event for event in events if not event.success]
    if failures:
        diagnoses.append(
            TraceDiagnosis("tool_failure", tuple(event.event_id for event in failures), len(failures))
        )

    large = [
        event for event in successful if event.result_bytes >= large_output_bytes
    ]
    if large:
        diagnoses.append(
            TraceDiagnosis(
                "large_tool_output",
                tuple(event.event_id for event in large),
                max(event.result_bytes for event in large),
            )
        )
    return tuple(sorted(diagnoses, key=lambda item: item.kind))
