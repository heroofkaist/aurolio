"""Diagnose only patterns observable in sanitized tool events."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..tools import ToolEvent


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
    for tool_name, diagnosis_kind in (
        ("search_files", "repeated_search"),
        ("read_file", "repeated_file_read"),
    ):
        groups: dict[str, list[ToolEvent]] = defaultdict(list)
        for event in successful:
            if event.tool_name == tool_name:
                groups[event.arguments_sha256].append(event)
        repeated_events: list[ToolEvent] = []
        for group in groups.values():
            if len(group) > 1:
                repeated_events.extend(group)
        if repeated_events:
            diagnoses.append(
                TraceDiagnosis(
                    diagnosis_kind,
                    tuple(event.event_id for event in repeated_events),
                    len(repeated_events),
                )
            )

    broad = [
        event
        for event in successful
        if event.tool_name == "search_files"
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
            if (
                first_signature == second_signature
                and "search_files" in tool_names
                and "read_file" in tool_names
            ):
                loop_events.update((event.event_id, event) for event in (*first, *second))
    if loop_events:
        diagnoses.append(
            TraceDiagnosis(
                "navigation_loop",
                tuple(loop_events),
                len(loop_events) // 2,
            )
        )

    empty = [
        event
        for event in successful
        if event.tool_name == "search_files" and event.result_item_count == 0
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
