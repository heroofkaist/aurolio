"""Local, corpus-bounded tools for the Messages API agent."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .core import Environment, token_proxy

TOOL_SCHEMAS = (
    {
        "name": "list_files",
        "description": "List the files available in the current environment.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "search_files",
        "description": "Find relevant files using the environment's search behavior.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": "Read one file by its corpus filename.",
        "input_schema": {
            "type": "object",
            "properties": {"filename": {"type": "string"}},
            "required": ["filename"],
            "additionalProperties": False,
        },
    },
)

SEARCH_TOOL_NAMES: frozenset[str] = frozenset({
    "search_code",
    "list_files",
    "search_files",
    "grep_search",
    "list_directory",
})

READ_TOOL_NAMES: frozenset[str] = frozenset({
    "read_file",
})


class ToolExecutionError(ValueError):
    """A rejected local tool call with no access outside the environment."""


@dataclass(frozen=True)
class ToolEvent:
    event_id: str
    task_id: str
    turn_index: int
    environment_id: str
    tool_name: str
    arguments_sha256: str
    result_bytes: int
    result_proxy_tokens: int
    result_item_count: int
    duration_ms: float
    success: bool
    error_type: str | None


@dataclass(frozen=True)
class ToolOutputMeasurement:
    original_bytes: int
    sent_bytes: int
    original_proxy_tokens: int
    sent_proxy_tokens: int
    compaction_duration_ms: float = 0.0
    measurement_type: str = "offline_token_proxy"


class EnvironmentToolExecutor:
    def __init__(
        self,
        environment: Environment,
        *,
        hide_expected_answers: bool = False,
        telemetry: list[ToolEvent] | None = None,
        environment_id: str | None = None,
    ):
        if telemetry is not None and (not isinstance(environment_id, str) or not environment_id):
            raise ValueError("environment_id is required when telemetry is enabled")
        self._environment = environment
        self._docs = {path.name: path for path in environment.docs}
        self._corpus = environment.corpus.resolve()
        self._hide_expected_answers = hide_expected_answers
        self._telemetry = telemetry
        self._environment_id = environment_id
        self._task_id = "unassigned"
        self._turn_index = 0
        self._event_sequence = 0

    def execute(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            output = self._execute(name, arguments)
        except Exception as error:
            if self._telemetry is not None:
                self._record_event(
                    name,
                    arguments,
                    None,
                    time.perf_counter() - started,
                    type(error).__name__,
                )
            raise
        if self._telemetry is not None:
            self._record_event(name, arguments, output, time.perf_counter() - started, None)
        return output

    def set_context(self, task_id: str, turn_index: int) -> None:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if type(turn_index) is not int or turn_index < 0:
            raise ValueError("turn_index must be a non-negative integer")
        self._task_id = task_id
        self._turn_index = turn_index

    def _execute(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, Mapping):
            raise ToolExecutionError("tool arguments must be an object")

        if name == "list_files":
            self._require_keys(arguments, set())
            return {"files": sorted(self._docs)}

        if name == "search_files":
            self._require_keys(arguments, {"query"})
            query = arguments["query"]
            if not isinstance(query, str) or not query.strip():
                raise ToolExecutionError("search query must be a non-empty string")
            selected, notice = self._environment.select(query)
            filenames = [self._known_filename(path) for path in selected]
            return {"files": sorted(filenames), "notice": notice}

        if name == "read_file":
            self._require_keys(arguments, {"filename"})
            filename = arguments["filename"]
            if not isinstance(filename, str) or filename not in self._docs:
                raise ToolExecutionError("file is not in the environment")
            path = self._docs[filename]
            self._known_filename(path)
            content = path.read_text(encoding="utf-8")
            if self._hide_expected_answers:
                content = "".join(
                    line for line in content.splitlines(keepends=True)
                    if not line.lstrip().startswith("answer:")
                )
            return {"filename": filename, "content": content}

        raise ToolExecutionError("unknown tool")

    def _record_event(
        self,
        name: str,
        arguments: Any,
        output: dict[str, Any] | None,
        elapsed_seconds: float,
        error_type: str | None,
    ) -> None:
        self._event_sequence += 1
        arguments_sha256 = _arguments_sha256(arguments)
        if output is None:
            result_bytes = 0
            result_proxy_tokens = 0
            result_item_count = 0
        else:
            serialized = json.dumps(output, sort_keys=True)
            result_bytes = len(serialized.encode("utf-8"))
            result_proxy_tokens = token_proxy(serialized)
            files = output.get("files")
            result_item_count = len(files) if isinstance(files, list) else 0
        self._telemetry.append(
            ToolEvent(
                event_id=(
                    f"{self._environment_id}:{self._task_id}:"
                    f"{self._turn_index}:{self._event_sequence}"
                ),
                task_id=self._task_id,
                turn_index=self._turn_index,
                environment_id=self._environment_id,
                tool_name=(
                    name
                    if type(name) is str
                    and name in {"list_files", "search_files", "read_file"}
                    else "unknown_tool"
                ),
                arguments_sha256=arguments_sha256,
                result_bytes=result_bytes,
                result_proxy_tokens=result_proxy_tokens,
                result_item_count=result_item_count,
                duration_ms=round(elapsed_seconds * 1000, 4),
                success=error_type is None,
                error_type=error_type,
            )
        )

    @staticmethod
    def _require_keys(arguments: Mapping[str, Any], expected: set[str]) -> None:
        if set(arguments) != expected:
            raise ToolExecutionError("tool arguments do not match the schema")

    def _known_filename(self, path: Path) -> str:
        resolved = path.resolve()
        if resolved.parent != self._corpus or resolved.name not in self._docs:
            raise ToolExecutionError("search returned a file outside the environment")
        return resolved.name


def summarize_tool_events(events: list[ToolEvent] | tuple[ToolEvent, ...]) -> dict[str, int]:
    successful_reads = [
        event
        for event in events
        if event.tool_name == "read_file" and event.success
    ]
    successful_searches = [
        event
        for event in events
        if event.tool_name == "search_files" and event.success
    ]
    seen_searches: set[str] = set()
    repeated_searches = 0
    for event in successful_searches:
        if event.arguments_sha256 in seen_searches:
            repeated_searches += 1
        seen_searches.add(event.arguments_sha256)
    unique_file_reads = len({event.arguments_sha256 for event in successful_reads})
    return {
        "tool_events": len(events),
        "unique_file_reads": unique_file_reads,
        "repeated_file_reads": len(successful_reads) - unique_file_reads,
        "repeated_searches": repeated_searches,
        "empty_searches": sum(event.result_item_count == 0 for event in successful_searches),
        "files_considered": sum(
            event.result_item_count
            for event in events
            if event.success and event.tool_name in {"list_files", "search_files"}
        ),
        "files_read": len(successful_reads),
        "tool_output_bytes": sum(event.result_bytes for event in events),
        "tool_output_proxy_tokens": sum(event.result_proxy_tokens for event in events),
    }


def _arguments_sha256(arguments: Any) -> str:
    try:
        serialized = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        types = sorted(type(value).__qualname__ for value in arguments.values()) if isinstance(arguments, Mapping) else []
        serialized = json.dumps(
            {"argument_type": type(arguments).__qualname__, "value_types": types},
            sort_keys=True,
            separators=(",", ":"),
        )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
