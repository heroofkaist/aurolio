"""Local, corpus-bounded tools for the Messages API agent."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .core import Environment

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


class ToolExecutionError(ValueError):
    """A rejected local tool call with no access outside the environment."""


class EnvironmentToolExecutor:
    def __init__(self, environment: Environment, *, hide_expected_answers: bool = False):
        self._environment = environment
        self._docs = {path.name: path for path in environment.docs}
        self._corpus = environment.corpus.resolve()
        self._hide_expected_answers = hide_expected_answers

    def execute(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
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

    @staticmethod
    def _require_keys(arguments: Mapping[str, Any], expected: set[str]) -> None:
        if set(arguments) != expected:
            raise ToolExecutionError("tool arguments do not match the schema")

    def _known_filename(self, path: Path) -> str:
        resolved = path.resolve()
        if resolved.parent != self._corpus or resolved.name not in self._docs:
            raise ToolExecutionError("search returned a file outside the environment")
        return resolved.name
