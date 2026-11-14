"""Real local coding-agent adapter using Ollama multi-turn tool calling."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlparse

import httpx2

from .tools import ToolEvent, _arguments_sha256

logger = logging.getLogger(__name__)

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

CODING_TOOL_SCHEMAS = (
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List repository files and directories relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Relative directory path to list (default: '.')",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search for a keyword, substring, or regex in repository files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Text or regex pattern to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional relative path or directory to limit search (default: '.').",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a source file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to read.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-based start line number to read from.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-based end line number to read to.",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a validated search-and-replace edit to an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to modify.",
                    },
                    "target": {
                        "type": "string",
                        "description": "The exact existing text block to be replaced.",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "The new replacement text to insert.",
                    },
                },
                "required": ["path", "target", "replacement"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the task's allowlisted test suite in the isolated workspace.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
)

CODING_AGENT_SYSTEM_PROMPT = (
    "You are a concise software engineering agent fixing a bug in a Python codebase. "
    "Keep internal reasoning very brief (under 3 sentences) before calling tools. "
    "You have tools to list files, search code, read files, apply edits, and run tests. "
    "Follow these steps:\n"
    "1. Locate relevant code using list_files, search_code, or navigation catalogs if present.\n"
    "2. Inspect the source file with read_file.\n"
    "3. Apply your fix using apply_patch with exact target and replacement strings.\n"
    "4. Always verify your change by calling run_tests.\n"
    "5. Once tests pass, briefly summarize the solution and conclude."
)


@dataclass(frozen=True)
class OllamaAgentConfig:
    model: str = "qwen3:4b"
    endpoint: str = "http://127.0.0.1:11434"
    temperature: float = 0.0
    max_tokens: int = 2048
    max_turns: int = 8
    timeout_seconds: float = 60.0
    allow_local_inference: bool = False
    think: bool = False

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        parsed = urlparse(self.endpoint)
        if parsed.scheme != "http":
            raise ValueError(f"Ollama endpoint must use http:// scheme, got: {self.endpoint}")
        hostname = (parsed.hostname or "").lower()
        if hostname not in LOCAL_HOSTS:
            raise ValueError(
                f"Ollama endpoint must be local loopback (127.0.0.1, localhost, ::1), got: {hostname}"
            )
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if type(self.max_turns) is not int or self.max_turns < 1:
            raise ValueError("max_turns must be a positive integer")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")


class CodingToolExecutor:
    """Bounded, directory-confined tool executor for coding agents."""

    def __init__(
        self,
        workspace_root: Path,
        allowlisted_test_command: Sequence[str],
        *,
        task_id: str = "task",
        telemetry: list[ToolEvent] | None = None,
        test_timeout_seconds: float = 20.0,
    ):
        self.workspace_root = workspace_root.resolve(strict=True)
        if not self.workspace_root.is_dir():
            raise ValueError("workspace_root must be a directory")
        if not allowlisted_test_command:
            raise ValueError("allowlisted_test_command must not be empty")
        self.allowlisted_test_command = tuple(str(arg) for arg in allowlisted_test_command)
        self.task_id = task_id
        self.telemetry = telemetry
        self.test_timeout_seconds = test_timeout_seconds
        self._turn_index = 0
        self._event_sequence = 0
        self._modified_files: set[str] = set()

    def set_turn(self, turn_index: int) -> None:
        self._turn_index = turn_index

    @property
    def modified_files(self) -> tuple[str, ...]:
        return tuple(sorted(self._modified_files))

    def _resolve_safe_path(self, rel_path: str) -> Path:
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValueError("path must be a non-empty string")
        # Strip leading slashes to prevent absolute escapes
        clean_rel = rel_path.lstrip("/\\")
        candidate = (self.workspace_root / clean_rel).resolve()
        try:
            candidate.relative_to(self.workspace_root)
        except ValueError as err:
            raise PermissionError(f"Access outside workspace denied: {rel_path}") from err
        if candidate.is_symlink():
            raise PermissionError(f"Symlinks are not permitted: {rel_path}")
        return candidate

    def execute(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        error_type: str | None = None
        result: dict[str, Any]
        try:
            if name == "list_files":
                result = self._list_files(arguments.get("directory", "."))
            elif name == "search_code":
                result = self._search_code(
                    str(arguments.get("query", "")),
                    str(arguments.get("path", ".")),
                )
            elif name == "read_file":
                result = self._read_file(
                    str(arguments.get("path", "")),
                    arguments.get("start_line"),
                    arguments.get("end_line"),
                )
            elif name == "apply_patch":
                result = self._apply_patch(
                    str(arguments.get("path", "")),
                    str(arguments.get("target", "")),
                    str(arguments.get("replacement", "")),
                )
            elif name == "run_tests":
                result = self._run_tests()
            else:
                raise ValueError(f"Unknown tool: {name}")
        except (ValueError, TypeError, FileNotFoundError, PermissionError, OSError) as err:
            error_type = type(err).__name__
            result = {"status": "error", "error": str(err), "error_type": error_type}

        elapsed = time.perf_counter() - started
        if self.telemetry is not None:
            self._record_telemetry(name, arguments, result, elapsed, error_type)
        return result

    def _list_files(self, directory: str) -> dict[str, Any]:
        target_dir = self._resolve_safe_path(directory)
        if not target_dir.is_dir():
            raise ValueError(f"Not a directory: {directory}")
        entries = []
        for root, dirs, files in os.walk(target_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
            for f in files:
                if f.startswith(".") or f.endswith((".pyc", ".pyo")):
                    continue
                file_path = Path(root) / f
                if not file_path.is_symlink():
                    rel = file_path.relative_to(self.workspace_root).as_posix()
                    entries.append(rel)
        return {"directory": directory, "files": sorted(entries)}

    def _search_code(self, query: str, path: str) -> dict[str, Any]:
        if not query:
            raise ValueError("query must be a non-empty string")
        target = self._resolve_safe_path(path)
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        matches: list[dict[str, Any]] = []

        files_to_search: list[Path] = []
        if target.is_file():
            files_to_search.append(target)
        elif target.is_dir():
            for root, dirs, files in os.walk(target):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
                for f in files:
                    if f.endswith((".py", ".md", ".rst", ".txt", ".json", ".toml", ".yaml")):
                        files_to_search.append(Path(root) / f)

        for fpath in sorted(files_to_search):
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError as err:
                logger.debug("Skipping unreadable file %s: %s", fpath, err)
                continue
            rel = fpath.relative_to(self.workspace_root).as_posix()
            for line_no, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(
                        {
                            "path": rel,
                            "line_number": line_no,
                            "line": line.strip()[:200],
                        }
                    )
                if len(matches) >= 50:
                    break
            if len(matches) >= 50:
                break
        return {"query": query, "match_count": len(matches), "matches": matches}

    def _read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        target = self._resolve_safe_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        content = target.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        start = 1 if start_line is None else max(1, int(start_line))
        end = total_lines if end_line is None else min(total_lines, int(end_line))
        if start > end:
            sliced_content = ""
        else:
            sliced_content = "".join(lines[start - 1 : end])

        return {
            "path": path,
            "total_lines": total_lines,
            "start_line": start,
            "end_line": end,
            "content": sliced_content,
        }

    def _apply_patch(self, path: str, target: str, replacement: str) -> dict[str, Any]:
        if not target:
            raise ValueError("target string cannot be empty")
        file_path = self._resolve_safe_path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        content = file_path.read_text(encoding="utf-8")
        occurrences = content.count(target)
        if occurrences == 0:
            raise ValueError(
                f"Target block not found in {path}. Please check surrounding whitespace/context."
            )
        if occurrences > 1:
            raise ValueError(
                f"Target block occurs {occurrences} times in {path}. "
                "Provide more surrounding context to make replacement unambiguous."
            )

        new_content = content.replace(target, replacement, 1)
        file_path.write_text(new_content, encoding="utf-8")
        rel_posix = file_path.relative_to(self.workspace_root).as_posix()
        self._modified_files.add(rel_posix)

        return {
            "status": "success",
            "path": rel_posix,
            "replaced_bytes": len(target.encode("utf-8")),
            "new_bytes": len(replacement.encode("utf-8")),
        }

    def _run_tests(self) -> dict[str, Any]:
        # Disallow arbitrary shell execution; only execute the allowlisted command
        env = {
            "PYTHONPATH": str(self.workspace_root),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                list(self.allowlisted_test_command),
                check=False,
                cwd=str(self.workspace_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.test_timeout_seconds,
            )
            stdout = proc.stdout[:4096]
            stderr = proc.stderr[:4096]
            passed = proc.returncode == 0
            return {
                "status": "passed" if passed else "failed",
                "exit_code": proc.returncode,
                "passed": passed,
                "stdout": stdout,
                "stderr": stderr,
            }
        except subprocess.TimeoutExpired:
            return {
                "status": "failed",
                "exit_code": -1,
                "passed": False,
                "error": f"Test command timed out after {self.test_timeout_seconds}s",
            }
        except (OSError, RuntimeError) as err:
            return {
                "status": "failed",
                "exit_code": -1,
                "passed": False,
                "error": str(err),
            }

    def _record_telemetry(
        self,
        name: str,
        arguments: Mapping[str, Any],
        output: dict[str, Any],
        elapsed_seconds: float,
        error_type: str | None,
    ) -> None:
        self._event_sequence += 1
        arguments_sha256 = _arguments_sha256(arguments)
        serialized = json.dumps(output, sort_keys=True)
        result_bytes = len(serialized.encode("utf-8"))
        files = output.get("files")
        result_item_count = len(files) if isinstance(files, list) else 0

        self.telemetry.append(
            ToolEvent(
                event_id=f"coding:{self.task_id}:{self._turn_index}:{self._event_sequence}",
                task_id=self.task_id,
                turn_index=self._turn_index,
                environment_id="coding_workspace",
                tool_name=name,
                arguments_sha256=arguments_sha256,
                result_bytes=result_bytes,
                result_proxy_tokens=len(serialized.split()),
                result_item_count=result_item_count,
                duration_ms=round(elapsed_seconds * 1000, 4),
                success=error_type is None and output.get("status") != "error",
                error_type=error_type or output.get("error_type"),
            )
        )


@dataclass(frozen=True)
class CodingAgentRun:
    task_id: str
    condition: str
    success: bool
    turns: int
    tool_calls: int
    failed_tool_calls: int
    modified_files: tuple[str, ...]
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    model_duration_ms: float
    wall_clock_ms: float
    tool_time_ms: float
    tool_events: tuple[ToolEvent, ...]
    failure_reason: str | None = None
    task_output: str | None = None


class OllamaTargetAgent:
    """Target coding agent using local Ollama model with bounded multi-turn tool calling."""

    def __init__(
        self,
        config: OllamaAgentConfig,
        *,
        http_client: httpx2.Client | None = None,
    ):
        if not config.allow_local_inference and http_client is None:
            raise PermissionError(
                "Local inference requires explicit authorization via allow_local_inference=True"
            )
        self.config = config
        self._owns_client = http_client is None
        self.client = http_client or httpx2.Client(
            base_url=config.endpoint,
            timeout=config.timeout_seconds,
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self.close()

    def run_task(
        self,
        *,
        task_id: str,
        issue_description: str,
        test_command: Sequence[str],
        workspace: Path,
        condition: str = "baseline",
        deadline: float | None = None,
    ) -> CodingAgentRun:
        start_wall = time.perf_counter()
        tool_events: list[ToolEvent] = []
        executor = CodingToolExecutor(
            workspace,
            test_command,
            task_id=task_id,
            telemetry=tool_events,
        )

        user_prompt = (
            f"Bug Report for Task {task_id}:\n"
            f"{issue_description}\n\n"
            f"Failing Test Command:\n{' '.join(test_command)}\n\n"
            "Please inspect the codebase, fix the bug by applying a patch, and verify by running tests."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": CODING_AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        total_input_tokens = 0
        total_cached_tokens = 0
        total_output_tokens = 0
        total_model_duration_ms = 0.0
        total_tool_calls = 0
        failed_tool_calls = 0
        turn = 0
        concluded = False
        failure_reason: str | None = None

        while turn < self.config.max_turns and not concluded:
            turn += 1
            executor.set_turn(turn)

            if deadline is not None and time.perf_counter() >= deadline:
                failure_reason = "deadline_exceeded"
                break

            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "tools": list(CODING_TOOL_SCHEMAS),
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
            }
            if self.config.think is not None:
                payload["think"] = self.config.think

            call_start = time.perf_counter()
            try:
                resp = self.client.post("/api/chat", json=payload)
                if resp.status_code != 200:
                    failure_reason = f"ollama_http_{resp.status_code}"
                    break
                data = resp.json()
            except (httpx2.HTTPError, OSError, ValueError) as err:
                failure_reason = f"ollama_request_failed:{type(err).__name__}"
                break

            # Parse provider telemetry
            prompt_eval = data.get("prompt_eval_count")
            cached_eval = data.get("prompt_eval_cached_count")
            eval_count = data.get("eval_count")
            total_dur = data.get("total_duration")

            if isinstance(prompt_eval, int) and prompt_eval >= 0:
                total_input_tokens += prompt_eval
            if isinstance(cached_eval, int) and cached_eval >= 0:
                total_cached_tokens += cached_eval
            if isinstance(eval_count, int) and eval_count >= 0:
                total_output_tokens += eval_count
            if isinstance(total_dur, (int, float)) and total_dur >= 0:
                total_model_duration_ms += float(total_dur) / 1_000_000.0
            else:
                total_model_duration_ms += (time.perf_counter() - call_start) * 1000.0

            msg = data.get("message", {})
            tool_calls = msg.get("tool_calls") or []

            # Append assistant message to history
            assistant_record: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content", ""),
            }
            if tool_calls:
                assistant_record["tool_calls"] = tool_calls
            messages.append(assistant_record)

            if not tool_calls:
                # No tool calls made; if tests already passed earlier, agent is done
                # Otherwise, if agent concluded without passing tests, stop
                break

            for tc in tool_calls:
                total_tool_calls += 1
                func = tc.get("function", {})
                name = func.get("name", "")
                args = func.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}

                tool_result = executor.execute(name, args)
                if tool_result.get("status") == "error" or tool_result.get("status") == "failed":
                    failed_tool_calls += 1

                # If run_tests passed, agent can finish
                if name == "run_tests" and tool_result.get("status") == "passed":
                    concluded = True

                messages.append(
                    {
                        "role": "tool",
                        "content": json.dumps(tool_result),
                    }
                )

        # Independent verification / grading outside the agent's turn loop
        env = {
            "PYTHONPATH": str(workspace),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            grade_proc = subprocess.run(
                list(test_command),
                check=False,
                cwd=str(workspace),
                env=env,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            success = grade_proc.returncode == 0
            task_output = (grade_proc.stdout + "\n" + grade_proc.stderr).strip()
        except (subprocess.TimeoutExpired, OSError) as err:
            success = False
            task_output = f"Grading failed: {err}"

        wall_clock_ms = (time.perf_counter() - start_wall) * 1000.0
        tool_time_ms = sum(event.duration_ms for event in tool_events)

        return CodingAgentRun(
            task_id=task_id,
            condition=condition,
            success=success,
            turns=turn,
            tool_calls=total_tool_calls,
            failed_tool_calls=failed_tool_calls,
            modified_files=executor.modified_files,
            input_tokens=total_input_tokens,
            cached_tokens=total_cached_tokens,
            output_tokens=total_output_tokens,
            model_duration_ms=round(total_model_duration_ms, 2),
            wall_clock_ms=round(wall_clock_ms, 2),
            tool_time_ms=round(tool_time_ms, 2),
            tool_events=tuple(tool_events),
            failure_reason=failure_reason if not success else None,
            task_output=task_output[:1000],
        )
