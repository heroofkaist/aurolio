"""Tool-call reliability for existing agents (Stage 11B).

Small local models often fail on the tool interface rather than on the task: a
misspelled tool name, ``file_path`` instead of ``path``, a line number sent as a
string, a path relative to the wrong directory, or the same search repeated until
the turn limit. This module repairs the unambiguous cases, turns the rest into
typed errors with an actionable hint, and stops identical calls whose result
cannot have changed.

Every repair is deterministic and recorded. Nothing is guessed when more than one
interpretation exists: an ambiguous path is reported with its candidates instead
of being chosen. The module has no dependencies outside the standard library and
does not execute tools itself; the caller's executor still owns execution.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any

RELIABILITY_VERSION = "stage11b-reliability-v1"


class ToolErrorCategory(str, Enum):
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    MISSING_ARGUMENT = "MISSING_ARGUMENT"
    UNEXPECTED_ARGUMENT = "UNEXPECTED_ARGUMENT"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    PATH_NOT_FOUND = "PATH_NOT_FOUND"
    PATH_AMBIGUOUS = "PATH_AMBIGUOUS"
    NOT_A_DIRECTORY = "NOT_A_DIRECTORY"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    STALE_FILE = "STALE_FILE"
    INVALID_RANGE = "INVALID_RANGE"
    PATCH_TARGET_NOT_FOUND = "PATCH_TARGET_NOT_FOUND"
    PATCH_TARGET_AMBIGUOUS = "PATCH_TARGET_AMBIGUOUS"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    EDIT_SYNTAX_ERROR = "EDIT_SYNTAX_ERROR"
    NO_OP_EDIT = "NO_OP_EDIT"
    OTHER = "OTHER"


@dataclass(frozen=True)
class ToolSpec:
    """Argument contract of one tool.

    ``read_only`` tools may have unknown arguments dropped and paths resolved by
    file name. Tools that modify state never have arguments dropped, and their
    paths are only resolved by an unambiguous directory suffix.
    """

    name: str
    required: tuple[str, ...] = ()
    allowed: Mapping[str, type] = field(default_factory=dict)
    read_only: bool = True
    path_arguments: Mapping[str, str] = field(default_factory=dict)  # argument -> "file" | "dir" | "any"
    changes_workspace: bool = False


@dataclass(frozen=True)
class Repair:
    kind: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "detail": self.detail}


@dataclass(frozen=True)
class ToolError:
    category: ToolErrorCategory
    message: str
    hint: str
    candidates: tuple[str, ...] = ()

    def to_result(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "status": "error",
            "error": self.message,
            "error_type": "ToolCallError",
            "error_category": self.category.value,
            "hint": self.hint,
        }
        if self.candidates:
            result["candidates"] = list(self.candidates)
        return result


@dataclass(frozen=True)
class PreparedCall:
    name: str
    arguments: dict[str, Any]
    repairs: tuple[Repair, ...] = ()
    error: ToolError | None = None
    cached_result: dict[str, Any] | None = None

    @property
    def executable(self) -> bool:
        return self.error is None and self.cached_result is None


# ---------------------------------------------------------------------------
# Name and argument normalization
# ---------------------------------------------------------------------------

TOOL_NAME_ALIASES: dict[str, str] = {
    "read": "read_file", "cat": "read_file", "open": "read_file", "open_file": "read_file",
    "view": "read_file", "view_file": "read_file", "get_file": "read_file", "show_file": "read_file",
    "read_files": "read_file", "file_read": "read_file",
    "ls": "list_files", "list": "list_files", "list_dir": "list_files", "list_directory": "list_files",
    "list_file": "list_files", "listdir": "list_files", "dir": "list_files",
    "grep": "search_code", "search": "search_code", "find": "search_code", "search_files": "search_code",
    "code_search": "search_code", "grep_code": "search_code", "find_code": "search_code",
    "test": "run_tests", "tests": "run_tests", "run_test": "run_tests", "pytest": "run_tests",
    "run_pytest": "run_tests",
}

ARGUMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "path": ("file_path", "filepath", "file", "filename", "file_name", "path_to_file", "fname"),
    "directory": ("dir", "folder", "dir_path", "directory_path", "path"),
    "query": ("pattern", "search", "search_term", "term", "text", "keyword", "q", "regex", "string"),
    "start_line": ("start", "line_start", "from_line", "begin_line", "first_line", "startline"),
    "end_line": ("end", "line_end", "to_line", "stop_line", "last_line", "endline"),
    "replacement": ("new_code", "new_text", "new_content", "replacement_text", "new_string", "new"),
    "target": ("old_code", "old_text", "original", "old_string", "search_text", "old"),
}

_INT_PATTERN = re.compile(r"^\s*[+-]?\d+\s*$")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def canonical_tool_name(name: str, known: Iterable[str]) -> str | None:
    """Return the known tool a model most plausibly meant, or ``None``."""
    known_set = set(known)
    if name in known_set:
        return name
    cleaned = name.strip().split(".")[-1]
    cleaned = _CAMEL_BOUNDARY.sub("_", cleaned).lower().replace("-", "_").replace(" ", "_")
    if cleaned in known_set:
        return cleaned
    alias = TOOL_NAME_ALIASES.get(cleaned)
    if alias in known_set:
        return alias
    return None


def _coerce(value: Any, expected: type) -> tuple[Any, bool]:
    """Coerce an argument to the expected type when the meaning is unambiguous."""
    if expected is int:
        if type(value) is int:
            return value, True
        if isinstance(value, float) and value.is_integer():
            return int(value), True
        if isinstance(value, str) and _INT_PATTERN.match(value):
            return int(value), True
        return value, False
    if expected is bool:
        if isinstance(value, bool):
            return value, True
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return value.strip().lower() == "true", True
        return value, False
    if expected is str:
        return value, isinstance(value, str)
    return value, isinstance(value, expected)


def normalize_tool_call(
    name: str,
    arguments: Any,
    specs: Mapping[str, ToolSpec],
) -> PreparedCall:
    """Repair the tool name and argument shape without touching the workspace."""
    repairs: list[Repair] = []
    resolved = canonical_tool_name(name, specs) if isinstance(name, str) else None
    if resolved is None:
        return PreparedCall(
            name=str(name),
            arguments={},
            error=ToolError(
                ToolErrorCategory.UNKNOWN_TOOL,
                f"Unknown tool: {name!r}.",
                "Call one of the available tools: " + ", ".join(sorted(specs)) + ".",
            ),
        )
    if resolved != name:
        repairs.append(Repair("tool_name", f"{name} -> {resolved}"))
    spec = specs[resolved]

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            arguments = None
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, Mapping):
        return PreparedCall(
            name=resolved,
            arguments={},
            repairs=tuple(repairs),
            error=ToolError(
                ToolErrorCategory.INVALID_ARGUMENT,
                f"Arguments for {resolved} must be a JSON object.",
                _usage(spec),
            ),
        )

    args: dict[str, Any] = {}
    for key, value in arguments.items():
        key_str = str(key)
        if key_str in spec.allowed:
            args[key_str] = value
    for key, value in arguments.items():
        key_str = str(key)
        if key_str in spec.allowed:
            continue
        target = _alias_target(key_str, spec)
        if target is not None and target not in args:
            args[target] = value
            repairs.append(Repair("argument_name", f"{key_str} -> {target}"))
        elif spec.read_only:
            repairs.append(Repair("dropped_argument", key_str))
        else:
            return PreparedCall(
                name=resolved,
                arguments=dict(arguments),
                repairs=tuple(repairs),
                error=ToolError(
                    ToolErrorCategory.UNEXPECTED_ARGUMENT,
                    f"{resolved} does not accept argument {key_str!r}.",
                    _usage(spec),
                ),
            )

    for key, value in list(args.items()):
        expected = spec.allowed[key]
        coerced, ok = _coerce(value, expected)
        if not ok:
            return PreparedCall(
                name=resolved,
                arguments=args,
                repairs=tuple(repairs),
                error=ToolError(
                    ToolErrorCategory.INVALID_ARGUMENT,
                    f"Argument {key!r} of {resolved} must be {expected.__name__}, got {type(value).__name__}.",
                    _usage(spec),
                ),
            )
        if type(coerced) is not type(value) or coerced != value:
            repairs.append(Repair("argument_type", f"{key}: {type(value).__name__} -> {expected.__name__}"))
        args[key] = coerced

    missing = [req for req in spec.required if req not in args]
    if missing:
        return PreparedCall(
            name=resolved,
            arguments=args,
            repairs=tuple(repairs),
            error=ToolError(
                ToolErrorCategory.MISSING_ARGUMENT,
                f"{resolved} is missing required argument(s): {', '.join(missing)}.",
                _usage(spec),
            ),
        )
    return PreparedCall(name=resolved, arguments=args, repairs=tuple(repairs))


def _alias_target(key: str, spec: ToolSpec) -> str | None:
    lowered = key.lower()
    if lowered in spec.allowed:
        return lowered
    for target, aliases in ARGUMENT_ALIASES.items():
        if target in spec.allowed and lowered in aliases:
            return target
    return None


def _usage(spec: ToolSpec) -> str:
    if not spec.allowed:
        return f"Call {spec.name} with no arguments."
    parts = []
    for key, typ in spec.allowed.items():
        marker = "" if key in spec.required else "?"
        parts.append(f"{key}{marker}: {typ.__name__}")
    return f"Use {spec.name}({', '.join(parts)}). Arguments marked ? are optional."


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PathResolution:
    status: str  # "exact" | "repaired" | "ambiguous" | "missing"
    path: str
    candidates: tuple[str, ...] = ()


class PathResolver:
    """Resolve model-supplied paths against the files that actually exist.

    Only regular, non-hidden files inside ``root`` are considered, so a repaired
    path can never point outside the workspace or through a symlink.
    """

    def __init__(self, root: Path, *, max_files: int = 20_000) -> None:
        self.root = root.resolve(strict=True)
        self.max_files = max_files
        self._files: tuple[str, ...] | None = None
        self._dirs: frozenset[str] | None = None

    def invalidate(self) -> None:
        self._files = None
        self._dirs = None

    def _index(self) -> tuple[tuple[str, ...], frozenset[str]]:
        if self._files is None or self._dirs is None:
            files: list[str] = []
            dirs: set[str] = {"."}
            for current, subdirs, names in os.walk(self.root):
                subdirs[:] = sorted(
                    d for d in subdirs
                    if not d.startswith(".") and d != "__pycache__" and not (Path(current) / d).is_symlink()
                )
                rel_dir = Path(current).relative_to(self.root).as_posix()
                if rel_dir != ".":
                    dirs.add(rel_dir)
                for filename in sorted(names):
                    if filename.startswith(".") or filename.endswith((".pyc", ".pyo")):
                        continue
                    full = Path(current) / filename
                    if full.is_symlink():
                        continue
                    files.append(full.relative_to(self.root).as_posix())
                    if len(files) >= self.max_files:
                        break
                if len(files) >= self.max_files:
                    break
            self._files = tuple(files)
            self._dirs = frozenset(dirs)
        return self._files, self._dirs

    @staticmethod
    def clean(raw: str, root_name: str = "") -> str:
        text = raw.strip().strip("`'\"").replace("\\", "/")
        text = re.sub(r"/{2,}", "/", text)
        while text.startswith("./"):
            text = text[2:]
        text = text.lstrip("/")
        if root_name and (text == root_name or text.startswith(root_name + "/")):
            text = text[len(root_name):].lstrip("/")
        text = text.rstrip("/")
        return text or "."

    def resolve(self, raw: str, *, kind: str = "file", allow_basename: bool = True) -> PathResolution:
        files, dirs = self._index()
        file_set = set(files)
        cleaned = self.clean(raw, self.root.name)
        pool: Iterable[str]
        if kind == "dir":
            pool = dirs
        elif kind == "file":
            pool = file_set
        else:
            pool = file_set | dirs
        pool_set = set(pool)

        if raw in pool_set:
            return PathResolution("exact", raw)
        if cleaned in pool_set:
            return PathResolution("repaired", cleaned)
        for prefix in ("a/", "b/"):
            if cleaned.startswith(prefix) and cleaned[len(prefix):] in pool_set:
                return PathResolution("repaired", cleaned[len(prefix):])

        suffix_matches = sorted(p for p in pool_set if p.endswith("/" + cleaned))
        if "/" not in cleaned and not allow_basename and suffix_matches:
            # A bare file name is not specific enough to pick a file to modify.
            return PathResolution("ambiguous", cleaned, tuple(suffix_matches[:8]))
        if len(suffix_matches) == 1:
            return PathResolution("repaired", suffix_matches[0])
        if len(suffix_matches) > 1:
            return PathResolution("ambiguous", cleaned, tuple(suffix_matches[:8]))

        name = PurePosixPath(cleaned).name
        name_matches = sorted(p for p in pool_set if PurePosixPath(p).name == name)
        if allow_basename and len(name_matches) == 1:
            return PathResolution("repaired", name_matches[0])
        if len(name_matches) >= 1:
            return PathResolution("ambiguous", cleaned, tuple(name_matches[:8]))

        names = {PurePosixPath(p).name: p for p in pool_set}
        close = difflib.get_close_matches(name, list(names), n=5, cutoff=0.6)
        close_paths = tuple(sorted(names[c] for c in close))
        if not close_paths:
            close_paths = tuple(difflib.get_close_matches(cleaned, sorted(pool_set), n=5, cutoff=0.5))
        return PathResolution("missing", cleaned, close_paths)


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------

_CATEGORY_PATTERNS: tuple[tuple[re.Pattern[str], ToolErrorCategory], ...] = (
    (re.compile(r"would break the syntax", re.IGNORECASE), ToolErrorCategory.EDIT_SYNTAX_ERROR),
    (re.compile(r"changes nothing", re.IGNORECASE), ToolErrorCategory.NO_OP_EDIT),
    (re.compile(r"unknown tool", re.IGNORECASE), ToolErrorCategory.UNKNOWN_TOOL),
    (re.compile(r"stale|hash mismatch|re-read|fresh read", re.IGNORECASE), ToolErrorCategory.STALE_FILE),
    (re.compile(r"target (block|lines?) (does not match|not found)", re.IGNORECASE), ToolErrorCategory.PATCH_TARGET_NOT_FOUND),
    (re.compile(r"occurs \d+ times|match \d+ distinct", re.IGNORECASE), ToolErrorCategory.PATCH_TARGET_AMBIGUOUS),
    (re.compile(r"exceeds total file lines|start_line|end_line|range", re.IGNORECASE), ToolErrorCategory.INVALID_RANGE),
    (re.compile(r"file not found|no such file", re.IGNORECASE), ToolErrorCategory.PATH_NOT_FOUND),
    (re.compile(r"not a directory", re.IGNORECASE), ToolErrorCategory.NOT_A_DIRECTORY),
    (re.compile(r"denied|forbidden|not permitted|integrity violation", re.IGNORECASE), ToolErrorCategory.PERMISSION_DENIED),
    (re.compile(r"cannot run tests|precondition|preceding editing", re.IGNORECASE), ToolErrorCategory.PRECONDITION_FAILED),
    (re.compile(r"must be|invalid|empty", re.IGNORECASE), ToolErrorCategory.INVALID_ARGUMENT),
)

_STRUCTURED_CATEGORY_MAP: dict[str, ToolErrorCategory] = {
    "PATH_NOT_FOUND": ToolErrorCategory.PATH_NOT_FOUND,
    "PERMISSION_DENIED": ToolErrorCategory.PERMISSION_DENIED,
    "INVALID_ARGUMENTS": ToolErrorCategory.INVALID_ARGUMENT,
    "STALE_FILE_REF": ToolErrorCategory.STALE_FILE,
    "STALE_HASH": ToolErrorCategory.STALE_FILE,
    "HASH_MISMATCH": ToolErrorCategory.STALE_FILE,
    "INVALID_RANGE": ToolErrorCategory.INVALID_RANGE,
    "RANGE_INVALID": ToolErrorCategory.INVALID_RANGE,
}

_CATEGORY_HINTS: dict[ToolErrorCategory, str] = {
    ToolErrorCategory.PATH_NOT_FOUND: "Call list_files or search_code to find the correct path, then retry with that exact path.",
    ToolErrorCategory.PATH_AMBIGUOUS: "Several files match. Retry with one of the candidate paths exactly as listed.",
    ToolErrorCategory.NOT_A_DIRECTORY: "Pass a directory to list_files, or use read_file for a file.",
    ToolErrorCategory.PERMISSION_DENIED: "This path cannot be changed. Edit source files only; never edit tests.",
    ToolErrorCategory.STALE_FILE: "The file changed since you read it. Call read_file again and use the new reference.",
    ToolErrorCategory.INVALID_RANGE: "Call read_file to check the line numbers, then retry with a range inside the file.",
    ToolErrorCategory.PATCH_TARGET_NOT_FOUND: "Call read_file on the exact lines and copy the target text with its indentation, or pass start_line and end_line.",
    ToolErrorCategory.PATCH_TARGET_AMBIGUOUS: "Include more surrounding lines in the target, or pass start_line and end_line.",
    ToolErrorCategory.PRECONDITION_FAILED: "Apply a successful edit before running the tests.",
    ToolErrorCategory.EDIT_SYNTAX_ERROR: "Rewrite the replacement so every line keeps its full indentation, then retry.",
    ToolErrorCategory.NO_OP_EDIT: "Re-read the file and put the corrected code in the replacement.",
    ToolErrorCategory.INVALID_ARGUMENT: "Check the argument names and types and retry.",
    ToolErrorCategory.UNKNOWN_TOOL: "Use one of the tools listed in the instructions.",
    ToolErrorCategory.OTHER: "Try a different action.",
}


def classify_tool_error(result: Mapping[str, Any]) -> ToolErrorCategory:
    """Map an executor error result onto a stable category."""
    existing = result.get("error_category")
    if isinstance(existing, str) and existing in ToolErrorCategory.__members__:
        return ToolErrorCategory(existing)
    structured = result.get("failure_category") or result.get("category")
    if isinstance(structured, str) and structured in _STRUCTURED_CATEGORY_MAP:
        return _STRUCTURED_CATEGORY_MAP[structured]
    if result.get("error_type") == "FileNotFoundError":
        return ToolErrorCategory.PATH_NOT_FOUND
    if result.get("error_type") == "PermissionError":
        return ToolErrorCategory.PERMISSION_DENIED
    message = str(result.get("error", ""))
    for pattern, category in _CATEGORY_PATTERNS:
        if pattern.search(message):
            return category
    return ToolErrorCategory.OTHER


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------

def _call_key(name: str, arguments: Mapping[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class ReliabilityStats:
    repaired_calls: int = 0
    repairs: Counter[str] = field(default_factory=Counter)
    errors: Counter[str] = field(default_factory=Counter)
    rejected_calls: int = 0
    blocked_repeats: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": RELIABILITY_VERSION,
            "repaired_calls": self.repaired_calls,
            "repairs": dict(sorted(self.repairs.items())),
            "errors": dict(sorted(self.errors.items())),
            "rejected_calls": self.rejected_calls,
            "blocked_repeats": self.blocked_repeats,
        }


class ToolCallGuard:
    """Prepare tool calls before execution and explain failures after it.

    Use ``prepare`` on each call. If ``PreparedCall.executable`` is true, run the
    tool with ``prepared.name`` and ``prepared.arguments`` and pass the result to
    ``review``. Otherwise return ``prepared.error.to_result()`` or
    ``prepared.cached_result`` to the model without executing anything.
    """

    def __init__(
        self,
        specs: Mapping[str, ToolSpec],
        *,
        workspace_root: Path | None = None,
        max_identical_calls: int = 1,
    ) -> None:
        if max_identical_calls < 1:
            raise ValueError("max_identical_calls must be at least 1")
        self.specs = dict(specs)
        self.resolver = PathResolver(workspace_root) if workspace_root is not None else None
        self.max_identical_calls = max_identical_calls
        self.stats = ReliabilityStats()
        self._seen: dict[str, tuple[int, Any]] = {}
        self._workspace_version = 0

    def prepare(self, name: str, arguments: Any, *, turn: int | None = None) -> PreparedCall:
        prepared = normalize_tool_call(name, arguments, self.specs)
        if prepared.error is None and self.resolver is not None:
            prepared = self._resolve_paths(prepared)
        if prepared.error is not None:
            self.stats.rejected_calls += 1
            self.stats.errors[prepared.error.category.value] += 1
            return prepared
        if prepared.repairs:
            self.stats.repaired_calls += 1
            for repair in prepared.repairs:
                self.stats.repairs[repair.kind] += 1

        key = _call_key(prepared.name, prepared.arguments)
        count, first_turn = self._seen.get(key, (0, turn))
        if count >= self.max_identical_calls:
            self.stats.blocked_repeats += 1
            where = f" at turn {first_turn}" if first_turn is not None else ""
            return PreparedCall(
                name=prepared.name,
                arguments=prepared.arguments,
                repairs=prepared.repairs,
                cached_result={
                    "status": "skipped",
                    "repeated_call": True,
                    "note": (
                        f"You already called {prepared.name} with these arguments{where} and nothing in the "
                        "workspace has changed, so the result is the same as before. Use that result, or "
                        "take a different action."
                    ),
                },
            )
        self._seen[key] = (count + 1, first_turn)
        return prepared

    def review(self, prepared: PreparedCall, result: Mapping[str, Any]) -> dict[str, Any]:
        reviewed = dict(result)
        if prepared.repairs:
            reviewed["repaired_call"] = {
                "tool": prepared.name,
                "arguments": {k: v for k, v in prepared.arguments.items() if k in ("path", "directory", "start_line", "end_line", "query")},
                "repairs": [r.to_dict() for r in prepared.repairs],
            }
        status = reviewed.get("status")
        if status == "error":
            category = classify_tool_error(reviewed)
            reviewed["error_category"] = category.value
            reviewed.setdefault("hint", _CATEGORY_HINTS[category])
            self.stats.errors[category.value] += 1
            # A failed call may succeed after the agent changes something; let it retry.
            self._seen.pop(_call_key(prepared.name, prepared.arguments), None)
        spec = self.specs.get(prepared.name)
        if spec is not None and spec.changes_workspace and status not in ("error",):
            self._workspace_changed()
        return reviewed

    def _workspace_changed(self) -> None:
        self._workspace_version += 1
        self._seen.clear()
        if self.resolver is not None:
            self.resolver.invalidate()

    def _resolve_paths(self, prepared: PreparedCall) -> PreparedCall:
        assert self.resolver is not None
        spec = self.specs[prepared.name]
        args = dict(prepared.arguments)
        repairs = list(prepared.repairs)
        for arg_name, kind in spec.path_arguments.items():
            raw = args.get(arg_name)
            if not isinstance(raw, str) or not raw.strip():
                continue
            resolution = self.resolver.resolve(raw, kind=kind, allow_basename=spec.read_only)
            if resolution.status == "exact":
                continue
            if resolution.status == "repaired":
                args[arg_name] = resolution.path
                repairs.append(Repair("path", f"{raw} -> {resolution.path}"))
                continue
            if resolution.status == "ambiguous":
                noun = "directory" if kind == "dir" else "file"
                message = (
                    f"Path {raw!r} matches more than one {noun}."
                    if len(resolution.candidates) > 1
                    else f"Path {raw!r} is not specific enough to modify a {noun}; use its full path."
                )
                error = ToolError(
                    ToolErrorCategory.PATH_AMBIGUOUS,
                    message,
                    "Retry with one of the candidate paths exactly as listed.",
                    resolution.candidates,
                )
            else:
                hint = _CATEGORY_HINTS[ToolErrorCategory.PATH_NOT_FOUND]
                if resolution.candidates:
                    hint = "Did you mean one of the candidate paths? Retry with the exact path."
                error = ToolError(
                    ToolErrorCategory.PATH_NOT_FOUND,
                    f"{'Directory' if kind == 'dir' else 'File'} not found: {raw}",
                    hint,
                    resolution.candidates,
                )
            return PreparedCall(prepared.name, args, tuple(repairs), error=error)
        return PreparedCall(prepared.name, args, tuple(repairs))


def coding_tool_specs(names: Iterable[str] | None = None) -> dict[str, ToolSpec]:
    """Specs for the coding-agent tools used in Aurolio's benchmark harness."""
    specs = {
        "list_files": ToolSpec(
            "list_files", (), {"directory": str}, path_arguments={"directory": "dir"},
        ),
        "search_code": ToolSpec(
            "search_code", ("query",), {"query": str, "path": str}, path_arguments={"path": "any"},
        ),
        "read_file": ToolSpec(
            "read_file", ("path",),
            {"path": str, "start_line": int, "end_line": int, "structured": bool},
            path_arguments={"path": "file"},
        ),
        "replace_lines": ToolSpec(
            "replace_lines", ("path", "start_line", "end_line", "replacement", "expected_file_sha256"),
            {"path": str, "start_line": int, "end_line": int, "replacement": str, "expected_file_sha256": str},
            read_only=False, path_arguments={"path": "file"}, changes_workspace=True,
        ),
        "replace_lines_v2": ToolSpec(
            "replace_lines_v2", ("path", "start_line", "end_line", "replacement", "file_ref"),
            {"path": str, "start_line": int, "end_line": int, "replacement": str, "file_ref": str},
            read_only=False, path_arguments={"path": "file"}, changes_workspace=True,
        ),
        "apply_patch": ToolSpec(
            "apply_patch", ("path", "target", "replacement"),
            {"path": str, "target": str, "replacement": str, "start_line": int, "end_line": int,
             "expected_file_hash": str},
            read_only=False, path_arguments={"path": "file"}, changes_workspace=True,
        ),
        "run_tests": ToolSpec("run_tests", (), {}),
    }
    if names is None:
        return specs
    wanted = set(names)
    return {k: v for k, v in specs.items() if k in wanted}
