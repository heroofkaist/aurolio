"""Structured feedback from failing tests (Stage 11B).

Raw test output is long, repeats absolute workspace paths, and often points only
at the test file: an ``AssertionError: ValueError not raised`` traceback says
nothing about which source function should have raised. This module turns
unittest or pytest output into a short structure the agent can act on:

* the failing test, its error, and its location relative to the workspace;
* the source of the failing test function, which shows the exact call and
  expectation;
* the names the test imports from the project, with the file that defines each;
* the deepest traceback frame outside the tests, when there is one;
* a next step that reminds the agent to re-read files it has already edited.

Everything is derived from the test output and from files inside the workspace
that the agent may already read. Nothing is taken from a hidden grader.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

FEEDBACK_VERSION = "stage11b-test-feedback-v1"

_UNITTEST_HEADER = re.compile(r"^(FAIL|ERROR): (\S+) \(([\w.]+)\)", re.MULTILINE)
_PYTEST_FAILED = re.compile(r"^(FAILED|ERROR) (\S+?)::(\S+)(?: - (.*))?$", re.MULTILINE)
_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in (\S+))?\n(?:\s*(.+))?', re.MULTILINE)
_EXCEPTION_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)?): ?(.*)$")


@dataclass
class Frame:
    path: str
    line: int
    function: str
    code: str = ""

    def describe(self) -> str:
        text = f"{self.path}:{self.line} in {self.function}"
        return f"{text}: {self.code}" if self.code else text


@dataclass
class TestFailure:
    test: str
    kind: str
    error: str = ""
    test_frame: Frame | None = None
    source_frame: Frame | None = None
    test_source: str = ""
    called_symbols: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"test": self.test, "kind": self.kind, "error": self.error}
        if self.test_frame is not None:
            result["test_location"] = f"{self.test_frame.path}:{self.test_frame.line}"
        if self.source_frame is not None:
            result["source_frame"] = self.source_frame.describe()
        if self.test_source:
            result["test_source"] = self.test_source
        if self.called_symbols:
            result["called_symbols"] = self.called_symbols
        return result


def _relative(path: str, root: Path | None) -> str:
    posix = path.replace("\\", "/")
    if root is not None:
        for base in {str(root), str(root.resolve())}:
            prefix = base.replace("\\", "/").rstrip("/") + "/"
            if posix.startswith(prefix):
                return posix[len(prefix):]
    return posix


def _is_test_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = PurePosixPath(path).name
    return "tests" in parts or "test" in parts or name.startswith("test_") or name.endswith("_test.py")


def _inside(root: Path | None, rel: str) -> Path | None:
    if root is None or rel.startswith("/") or ".." in PurePosixPath(rel).parts:
        return None
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() and not candidate.is_symlink() else None


def _function_source(file: Path, line: int, max_lines: int) -> str:
    try:
        text = file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text)
    except (OSError, SyntaxError, ValueError):
        return ""
    best: ast.AST | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno)
            if node.lineno <= line <= end and (best is None or node.lineno > best.lineno):
                best = node
    if best is None:
        return ""
    lines = text.splitlines()
    start, end = best.lineno, getattr(best, "end_lineno", best.lineno)
    end = min(end, start + max_lines - 1)
    return "\n".join(f"{n:>4} {lines[n - 1]}" for n in range(start, end + 1))


def _imported_symbols(test_file: Path, test_source: str, root: Path) -> list[dict[str, str]]:
    """Names the failing test uses that the test module imports from project files."""
    try:
        tree = ast.parse(test_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return []
    used = set(re.findall(r"[A-Za-z_]\w*", test_source))
    symbols: list[dict[str, str]] = []
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or not node.module or node.level:
            continue
        module_path = node.module.replace(".", "/")
        for candidate in (f"{module_path}.py", f"{module_path}/__init__.py",
                          f"src/{module_path}.py", f"src/{module_path}/__init__.py"):
            if _inside(root, candidate) is not None:
                for alias in node.names:
                    local = alias.asname or alias.name
                    if local in used:
                        symbols.append({"name": alias.name, "defined_in": _follow_reexport(root, candidate, alias.name)})
                break
    return symbols[:8]


def _follow_reexport(root: Path, module_file: str, name: str) -> str:
    """If a package ``__init__.py`` re-exports ``name`` from a sibling module, return that module."""
    if not module_file.endswith("__init__.py"):
        return module_file
    init = _inside(root, module_file)
    if init is None:
        return module_file
    try:
        tree = ast.parse(init.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return module_file
    package = str(PurePosixPath(module_file).parent)
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 1
            and node.module
            and any((alias.asname or alias.name) == name for alias in node.names)
        ):
            target = f"{package}/{node.module.replace('.', '/')}.py"
            if _inside(root, target) is not None:
                return target
    return module_file


def _parse_unittest(output: str, root: Path | None) -> list[TestFailure]:
    failures: list[TestFailure] = []
    headers = list(_UNITTEST_HEADER.finditer(output))
    for index, header in enumerate(headers):
        block_end = headers[index + 1].start() if index + 1 < len(headers) else len(output)
        block = output[header.end():block_end]
        block = re.split(r"^-{20,}\s*$\n^Ran \d+ tests?", block, flags=re.MULTILINE)[0]
        frames = [
            Frame(_relative(m.group(1), root), int(m.group(2)), m.group(3) or "<module>", (m.group(4) or "").strip())
            for m in _FRAME.finditer(block)
        ]
        error = ""
        for line in reversed([ln.strip() for ln in block.splitlines() if ln.strip()]):
            if set(line) <= set("-=~^ "):
                continue
            if _EXCEPTION_LINE.match(line):
                error = line
                break
        method, qualified = header.group(2), header.group(3)
        test_id = qualified if qualified.endswith("." + method) else f"{qualified}.{method}"
        failures.append(_finish(TestFailure(test_id, header.group(1), error), frames, root))
    return failures


def _parse_pytest(output: str, root: Path | None) -> list[TestFailure]:
    failures = []
    for match in _PYTEST_FAILED.finditer(output):
        path, name = _relative(match.group(2), root), match.group(3)
        frames = [
            Frame(_relative(m.group(1), root), int(m.group(2)), "?", "")
            for m in re.finditer(r"^(\S+\.py):(\d+): \w+", output, re.MULTILINE)
        ]
        test_frames = [f for f in frames if f.path == path] or [Frame(path, 0, name.split("::")[-1])]
        failure = TestFailure(f"{path}::{name}", match.group(1), (match.group(4) or "").strip())
        failures.append(_finish(failure, test_frames + [f for f in frames if f.path != path], root))
    return failures


def _finish(failure: TestFailure, frames: list[Frame], root: Path | None, max_lines: int = 25) -> TestFailure:
    test_frames = [f for f in frames if _is_test_path(f.path)]
    source_frames = [f for f in frames if not _is_test_path(f.path) and _inside(root, f.path) is not None]
    failure.test_frame = test_frames[-1] if test_frames else None
    failure.source_frame = source_frames[-1] if source_frames else None
    if failure.test_frame is not None and root is not None:
        test_file = _inside(root, failure.test_frame.path)
        if test_file is not None and failure.test_frame.line > 0:
            failure.test_source = _function_source(test_file, failure.test_frame.line, max_lines)
            if failure.test_source:
                failure.called_symbols = _imported_symbols(test_file, failure.test_source, root)
    return failure


def _parse_crash(output: str, root: Path | None) -> list[TestFailure]:
    """A traceback that stopped the test run before any test executed (import or syntax error)."""
    start = output.rfind("Traceback (most recent call last):")
    if start < 0:
        return []
    block = output[start:]
    frames = [
        Frame(_relative(m.group(1), root), int(m.group(2)), m.group(3) or "<module>", (m.group(4) or "").strip())
        for m in _FRAME.finditer(block)
    ]
    error = ""
    for line in reversed([ln.strip() for ln in block.splitlines() if ln.strip()]):
        if not set(line) <= set("-=~^ ") and _EXCEPTION_LINE.match(line):
            error = line
            break
    if not error:
        return []
    failure = TestFailure("test collection", "ERROR", error)
    workspace_frames = [f for f in frames if _inside(root, f.path) is not None]
    source = [f for f in workspace_frames if not _is_test_path(f.path)]
    failure.source_frame = source[-1] if source else None
    tests = [f for f in workspace_frames if _is_test_path(f.path)]
    failure.test_frame = tests[-1] if tests else None
    return [failure]


def parse_test_failures(output: str, workspace_root: Path | None = None) -> list[TestFailure]:
    """Parse unittest or pytest failure output. Returns an empty list if nothing is recognised."""
    failures = _parse_unittest(output, workspace_root)
    return failures or _parse_pytest(output, workspace_root) or _parse_crash(output, workspace_root)


def build_test_feedback(
    output: str,
    workspace_root: Path | None = None,
    *,
    edited_files: list[str] | tuple[str, ...] = (),
    max_failures: int = 3,
) -> dict[str, Any] | None:
    """Return structured feedback for failing tests, or None when the output is not recognised."""
    failures = parse_test_failures(output, workspace_root)
    if not failures:
        return None
    shown = failures[:max_failures]
    first = shown[0]
    if first.test == "test collection":
        step = ["The tests could not run: importing the code failed with " + (first.error or "an error") + "."]
    else:
        step = ["Your change did not make the failing test pass."]
    if first.source_frame is not None:
        step.append(f"The error is raised at {first.source_frame.describe()}.")
    elif first.called_symbols:
        names = ", ".join(f"{s['name']} ({s['defined_in']})" for s in first.called_symbols)
        step.append(f"The test calls {names}; the expected behaviour must happen inside that code.")
    if edited_files:
        step.append(
            "Re-read " + ", ".join(edited_files)
            + " before patching again: the file now contains your previous edit."
        )
    step.append("Then submit one corrected patch and run the tests.")
    return {
        "version": FEEDBACK_VERSION,
        "failing_test_count": len(failures),
        "failures": [f.to_dict() for f in shown],
        "next_step": " ".join(step),
    }
