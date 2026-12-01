"""Fault localization from failing tests (Stage 11G).

Given an agent workspace and the ids of its failing tests, rank the project
source files and functions most likely to need a fix. The localizer uses only
what an agent may see at the start of a task:

* the workspace files, including the failing tests;
* optionally, the output of running those tests once.

It never reads the upstream fix, the commit message or a hidden grader, so it can
be deployed as a harness intervention. Stage 11F measured the value of *perfect*
localization (naming the file the upstream fix changed); this module is the
deployable counterpart, and :mod:`aurolio.localizer` results are compared with
that upper bound offline before any model run.

Five signals are combined into one score per function and per file:

1. **Traceback frames.** Frames of the test run that fall in project source
   files. The deepest one is the strongest signal.
2. **Test references.** Names the failing test body uses (calls, attributes,
   bare names, names imported from the project), matched against an index of
   every function, method and class the project defines.
3. **Test names.** Tokens of the test method and class names
   (``ChunkedTests.test_strict`` -> ``chunked``), matched the same way.
4. **Test module name.** ``tests/test_recipes.py`` points at ``recipes.py``.
5. **Callees.** Private helpers and same-class methods called by the
   best-scoring functions inherit part of their score, because a public entry
   point often delegates to the code that needs the fix.

Names called through the project module (``mi.chunked``) or imported from it
resolve only to top-level definitions, so ``idna.encode`` does not also credit
``Codec.encode``. Module-level aliases (``batched = _batched``) resolve to the
aliased definition.

Only the standard library is used.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

LOCALIZER_VERSION = "stage11g-localizer-v1"

# Signal weights. Set by hand before the offline evaluation and checked on the
# training split only; the validation split is reported, never tuned on.
WEIGHT_DEEPEST_FRAME = 6.0
WEIGHT_OTHER_FRAME = 3.0
WEIGHT_CALL = 2.0
WEIGHT_REFERENCE = 1.0
WEIGHT_TEST_NAME = 1.5
WEIGHT_MISSING_NAME_FILE = 3.0
WEIGHT_SUGGESTED_NAME = 1.5
WEIGHT_TEST_MODULE = 2.0
CALLEE_SHARE = 0.4
CALLEE_SOURCES = 5

_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in (\S+))?', re.MULTILINE)
_MISSING_NAME = re.compile(
    r"(?:cannot import name '(\w+)'|has no attribute '(\w+)'|name '(\w+)' is not defined)"
)
_SUGGESTION = re.compile(r"Did you mean: '(\w+)'")
_STOP_TOKENS = frozenset({
    "test", "tests", "testcase", "case", "cases", "self", "assert", "check", "basic", "simple",
    "default", "error", "errors", "invalid", "valid", "the", "and", "for", "with", "none", "true",
    "false", "type", "types", "value", "values", "empty", "new", "old", "func", "function",
})
_IGNORED_NAMES = frozenset({
    "self", "cls", "list", "tuple", "dict", "set", "frozenset", "range", "len", "str", "int",
    "float", "bool", "bytes", "type", "iter", "next", "map", "filter", "zip", "sorted", "reversed",
    "enumerate", "sum", "min", "max", "any", "all", "repr", "print", "isinstance", "object",
    "super", "callable", "getattr", "setattr", "hasattr", "id", "hash", "abs", "round", "divmod",
    "slice", "vars", "format",
})


@dataclass(frozen=True)
class Definition:
    path: str          # workspace-relative POSIX path
    qualname: str      # e.g. "chunked" or "SequenceView.__getitem__"
    name: str          # last component
    start: int
    end: int


@dataclass
class RankedSymbol:
    path: str
    qualname: str
    line: int
    score: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "qualname": self.qualname, "line": self.line,
                "score": round(self.score, 3), "reasons": self.reasons}


@dataclass
class Localization:
    files: list[tuple[str, float]]
    symbols: list[RankedSymbol]
    signals: dict[str, int]
    version: str = LOCALIZER_VERSION

    def top_files(self, k: int) -> list[str]:
        return [path for path, _ in self.files[:k]]

    def top_symbols(self, k: int) -> list[tuple[str, str]]:
        return [(s.path, s.qualname) for s in self.symbols[:k]]

    def hint(self, k_symbols: int = 3) -> str:
        """One-sentence task hint naming the top file and functions."""
        if not self.files:
            return ""
        path = self.files[0][0]
        names = [s.qualname for s in self.symbols if s.path == path][:k_symbols]
        if names:
            listed = ", ".join(f"`{n}`" for n in names)
            return f"The failing tests most likely exercise code in {path} (look at {listed} first)."
        return f"The failing tests most likely exercise code in {path}."

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version,
                "files": [{"path": p, "score": round(s, 3)} for p, s in self.files],
                "symbols": [s.to_dict() for s in self.symbols], "signals": self.signals}


# --------------------------------------------------------------------------- index

def _definitions(tree: ast.AST, path: str) -> list[Definition]:
    found: list[Definition] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = f"{prefix}{child.name}"
                end = getattr(child, "end_lineno", None) or child.lineno
                start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                found.append(Definition(path, qual, child.name, start, end))
                if isinstance(child, ast.ClassDef):
                    visit(child, qual + ".")

    visit(tree, "")
    return found


def source_files(workspace: Path, package_dirs: Sequence[str] | None = None) -> list[str]:
    """Project source files, excluding tests, docs and build helpers."""
    roots = [workspace / d for d in package_dirs] if package_dirs else [workspace]
    result = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(workspace).as_posix()
            parts = PurePosixPath(rel).parts
            if any(p in {"tests", "test", "docs", "doc", "build", "dist", ".tmp", "__pycache__"}
                   or p.startswith(".") for p in parts):
                continue
            name = parts[-1]
            if name.startswith("test_") or name.endswith("_test.py") or name in {"setup.py", "conftest.py",
                                                                                     "noxfile.py"}:
                continue
            result.append(rel)
    return result


def _module_level_statements(tree: ast.Module) -> Iterable[ast.stmt]:
    """Top-level statements, including those nested in top-level ``if``/``try`` blocks."""
    stack = list(tree.body)
    while stack:
        node = stack.pop(0)
        yield node
        if isinstance(node, ast.If):
            stack.extend(node.body + node.orelse)
        elif isinstance(node, ast.Try):
            stack.extend(node.body + node.orelse + node.finalbody
                         + [s for h in node.handlers for s in h.body])


def _called_names(node: ast.AST) -> set[str]:
    names = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


class ProjectIndex:
    """Every function, method and class defined in the project's source files."""

    def __init__(self, workspace: Path, package_dirs: Sequence[str] | None = None):
        self.workspace = workspace
        self.files = source_files(workspace, package_dirs)
        self.definitions: list[Definition] = []
        self.by_name: dict[str, list[Definition]] = defaultdict(list)
        self.top_level: dict[str, list[Definition]] = defaultdict(list)
        self.by_file: dict[str, list[Definition]] = defaultdict(list)
        self.callees: dict[Definition, set[str]] = {}
        for rel in self.files:
            try:
                tree = ast.parse((workspace / rel).read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            defs = _definitions(tree, rel)
            by_qual = {d.qualname: d for d in defs}
            for d in defs:
                self.definitions.append(d)
                self.by_name[d.name].append(d)
                self.by_file[rel].append(d)
                if "." not in d.qualname:
                    self.top_level[d.name].append(d)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for d in defs:
                        if d.name == node.name and d.start <= node.lineno <= d.end and d.end == (
                                getattr(node, "end_lineno", None) or node.lineno):
                            self.callees[d] = _called_names(node)
            # Module-level aliases such as ``batched = _batched``.
            for stmt in _module_level_statements(tree):
                if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name):
                    target_def = by_qual.get(stmt.value.id)
                    if target_def is None:
                        continue
                    for target in stmt.targets:
                        if isinstance(target, ast.Name) and target.id != target_def.name:
                            self.by_name[target.id].append(target_def)
                            self.top_level[target.id].append(target_def)

    def resolve(self, name: str, top_level_only: bool = False) -> list[Definition]:
        table = self.top_level if top_level_only else self.by_name
        # A name can map to the same definition twice (definition plus alias).
        return list(dict.fromkeys(table.get(name, [])))

    def enclosing(self, path: str, line: int) -> Definition | None:
        """Innermost function or method containing ``line`` (classes only if nothing smaller)."""
        best: Definition | None = None
        for d in self.by_file.get(path, ()):
            if d.start <= line <= d.end and (best is None or d.end - d.start < best.end - best.start):
                best = d
        return best


# --------------------------------------------------------------------------- tests

def _split_test_id(test_id: str) -> tuple[str, str, str]:
    """'tests.test_more.ChunkedTests.test_x' -> ('tests/test_more.py', 'ChunkedTests', 'test_x')."""
    parts = test_id.split(".")
    if len(parts) >= 3 and parts[-1].startswith("test"):
        cls, method = parts[-2], parts[-1]
        module = parts[:-2]
    elif len(parts) >= 2:
        cls, method = "", parts[-1]
        module = parts[:-1]
    else:
        return "", "", test_id
    return "/".join(module) + ".py", cls, method


def _test_function(tree: ast.Module, cls: str, method: str) -> tuple[ast.AST | None, ast.ClassDef | None]:
    for node in tree.body:
        if cls and isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == method:
                    return item, node
            return None, node
        if not cls and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method:
            return node, None
    return None, None


def _referenced_names(node: ast.AST, modules: set[str]) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """(called names, other referenced names) inside ``node``.

    Each name carries a flag: True when it is accessed through a project module
    alias (``mi.chunked``), which means it must be a top-level definition.
    """
    calls: list[tuple[str, bool]] = []
    refs: list[tuple[str, bool]] = []
    called_nodes = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            called_nodes.add(id(sub.func))
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            (calls if id(sub) in called_nodes else refs).append((sub.id, False))
        elif isinstance(sub, ast.Attribute):
            via_module = isinstance(sub.value, ast.Name) and sub.value.id in modules
            (calls if id(sub) in called_nodes else refs).append((sub.attr, via_module))
    return calls, refs


def _project_imports(tree: ast.Module, project_modules: set[str]) -> tuple[dict[str, str], set[str]]:
    """(local name -> project name for ``from pkg import x as y``, local aliases of project modules)."""
    imported: dict[str, str] = {}
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in project_modules:
                for alias in node.names:
                    imported[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in project_modules:
                    modules.add(alias.asname or alias.name.split(".")[0])
    return imported, modules


def _name_tokens(*names: str) -> set[str]:
    tokens: set[str] = set()
    for name in names:
        name = re.sub(r"^test_?", "", name)
        name = re.sub(r"(Tests?|TestCase)$", "", name)
        snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
        if snake and snake not in _STOP_TOKENS:
            tokens.add(snake)
        for part in snake.split("_"):
            if len(part) > 2 and part not in _STOP_TOKENS:
                tokens.add(part)
    return tokens


# --------------------------------------------------------------------------- frames

def _workspace_relative(raw: str, workspace: Path) -> str | None:
    path = raw.replace("\\", "/")
    roots = {workspace.as_posix(), workspace.resolve().as_posix()}
    for root in roots:
        if path.startswith(root.rstrip("/") + "/"):
            return path[len(root.rstrip("/")) + 1:]
    if not path.startswith("/") and not path.startswith("<"):
        return path
    return None


def traceback_frames(output: str, workspace: Path, files: Iterable[str]) -> list[tuple[str, int]]:
    """Project-source frames ``(path, line)`` in the order they appear (outermost first)."""
    known = set(files)
    frames = []
    for match in _FRAME.finditer(output or ""):
        rel = _workspace_relative(match.group(1), workspace)
        if rel in known:
            frames.append((rel, int(match.group(2))))
    return frames


# --------------------------------------------------------------------------- localize

def _test_module_tokens(test_path: str) -> set[str]:
    stem = PurePosixPath(test_path).stem
    stem = re.sub(r"^test_?|_?test$", "", stem)
    tokens = {stem} if stem else set()
    tokens |= {part for part in stem.split("_") if len(part) > 2}
    return tokens - _STOP_TOKENS


def localize(
    workspace: Path,
    test_ids: Sequence[str],
    *,
    package_dirs: Sequence[str] | None = None,
    test_output: str | None = None,
    index: ProjectIndex | None = None,
    max_symbols: int = 10,
) -> Localization:
    """Rank project files and functions by how likely they need the fix."""
    workspace = Path(workspace)
    index = index or ProjectIndex(workspace, package_dirs)
    symbol_scores: dict[Definition, float] = defaultdict(float)
    symbol_reasons: dict[Definition, list[str]] = defaultdict(list)
    file_scores: dict[str, float] = defaultdict(float)
    signals = {"frames": 0, "calls": 0, "references": 0, "test_name_tokens": 0, "missing_names": 0,
               "suggested_names": 0, "test_module": 0, "callees": 0}

    def credit(defs: Sequence[Definition], weight: float, reason: str) -> None:
        if not defs:
            return
        share = weight / len(defs)  # an ambiguous name splits its weight
        for d in defs:
            symbol_scores[d] += share
            if reason not in symbol_reasons[d]:
                symbol_reasons[d].append(reason)
            file_scores[d.path] += share

    project_modules = {PurePosixPath(f).parts[0] for f in index.files}
    project_modules |= {PurePosixPath(f).parts[1] for f in index.files
                        if PurePosixPath(f).parts[0] == "src" and len(PurePosixPath(f).parts) > 1}

    # 1. Traceback frames and error messages from one run of the failing tests.
    if test_output:
        frames = traceback_frames(test_output, workspace, index.files)
        signals["frames"] = len(frames)
        for position, (path, line) in enumerate(frames):
            deepest = position == len(frames) - 1
            weight = WEIGHT_DEEPEST_FRAME if deepest else WEIGHT_OTHER_FRAME
            d = index.enclosing(path, line)
            if d is not None:
                credit([d], weight, f"traceback frame {path}:{line}")
            else:
                file_scores[path] += weight
        for suggested in dict.fromkeys(m.group(1) for m in _SUGGESTION.finditer(test_output)):
            defs = index.resolve(suggested)
            if defs:
                signals["suggested_names"] += 1
                credit(defs, WEIGHT_SUGGESTED_NAME, f"similar to missing name: {suggested}")
        for match in _MISSING_NAME.finditer(test_output):
            name = next(g for g in match.groups() if g)
            signals["missing_names"] += 1
            # A missing name is usually added next to its siblings: credit files whose
            # definitions share a token with it.
            tokens = _name_tokens(name)
            for path, defs in index.by_file.items():
                if any(tokens & _name_tokens(d.name) for d in defs):
                    file_scores[path] += WEIGHT_MISSING_NAME_FILE / max(1, len(index.by_file))

    # 2-4. Static analysis of the failing test bodies, test names and test modules.
    parsed: dict[str, ast.Module | None] = {}
    module_files_credited: set[str] = set()
    for test_id in test_ids:
        test_path, cls, method = _split_test_id(test_id)
        if test_path not in parsed:
            try:
                parsed[test_path] = ast.parse((workspace / test_path).read_text(encoding="utf-8",
                                                                                 errors="replace"))
            except (OSError, SyntaxError):
                parsed[test_path] = None
        tree = parsed[test_path]
        if tree is not None:
            imports, modules = _project_imports(tree, project_modules)
            func, cls_node = _test_function(tree, cls, method)
            body = func if func is not None else cls_node
            if body is not None:
                calls, refs = _referenced_names(body, modules)
                for names, weight, kind, label in ((calls, WEIGHT_CALL, "calls", "called"),
                                                   (refs, WEIGHT_REFERENCE, "references", "referenced")):
                    for name, via_module in names:
                        real = imports.get(name, name)
                        if real in _IGNORED_NAMES or (kind == "calls" and real.startswith("assert")):
                            continue
                        defs = index.resolve(real, top_level_only=via_module or name in imports)
                        if defs:
                            signals[kind] += 1
                            credit(defs, weight, f"{label} by {method}: {real}")
        for token in _name_tokens(method, cls):
            defs = index.resolve(token)
            if defs:
                signals["test_name_tokens"] += 1
                credit(defs, WEIGHT_TEST_NAME, f"test name token: {token}")
        if test_path not in module_files_credited:
            module_files_credited.add(test_path)
            tokens = _test_module_tokens(test_path)
            for rel in index.files:
                if PurePosixPath(rel).stem.lstrip("_") in tokens:
                    signals["test_module"] += 1
                    file_scores[rel] += WEIGHT_TEST_MODULE

    # 5. Callees of the best-scoring functions: private helpers and same-class methods.
    sources = sorted(symbol_scores, key=lambda d: (-symbol_scores[d], d.path, d.start))[:CALLEE_SOURCES]
    for source in sources:
        cls_prefix = source.qualname.rsplit(".", 1)[0] + "." if "." in source.qualname else source.qualname + "."
        targets = []
        called = set(index.callees.get(source, ()))
        for member in index.by_file.get(source.path, ()):
            if member.qualname.startswith(source.qualname + "."):  # a class: include its methods' calls
                called |= index.callees.get(member, set())
        for name in called:
            for d in index.resolve(name):
                same_class = d.qualname.startswith(cls_prefix)
                same_file = d.path == source.path and "." not in d.qualname
                if d != source and (same_class or same_file):
                    targets.append(d)
        if source.qualname in {d.qualname.split(".")[0] for d in index.by_file.get(source.path, ())}:
            # A class: its own methods are candidates too.
            targets += [d for d in index.by_file.get(source.path, ())
                        if d.qualname.startswith(source.qualname + ".") and d not in targets]
        targets = list(dict.fromkeys(targets))
        if targets:
            signals["callees"] += len(targets)
            share = CALLEE_SHARE * symbol_scores[source] / len(targets)
            for d in targets:
                symbol_scores[d] += share
                symbol_reasons[d].append(f"called from {source.qualname}")

    ranked = sorted(symbol_scores, key=lambda d: (-symbol_scores[d], d.path, d.start))
    symbols = [RankedSymbol(d.path, d.qualname, d.start, symbol_scores[d], symbol_reasons[d])
               for d in ranked[:max_symbols]]
    files = sorted(file_scores.items(), key=lambda item: (-item[1], item[0]))
    return Localization(files=files, symbols=symbols, signals=signals)
