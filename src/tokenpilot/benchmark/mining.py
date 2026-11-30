"""Mine test-verified repair tasks from upstream Git history (Stage 11C).

A candidate is a non-merge upstream commit that

* changes one or two Python source files inside the package by at most
  ``max_source_lines`` lines, plus documentation at most;
* changes at least one ``unittest`` test method; and
* passes a red/green check: with the commit's test files applied to the parent
  tree the changed tests fail, and on the commit itself they pass.

The agent workspace for a mined task is the parent tree with the commit's test
files applied, so the failing tests are visible and runnable, exactly as in the
earlier hand-built tasks. The upstream source change is the reference fix and is
never placed in the workspace. Commit subjects are recorded for provenance but
are not shown to the agent, because they often describe the fix.

Only the standard library is required: tests run with ``python -m unittest``.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ..sandbox import sandbox_prefix, untrusted_python_command

CATALOG_SCHEMA = "aurolio-mined-tasks-v1"
DOC_SUFFIXES = (".rst", ".md", ".txt")
DOC_NAMES = ("changes", "changelog", "news", "history", "authors", "contributors")


@dataclass(frozen=True)
class RepoSpec:
    name: str
    url: str
    license: str
    package_dirs: tuple[str, ...]
    source_root: str = "."  # directory added to sys.path when running tests ("." or "src")
    test_dirs: tuple[str, ...] = ("tests",)


# Pure-Python repositories with no runtime dependencies whose tests run under unittest and live
# outside the package, so the harness's test-file protection covers them.
DEFAULT_REPOS: tuple[RepoSpec, ...] = (
    RepoSpec("more-itertools", "https://github.com/more-itertools/more-itertools", "MIT", ("more_itertools",)),
    RepoSpec("tomli", "https://github.com/hukkin/tomli", "MIT", ("src/tomli",), "src"),
    RepoSpec("idna", "https://github.com/kjd/idna", "BSD-3-Clause", ("idna",)),
    RepoSpec("markdown", "https://github.com/Python-Markdown/markdown", "BSD-3-Clause", ("markdown",)),
    RepoSpec("cachetools", "https://github.com/tkem/cachetools", "MIT", ("src/cachetools",), "src"),
)


@dataclass
class Candidate:
    task_id: str
    repo: str
    upstream_url: str
    license: str
    fix_commit: str
    parent_commit: str
    upstream_subject: str
    committed_at: str
    source_files: list[str]
    source_lines_changed: int
    test_files: list[str]
    test_ids: list[str]
    test_command: list[str]
    red_outcome: str = ""
    green_outcome: str = ""
    red_seconds: float = 0.0
    green_seconds: float = 0.0
    snapshot_sha256: str = ""
    defect_kind: str = ""  # "behavior" (wrong result or exception) or "missing_api" (name does not exist yet)
    split: str = ""
    notes: list[str] = field(default_factory=list)


def _git(repo: Path, *args: str, binary: bool = False) -> Any:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True, timeout=120)
    return proc.stdout if binary else proc.stdout.decode("utf-8", "replace")


def ensure_clone(spec: RepoSpec, cache: Path) -> Path:
    target = cache / spec.name
    if not (target / ".git").is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", spec.url, str(target)], check=True, timeout=600)
    return target


def is_test_path(path: str, spec: RepoSpec) -> bool:
    p = PurePosixPath(path)
    in_test_dir = any(path == d or path.startswith(d.rstrip("/") + "/") for d in spec.test_dirs)
    return p.suffix == ".py" and (in_test_dir or p.name.startswith("test_"))


def is_doc_path(path: str) -> bool:
    p = PurePosixPath(path)
    return p.suffix.lower() in DOC_SUFFIXES or p.stem.lower() in DOC_NAMES or (bool(p.parts) and p.parts[0] == "docs")


def is_source_path(path: str, spec: RepoSpec) -> bool:
    return path.endswith(".py") and any(path.startswith(d.rstrip("/") + "/") for d in spec.package_dirs)


def _changed_lines(diff: str) -> set[int]:
    lines: set[int] = set()
    for match in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE):
        start, count = int(match.group(1)), int(match.group(2) or "1")
        lines.update(range(start, start + max(count, 1)))
    return lines


def changed_unittest_ids(module_path: str, source: str, changed: set[int]) -> list[str]:
    """unittest ids of ``test*`` methods in ``unittest`` classes that overlap the changed lines."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    module = module_path[:-3].replace("/", ".")
    ids = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or not node.bases:
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test"):
                start = min([item.lineno, *(d.lineno for d in item.decorator_list)])
                end = getattr(item, "end_lineno", item.lineno)
                if changed & set(range(start, end + 1)):
                    ids.append(f"{module}.{node.name}.{item.name}")
    return ids


def test_command(spec: RepoSpec, test_ids: Sequence[str]) -> list[str]:
    if spec.source_root == ".":
        return ["python3", "-m", "unittest", *test_ids]
    runner = (
        f"import sys, unittest; sys.path.insert(0, {spec.source_root!r}); "
        "unittest.main(module=None, argv=['unittest', *sys.argv[1:]])"
    )
    return ["python3", "-c", runner, *test_ids]


def _extract_tree(repo: Path, commit: str, dest: Path) -> None:
    data = _git(repo, "archive", "--format=tar", commit, binary=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(dest, filter="data")


def _overlay_files(repo: Path, commit: str, paths: Iterable[str], dest: Path) -> None:
    for path in paths:
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_git(repo, "show", f"{commit}:{path}", binary=True))


_MISSING_API = re.compile(
    r"(AttributeError: (module|type object) '[\w.]+' has no attribute"
    r"|ImportError: cannot import name|NameError: name '\w+' is not defined)"
)


def classify_defect(red_output: str) -> str:
    """'missing_api' when the failing tests reference a name the parent tree does not define."""
    return "missing_api" if _MISSING_API.search(red_output) else "behavior"


def _run_tests(workdir: Path, command: Sequence[str], timeout: float) -> tuple[str, float]:
    outcome, elapsed, _output = run_tests_with_output(workdir, command, timeout)
    return outcome, elapsed


def run_tests_with_output(workdir: Path, command: Sequence[str], timeout: float) -> tuple[str, float, str]:
    # Run third-party test code with the real interpreter (not the project venv), without
    # site-packages (-S), from a minimal environment, inside the sandbox above.
    tmp = workdir / ".tmp"
    tmp.mkdir(exist_ok=True)
    argv = sandbox_prefix([workdir]) + untrusted_python_command(command)
    env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp),
           "PYTHONPATH": str(workdir), "NO_PROXY": "*", "HOME": str(tmp)}
    started = time.perf_counter()
    try:
        proc = subprocess.run(argv, cwd=workdir, env=env, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return "timeout", timeout, ""
    elapsed = round(time.perf_counter() - started, 3)
    output = proc.stdout + proc.stderr
    if proc.returncode == 0 and re.search(r"^OK\b", output, re.MULTILINE):
        return "passed", elapsed, output
    if re.search(r"^(ImportError|ModuleNotFoundError)|Failed to import test module", output, re.MULTILINE):
        return "import_error", elapsed, output
    if re.search(r"^FAIL:", output, re.MULTILINE):
        return "failed", elapsed, output
    if re.search(r"^ERROR:", output, re.MULTILINE):
        return "error", elapsed, output
    return "broken", elapsed, output


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        rel = path.relative_to(root).as_posix()
        if "__pycache__" in rel.split("/") or rel.endswith((".pyc", ".pyo")):
            continue
        digest.update(rel.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def materialize(repo: Path, candidate: Candidate | dict[str, Any], dest: Path) -> str:
    """Write the agent workspace snapshot (parent tree + fix-commit test files) and return its hash."""
    entry = candidate if isinstance(candidate, dict) else asdict(candidate)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    _extract_tree(repo, entry["parent_commit"], dest)
    _overlay_files(repo, entry["fix_commit"], entry["test_files"], dest)
    return tree_sha256(dest)


def mine_repo(
    spec: RepoSpec,
    cache: Path,
    *,
    max_commits: int = 1500,
    max_source_lines: int = 40,
    max_source_files: int = 2,
    max_candidates: int | None = None,
    test_timeout: float = 60.0,
    log: Any = None,
) -> list[Candidate]:
    repo = ensure_clone(spec, cache)
    commits = _git(repo, "rev-list", "--no-merges", f"--max-count={max_commits}", "HEAD").split()
    found: list[Candidate] = []
    for commit in commits:
        if max_candidates is not None and len(found) >= max_candidates:
            break
        parents = _git(repo, "rev-list", "--parents", "-n", "1", commit).split()[1:]
        if len(parents) != 1:
            continue
        parent = parents[0]
        sources, tests, lines, rejected = [], [], 0, False
        for row in _git(repo, "diff", "--numstat", "--no-renames", parent, commit).splitlines():
            added, deleted, path = row.split("\t", 2)
            if is_test_path(path, spec):
                tests.append(path)
            elif is_source_path(path, spec):
                sources.append(path)
                lines += (int(added) if added.isdigit() else 999) + (int(deleted) if deleted.isdigit() else 999)
            elif not is_doc_path(path):
                rejected = True
        if rejected or not tests or not 1 <= len(sources) <= max_source_files or lines > max_source_lines:
            continue
        test_ids: list[str] = []
        for path in tests:
            diff = _git(repo, "diff", "-U0", parent, commit, "--", path)
            try:
                text = _git(repo, "show", f"{commit}:{path}")
            except subprocess.CalledProcessError:
                continue  # deleted test file
            test_ids.extend(changed_unittest_ids(path, text, _changed_lines(diff)))
        if not test_ids or len(test_ids) > 12:
            continue
        subject, date = _git(repo, "show", "-s", "--format=%s%n%cI", commit).split("\n")[:2]
        candidate = Candidate(
            task_id=f"{spec.name}-{commit[:10]}",
            repo=spec.name, upstream_url=spec.url, license=spec.license,
            fix_commit=commit, parent_commit=parent, upstream_subject=subject, committed_at=date,
            source_files=sorted(sources), source_lines_changed=lines,
            test_files=sorted(tests), test_ids=sorted(set(test_ids)),
            test_command=test_command(spec, sorted(set(test_ids))),
        )
        with tempfile.TemporaryDirectory(prefix="aurolio-mine-") as tmp:
            red_dir, green_dir = Path(tmp) / "red", Path(tmp) / "green"
            try:
                candidate.snapshot_sha256 = materialize(repo, candidate, red_dir)
                green_dir.mkdir()
                _extract_tree(repo, commit, green_dir)
            except (subprocess.CalledProcessError, OSError, tarfile.TarError) as error:
                if log:
                    log(f"skip {candidate.task_id}: extract failed: {error}")
                continue
            candidate.red_outcome, candidate.red_seconds, red_output = run_tests_with_output(
                red_dir, candidate.test_command, test_timeout,
            )
            candidate.defect_kind = classify_defect(red_output)
            if candidate.red_outcome not in ("failed", "error", "import_error"):
                if log:
                    log(f"skip {candidate.task_id}: red={candidate.red_outcome}")
                continue
            candidate.green_outcome, candidate.green_seconds = _run_tests(
                green_dir, candidate.test_command, test_timeout,
            )
            if candidate.green_outcome != "passed":
                if log:
                    log(f"skip {candidate.task_id}: green={candidate.green_outcome}")
                continue
        if log:
            log(f"keep {candidate.task_id}: {candidate.red_outcome} -> passed, {len(candidate.test_ids)} tests, "
                f"{lines} source lines")
        found.append(candidate)
    return found


def assign_splits(candidates: list[Candidate], holdout_repos: Sequence[str]) -> None:
    """Repository-disjoint holdout; the rest split 50/50 into training and validation by hash."""
    for candidate in candidates:
        if candidate.repo in holdout_repos:
            candidate.split = "holdout"
        else:
            bucket = int(hashlib.sha256(candidate.task_id.encode()).hexdigest(), 16) % 2
            candidate.split = "training" if bucket == 0 else "validation"


def write_catalog(path: Path, candidates: list[Candidate], repos: Sequence[RepoSpec], *,
                  holdout_repos: Sequence[str], python_version: str) -> None:
    payload = {
        "schema": CATALOG_SCHEMA,
        "python_version": python_version,
        "holdout_repos": list(holdout_repos),
        "repositories": [asdict(r) for r in repos],
        "tasks": [asdict(c) for c in sorted(candidates, key=lambda c: c.task_id)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_catalog(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != CATALOG_SCHEMA:
        raise ValueError(f"unsupported catalog schema: {data.get('schema')!r}")
    return data


def mined_coding_tasks(catalog_path: Path, snapshot_root: Path) -> list[Any]:
    """Build CodingTask objects for catalog entries whose snapshot exists and matches its hash."""
    from .tasks import CodingTask

    data = load_catalog(catalog_path)
    repos = {r["name"]: r for r in data["repositories"]}
    tasks = []
    for entry in data["tasks"]:
        snapshot = snapshot_root / entry["task_id"]
        if not snapshot.is_dir():
            continue
        repo = repos[entry["repo"]]
        tests = ", ".join(entry["test_ids"])
        tasks.append(CodingTask(
            task_id=entry["task_id"],
            title=f"Make failing {entry['repo']} tests pass",
            description=(
                f"These tests in the {entry['repo']} repository fail: {tests}. "
                "Find the cause in the library source and fix it so they pass. Do not modify the tests."
            ),
            target_file=entry["source_files"][0],
            test_command=tuple(entry["test_command"]),
            failing_test_name=entry["test_ids"][0].rsplit(".", 1)[-1],
            initial_failure_reason=f"red/green check: {entry['red_outcome']} on parent, passed on fix",
            reference_fix_description=f"Upstream commit {entry['fix_commit']}",
            provenance=f"{entry['upstream_url']}/commit/{entry['fix_commit']}",
            split=entry["split"],
            repo_name=entry["repo"],
            repo_upstream=entry["upstream_url"],
            repo_commit=entry["parent_commit"],
            repo_license=entry["license"],
            repo_source=snapshot,
            allowed_source_prefixes=tuple(repo["package_dirs"]),
            task_type="test_driven_repair",
            defect_origin="upstream_historical",
            historical_split=entry["split"],
            prospective_split=entry["split"],
        ))
    return tasks


def verify_snapshot(snapshot: Path, expected_sha256: str) -> bool:
    return snapshot.is_dir() and tree_sha256(snapshot) == expected_sha256
