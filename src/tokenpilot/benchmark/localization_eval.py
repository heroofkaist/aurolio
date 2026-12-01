"""Offline evaluation of the fault localizer on mined tasks (Stage 11G).

For each mined development task the ground truth is taken from the upstream fix:
the source files it changed and the functions enclosing its changed lines in the
parent tree. The localizer itself never sees that information; it gets only the
agent workspace, the failing test ids and, optionally, one run of those tests.

No model is called. The evaluation answers whether the localizer is accurate
enough to be worth a model run, by comparison with simple baselines and with the
Stage 11F file-hint upper bound (which is correct by construction).

Holdout tasks are refused: they must not be used for tuning.
"""

from __future__ import annotations

import re
import shutil
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aurolio.localizer import LOCALIZER_VERSION, ProjectIndex, localize

from .mining import RepoSpec, _git, ensure_clone, load_catalog, run_tests_with_output

DEV_SPLITS = ("training", "validation")
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", re.MULTILINE)


def changed_parent_lines(diff: str) -> list[tuple[int, bool]]:
    """Parent-side ``(line, is_insertion)`` pairs a unified diff (``-U0``) touches.

    A pure insertion is reported as the parent line it follows.
    """
    lines: list[tuple[int, bool]] = []
    for match in _HUNK.finditer(diff):
        start, count = int(match.group(1)), int(match.group(2) if match.group(2) is not None else "1")
        if count == 0:
            lines.append((max(start, 1), True))
        else:
            lines.extend((line, False) for line in range(start, start + count))
    return lines


def ground_truth(repo: Path, entry: dict[str, Any], index: ProjectIndex) -> dict[str, Any]:
    files = list(entry["source_files"])
    symbols: set[tuple[str, str]] = set()
    for path in files:
        diff = _git(repo, "diff", "-U0", entry["parent_commit"], entry["fix_commit"], "--", path)
        for line, insertion in changed_parent_lines(diff):
            d = index.enclosing(path, line)
            # An insertion after the last line of a definition adds a new sibling; it does
            # not change the definition itself.
            if d is not None and not (insertion and line >= d.end):
                symbols.add((path, d.qualname))
    return {"files": files, "symbols": sorted(symbols)}


def _repo_specs(catalog: dict[str, Any]) -> dict[str, RepoSpec]:
    return {r["name"]: RepoSpec(**{**r, "package_dirs": tuple(r["package_dirs"]),
                                   "test_dirs": tuple(r["test_dirs"])}) for r in catalog["repositories"]}


def _rank_of(items: Sequence[Any], truth: set[Any]) -> int | None:
    for position, item in enumerate(items, start=1):
        if item in truth:
            return position
    return None


def _symbol_rank(candidates: Sequence[tuple[str, str]], truth: set[tuple[str, str]]) -> int | None:
    """Rank of the first candidate that is a true symbol or the class that contains one."""
    for position, (path, qual) in enumerate(candidates, start=1):
        if any(path == t_path and (qual == t_qual or t_qual.startswith(qual + ".")) for t_path, t_qual in truth):
            return position
    return None


def evaluate_task(entry: dict[str, Any], spec: RepoSpec, repo: Path, snapshot: Path,
                  timeout: float = 60.0) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aurolio-localize-") as scratch:
        # The sandbox denies reads under $HOME, so tests run on a copy outside it.
        workspace = Path(scratch) / "ws"
        shutil.copytree(snapshot, workspace, symlinks=False)
        index = ProjectIndex(workspace, spec.package_dirs)
        truth = ground_truth(repo, entry, index)
        outcome, _elapsed, output = run_tests_with_output(workspace, entry["test_command"], timeout)
        static = localize(workspace, entry["test_ids"], package_dirs=spec.package_dirs, index=index)
        dynamic = localize(workspace, entry["test_ids"], package_dirs=spec.package_dirs, index=index,
                           test_output=output)
        sizes = {f: (workspace / f).stat().st_size for f in index.files}
        n_defs = len(index.definitions)
    truth_files = set(truth["files"])
    truth_symbols = {tuple(s) for s in truth["symbols"]}
    largest_first = sorted(sizes, key=lambda f: (-sizes[f], f))
    row: dict[str, Any] = {
        "task_id": entry["task_id"], "repo": entry["repo"], "split": entry["split"],
        "defect_kind": entry.get("defect_kind", ""), "red_outcome": outcome,
        "n_source_files": len(sizes), "n_definitions": n_defs,
        "truth_files": sorted(truth_files), "truth_symbols": [list(s) for s in sorted(truth_symbols)],
        "baseline_largest_file_rank": _rank_of(largest_first, truth_files),
        "baseline_random_file_at1": round(len(truth_files & set(sizes)) / max(1, len(sizes)), 4),
    }
    for name, loc in (("static", static), ("traceback", dynamic)):
        row[f"{name}_file_rank"] = _rank_of(loc.top_files(len(loc.files)), truth_files)
        row[f"{name}_symbol_rank"] = (_symbol_rank(loc.top_symbols(len(loc.symbols)), truth_symbols)
                                      if truth_symbols else None)
        row[f"{name}_top"] = loc.to_dict()["symbols"][:3]
        row[f"{name}_signals"] = loc.signals
    row["hint"] = dynamic.hint()
    return row


def _at(ranks: Sequence[int | None], k: int) -> float:
    return round(sum(1 for r in ranks if r is not None and r <= k) / len(ranks), 4) if ranks else 0.0


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def block(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        with_symbols = [r for r in subset if r["truth_symbols"]]
        out: dict[str, Any] = {"tasks": len(subset), "tasks_with_symbol_truth": len(with_symbols)}
        out["baseline_random_file@1"] = round(statistics.fmean(r["baseline_random_file_at1"] for r in subset), 4) \
            if subset else 0.0
        out["baseline_largest_file@1"] = _at([r["baseline_largest_file_rank"] for r in subset], 1)
        for name in ("static", "traceback"):
            files = [r[f"{name}_file_rank"] for r in subset]
            syms = [r[f"{name}_symbol_rank"] for r in with_symbols]
            out[name] = {"file@1": _at(files, 1), "file@3": _at(files, 3),
                         "file_no_candidate": sum(1 for r in subset if not r[f"{name}_top"]),
                         "symbol@1": _at(syms, 1), "symbol@3": _at(syms, 3), "symbol@5": _at(syms, 5)}
        return out

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
        by_repo[r["repo"]].append(r)
    return {"version": LOCALIZER_VERSION, "all": block(rows),
            "by_split": {k: block(v) for k, v in sorted(by_split.items())},
            "by_repo": {k: block(v) for k, v in sorted(by_repo.items())}}


def evaluate_catalog(catalog_path: Path, cache: Path, snapshots: Path,
                     splits: Sequence[str] = DEV_SPLITS, task_ids: Sequence[str] | None = None,
                     log: Any = None) -> dict[str, Any]:
    if "holdout" in splits:
        raise ValueError("the holdout split must not be used for localizer evaluation or tuning")
    catalog = load_catalog(catalog_path)
    specs = _repo_specs(catalog)
    rows = []
    for entry in catalog["tasks"]:
        if entry["split"] not in splits or (task_ids and entry["task_id"] not in task_ids):
            continue
        repo = ensure_clone(specs[entry["repo"]], cache)
        row = evaluate_task(entry, specs[entry["repo"]], repo, snapshots / entry["task_id"])
        rows.append(row)
        if log:
            log(f"{entry['task_id']}: file rank static={row['static_file_rank']} "
                f"traceback={row['traceback_file_rank']} symbol rank={row['traceback_symbol_rank']}")
    return {"summary": summarize(rows), "tasks": rows}
