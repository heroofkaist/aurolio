"""Run trusted prospective graders against pre-fetched upstream Git objects."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from tokenpilot.benchmark.prospective_checks import GRADERS
from tokenpilot.benchmark.tasks import PROSPECTIVE_TASK_SPECIFICATIONS_V2

CHECKS = Path(__file__).with_name("prospective_checks.py").resolve()
REQUESTS_DEPENDENCIES = ("certifi", "charset-normalizer", "idna", "urllib3")
REQUESTS_PYTHON_FLAGS = ("-I", "-B")
REQUESTS_METADATA_CODE = """
import json
import sys
from importlib.metadata import PackageNotFoundError, version

try:
    versions = {name: version(name) for name in sys.argv[1:]}
except PackageNotFoundError as exc:
    raise SystemExit(f"Requests grader dependency missing: {exc.name}") from None
print(json.dumps(versions))
"""
PROCESS_ENV = {"PATH": os.environ.get("PATH", os.defpath)}
GIT_ENV = {
    **PROCESS_ENV,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_ALLOW_PROTOCOL": "",
}


def classify_check(returncode: int, output: str) -> str:
    """Require precisely one completed unittest and its terminal summary."""
    lines = output.strip().splitlines()
    if len(lines) < 3 or lines[-2] or not re.fullmatch(r"Ran 1 test in \d+\.\d+s", lines[-3]):
        return "invalid"
    if returncode == 0 and lines[-1] == "OK":
        return "passed"
    if returncode == 1 and lines[-1] == "FAILED (failures=1)":
        return "assertion_failure"
    return "invalid"


def _git(repo: Path, *args: str) -> bytes:
    if not (repo / ".git").exists() and not (repo / "objects").is_dir():
        raise ValueError(f"local Git repository missing: {repo}")
    command = [
        "git", "--no-replace-objects", "-c", "protocol.allow=never", "-C", str(repo), *args,
    ]
    result = subprocess.run(command, capture_output=True, check=False, env=GIT_ENV, timeout=30)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def verify_first_parent(repo: Path, fix: str, parent: str) -> None:
    """Compare the declared first parent to the original commit object, even in shallow caches."""
    header = _git(repo, "cat-file", "commit", fix).split(b"\n\n", 1)[0]
    parents = [line[7:].decode("ascii") for line in header.splitlines() if line.startswith(b"parent ")]
    if not parents or parents[0] != parent:
        raise ValueError(f"{parent} is not the first parent of {fix}")
    if _git(repo, "cat-file", "-t", parent).strip() != b"commit":
        raise ValueError(f"first parent {parent} is not a commit object")


def _run_check(repo: Path, commit: str, task: dict[str, Any]) -> dict[str, Any]:
    package = task["repo"]
    with tempfile.TemporaryDirectory(prefix="aurolio-grader-") as directory:
        workspace = Path(directory)
        tree = _git(repo, "archive", "--format=zip", commit, f"src/{package}")
        with zipfile.ZipFile(io.BytesIO(tree)) as archive:
            archive.extractall(workspace)
        if not (workspace / task["target_file"]).is_file():
            raise ValueError(f"target file is absent at {commit}: {task['target_file']}")
        if package == "urllib3":
            # The upstream hatch-vcs build hook generates this import-only metadata.
            version_file = workspace / "src" / "urllib3" / "_version.py"
            if not version_file.exists():
                version_file.write_text(f'__version__ = "0.0.0+git.{commit}"\n', encoding="utf-8")
        # The Requests checkout needs its third-party runtime dependencies.
        flags = REQUESTS_PYTHON_FLAGS if package == "requests" else ("-I", "-B", "-S")
        result = subprocess.run(
            [
                sys.executable, *flags, str(CHECKS), str(workspace / "src"),
                package, GRADERS[task["task_id"]],
            ],
            cwd=workspace, env=PROCESS_ENV, capture_output=True,
            errors="replace", check=False, timeout=30,
        )
    return {
        "status": classify_check(result.returncode, result.stderr),
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def audit_task(repo_cache: Path, task: dict[str, Any]) -> dict[str, Any]:
    """Require a RED assertion failure followed by GREEN on the original upstream fix."""
    task_id = task["task_id"]
    if task["split"] not in {"development", "validation"} or task_id not in GRADERS:
        raise ValueError(f"no development or validation grader for {task_id!r}")
    fix, parent = task["commit"], task["parent_commit"]
    row = {
        "task_id": task_id,
        "split": task["split"],
        "upstream": task["upstream"],
        "fix": fix,
        "first_parent": parent,
        "verified": False,
    }
    try:
        repo = repo_cache / task["repo"]
        verify_first_parent(repo, fix, parent)
        row["red"] = _run_check(repo, parent, task)
        row["green"] = _run_check(repo, fix, task)
        row["verified"] = (
            row["red"]["status"] == "assertion_failure" and row["green"]["status"] == "passed"
        )
    except (ValueError, OSError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        row["error"] = str(exc)
    return row


def _requests_dependencies() -> dict[str, str]:
    result = subprocess.run(
        [
            sys.executable, *REQUESTS_PYTHON_FLAGS, "-c", REQUESTS_METADATA_CODE,
            *REQUESTS_DEPENDENCIES,
        ],
        env=PROCESS_ENV, capture_output=True, text=True, check=False, timeout=30,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip())
    return json.loads(result.stdout)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--repo-cache", type=Path, required=True, help="Directory of local Git repositories"
    )
    parser.add_argument("task_ids", nargs="*", help="Defaults to all implemented audit graders")


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    selected = list(dict.fromkeys(args.task_ids or GRADERS))
    tasks = []
    for task_id in selected:
        task = PROSPECTIVE_TASK_SPECIFICATIONS_V2.get(task_id)
        if not task or task_id not in GRADERS or task["split"] not in {"development", "validation"}:
            parser.error(f"no development or validation grader for {task_id!r}")
        tasks.append(task)

    dependencies = {}
    if any(task["repo"] == "requests" for task in tasks):
        try:
            dependencies = _requests_dependencies()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            parser.error(str(exc))
    rows = [audit_task(args.repo_cache, task) for task in tasks]
    print(json.dumps({
        "audit_kind": "upstream_red_green",
        "catalog_version": 2,
        "python": platform.python_version(),
        "platform": f"{sys.platform}/{platform.machine()}",
        "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "requests_dependencies": dependencies,
        "grader_sha256": hashlib.sha256(CHECKS.read_bytes()).hexdigest(),
        "tasks": rows,
    }, indent=2))
    return 0 if all(row["verified"] for row in rows) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    raise SystemExit(run(parser.parse_args(), parser))
