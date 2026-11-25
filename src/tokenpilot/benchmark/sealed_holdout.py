"""Load and invoke private, pre-audited holdout graders."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .prospective_audit import classify_check
from .protocol import compute_source_tree_sha256
from .tasks import CodingTask

SEALED_GRADER_LABEL = "private-grader"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class SealedGrader:
    path: Path
    digest: str
    method: str
    package: str
    receipt: Path
    receipt_digest: str

    def grade(self, workspace: Path) -> str:
        try:
            if sha256(self.path) != self.digest or sha256(self.receipt) != self.receipt_digest:
                return "invalid"
            # Keep the private script path out of both the workspace and process arguments.
            command = [
                str(Path(sys.executable).resolve()), "-I", "-S", "-B", "-",
                str(workspace / "src"), self.package, self.method,
            ]
            if sys.platform == "darwin":
                home = json.dumps(str(Path.home().resolve()))
                profile = (
                    '(version 1) (allow default) (deny network*) (deny file-write*) '
                    f'(deny file-read* (subpath {home}))'
                )
                command[:0] = ["/usr/bin/sandbox-exec", "-p", profile]
            result = subprocess.run(
                command, input=self.path.read_text(encoding="utf-8"),
                cwd=workspace, env={"PATH": os.defpath},
                capture_output=True, text=True, errors="replace", check=False, timeout=15,
            )
            return classify_check(result.returncode, result.stderr)
        except (OSError, subprocess.SubprocessError):
            return "invalid"


def _child(root: Path, name: str) -> Path:
    raw = root / name
    path = raw.resolve(strict=True)
    if raw.is_symlink() or not path.is_relative_to(root) or path == root:
        raise ValueError(f"invalid sealed bundle path: {name!r}")
    return path


def is_public_source(source: Path, prefix: str) -> bool:
    package = source / prefix
    return package.is_dir() and all(
        not node.is_symlink()
        and (node == package.parent or node.is_relative_to(package))
        and (node.is_file() or node.is_dir())
        and node.name != "__pycache__"
        and node.suffix not in {".pyc", ".pyo"}
        for node in source.rglob("*")
    )


def load_sealed_tasks(manifest: Path) -> dict[str, CodingTask]:
    root = manifest.resolve(strict=True).parent
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if document.get("version") != 1 or not document.get("tasks"):
        raise ValueError("unsupported or empty sealed holdout bundle")
    tasks = {}
    for row in document["tasks"]:
        task_id = row["task_id"]
        repo = row["repo_name"]
        prefix = f"src/{repo}"
        if task_id in tasks or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", task_id):
            raise ValueError(f"invalid or duplicate sealed task ID: {task_id!r}")
        if not repo.isidentifier() or row["source_prefix"] != prefix:
            raise ValueError(f"{task_id}: invalid sealed package prefix")
        commits = (row["repo_commit"], row["fix_commit"])
        if not all(re.fullmatch(r"[0-9a-f]{40}", commit) for commit in commits) or commits[0] == commits[1]:
            raise ValueError(f"{task_id}: invalid sealed task revisions")
        source = _child(root, row["source_dir"])
        package = source / prefix
        target = _child(source, row["target_file"])
        if not package.is_dir() or not target.is_relative_to(package) or not target.is_file():
            raise ValueError(f"{task_id}: missing or out-of-scope sealed target")
        if not is_public_source(source, prefix):
            raise ValueError(f"{task_id}: source tree contains material outside the package")

        grader = SealedGrader(
            _child(root, row["grader_path"]), row["grader_sha256"], row["grader_method"],
            repo, _child(root, row["audit_receipt_path"]), row["audit_receipt_sha256"],
        )
        if grader.path.is_relative_to(source) or grader.receipt.is_relative_to(source):
            raise ValueError(f"{task_id}: private grader or receipt inside the source tree")
        if not grader.method.isidentifier() or not row["description"].strip():
            raise ValueError(f"{task_id}: invalid grader method or public task description")
        if sha256(grader.path) != grader.digest:
            raise ValueError(f"{task_id}: grader digest mismatch")
        if sha256(grader.receipt) != grader.receipt_digest:
            raise ValueError(f"{task_id}: audit receipt digest mismatch")
        receipt = json.loads(grader.receipt.read_text(encoding="utf-8"))
        matches = [entry for entry in receipt["tasks"] if entry["task_id"] == task_id]
        if len(matches) != 1 or receipt["worker_sha256"] != grader.digest:
            raise ValueError(f"{task_id}: audit receipt does not bind this grader and task")
        record = matches[0]
        if (
            record.get("grader_method") != grader.method
            or record.get("source_tree_sha256") != compute_source_tree_sha256(source, (prefix,))
        ):
            raise ValueError(f"{task_id}: receipt does not bind the grader method and baseline source")
        for phase, status, exit_code, revision in (
            ("red", "assertion_failure", 1, commits[0]),
            ("green", "passed", 0, commits[1]),
        ):
            result = record[phase]
            if (
                record.get("verified") is not True or result["status"] != status
                or result["tests_run"] != 1 or result["exit_code"] != exit_code
                or result["revision"] != revision
            ):
                raise ValueError(f"{task_id}: unqualified independent {phase} result")
        tasks[task_id] = CodingTask(
            task_id=task_id, title=task_id, description=row["description"],
            target_file=row["target_file"],
            test_command=(
                "python3", "-I", "-S", "-B", "-c",
                ("from pathlib import Path\nfor p in Path('src').rglob('*.py'):\n"
                 "    compile(p.read_bytes(), str(p), 'exec')"),
            ),
            failing_test_name=grader.method, repo_name=repo, repo_upstream=row["repo_upstream"],
            repo_license=row["repo_license"], repo_commit=commits[0], repo_source=source,
            allowed_source_prefixes=(prefix,), split="holdout", sealed_grader=grader,
        )
    return tasks
