"""Offline regression tests for the prospective upstream grader audit."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path

from tokenpilot.benchmark.prospective_audit import classify_check, verify_first_parent


class CheckOutcomeTests(unittest.TestCase):
    def test_only_one_executed_assertion_failure_is_red(self):
        failed = "\nRan 1 test in 0.001s\n\nFAILED (failures=1)\n"
        self.assertEqual(classify_check(1, failed), "assertion_failure")
        for outcome in (
            failed.replace("failures=1", "errors=1"),
            failed.replace("Ran 1 test", "Ran 0 tests"),
            failed.replace("Ran 1 test", "Ran 2 tests"),
            failed.replace("failures=1", "failures=1, errors=1"),
        ):
            with self.subTest(outcome=outcome):
                self.assertEqual(classify_check(1, outcome), "invalid")
        self.assertEqual(classify_check(0, failed), "invalid")

    def test_skipped_or_empty_results_are_not_green(self):
        success = "\nRan 1 test in 0.001s\n\nOK\n"
        self.assertEqual(classify_check(0, success), "passed")
        self.assertEqual(classify_check(0, success.replace("OK", "OK (skipped=1)")), "invalid")
        self.assertEqual(classify_check(0, success.replace("Ran 1 test", "Ran 0 tests")), "invalid")
        self.assertEqual(classify_check(1, success), "invalid")


class FirstParentTests(unittest.TestCase):
    def test_existing_commit_must_be_the_actual_first_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE
                ).strip()

            git("init", "-q")
            git("config", "user.name", "Audit Fixture")
            git("config", "user.email", "audit@example.invalid")
            git("config", "commit.gpgsign", "false")
            commits = []
            for name in ("root", "parent", "fix"):
                git("commit", "-qm", name, "--allow-empty")
                commits.append(git("rev-parse", "HEAD"))
            root, parent, fix = commits
            verify_first_parent(repo, fix, parent)
            with self.assertRaisesRegex(ValueError, "first parent"):
                verify_first_parent(repo, fix, root)


class AuditCommandTests(unittest.TestCase):
    def test_primary_cli_reports_missing_cache_as_failed_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable, "-m", "tokenpilot.cli", "audit-graders",
                    "--repo-cache", directory, "click-choice-normalization",
                ],
                capture_output=True, text=True, check=False, timeout=10,
            )
        self.assertEqual(result.returncode, 1, result.stderr)
        (task,) = json.loads(result.stdout)["tasks"]
        self.assertFalse(task["verified"])
        self.assertIn("click", task["error"])
        self.assertNotIn("green", task)

    def test_requests_ignores_metadata_from_parent_only_pythonpath(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = root / "venv"
            venv.EnvBuilder().create(environment)
            python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            for name in ("certifi", "charset_normalizer", "idna", "urllib3"):
                metadata = root / f"{name}-999.0.dist-info"
                metadata.mkdir()
                (metadata / "METADATA").write_text(
                    f"Name: {name}\nVersion: 999.0\n", encoding="utf-8"
                )
            source = Path(__file__).resolve().parents[1] / "src"
            result = subprocess.run(
                [
                    str(python), "-m", "tokenpilot.benchmark.prospective_audit",
                    "--repo-cache", directory, "requests-encode-files-getattr",
                ],
                env={**os.environ, "PYTHONPATH": os.pathsep.join((str(source), str(root)))},
                capture_output=True, text=True, check=False, timeout=10,
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Requests grader dependency missing: certifi", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_holdout_task_is_rejected_before_repository_access(self):
        result = subprocess.run(
            [
                sys.executable, "-m", "tokenpilot.benchmark.prospective_audit",
                "--repo-cache", "/nonexistent-aurolio-cache", "marshmallow-email-idn",
            ],
            capture_output=True, text=True, check=False, timeout=10,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("no development or validation grader", result.stderr)
        self.assertNotIn("No such file", result.stderr)


if __name__ == "__main__":
    unittest.main()
