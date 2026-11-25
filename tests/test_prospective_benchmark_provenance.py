"""Comprehensive test suite for Stage 10D.1 prospective benchmark provenance and grader audit.

Verifies:
1. Candidate and local repository provenance (exact 40-character commit SHAs, URLs, licenses).
2. All 20 task specifications across 6 defect taxonomies and 3 task types.
3. Category balance (4, 3, 3, 4, 3, 3 = 20) and task type distribution (4 direct, 14 navigation, 2 recovery-infeasible).
4. Split isolation, holdout purity, and contamination detection.
5. Accurate grader status accounting (4 integrated executable vs 16 candidate pre-registered in prospective set; 6 total in local suite).
6. Red/green test verification for all integrated executable tasks.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tokenpilot.benchmark.tasks import (
    BENCHMARK_TASKS,
    PROSPECTIVE_20_TASK_SPECIFICATIONS,
    PROSPECTIVE_REPOSITORIES,
    RSA_REPO_SOURCE,
    TINYDB_REPO_SOURCE,
    validate_split_isolation,
)


class TestProspectiveBenchmarkProvenance(unittest.TestCase):
    """Audit repository provenance and task specifications for Stage 10D.1."""

    def test_repository_provenance_and_full_sha(self) -> None:
        """Verify candidate repositories have valid licenses, URLs, and exact 40-character SHAs."""
        self.assertEqual(len(PROSPECTIVE_REPOSITORIES), 6)
        expected_repos = {"python-rsa", "tinydb", "click", "marshmallow", "requests", "urllib3"}
        self.assertEqual(set(PROSPECTIVE_REPOSITORIES.keys()), expected_repos)

        sha_regex = re.compile(r"^[0-9a-f]{40}$")
        for repo_name, repo_data in PROSPECTIVE_REPOSITORIES.items():
            self.assertTrue(repo_data["upstream_url"].startswith("https://github.com/"))
            self.assertTrue(sha_regex.match(repo_data["commit"]), f"Repo {repo_name} has invalid SHA: {repo_data['commit']}")
            self.assertIn(repo_data["license"], ("Apache-2.0", "MIT", "BSD-3-Clause"))
            self.assertIn(repo_data["status"], ("integrated_local", "candidate_verified_accessible"))

    def test_prospective_20_tasks_count_and_uniqueness(self) -> None:
        """Verify exactly 20 unique tasks are registered in PROSPECTIVE_20_TASK_SPECIFICATIONS."""
        self.assertEqual(len(PROSPECTIVE_20_TASK_SPECIFICATIONS), 20)
        task_ids = list(PROSPECTIVE_20_TASK_SPECIFICATIONS.keys())
        self.assertEqual(len(set(task_ids)), 20)

    def test_category_taxonomic_distribution(self) -> None:
        """Verify taxonomic distribution across all 6 defect categories matches design."""
        categories: dict[str, int] = {}
        for task in PROSPECTIVE_20_TASK_SPECIFICATIONS.values():
            cat = task["category"]
            categories[cat] = categories.get(cat, 0) + 1

        self.assertEqual(categories.get("boundary_off_by_one"), 4)
        self.assertEqual(categories.get("type_validation"), 3)
        self.assertEqual(categories.get("state_mutation_lease_leak"), 3)
        self.assertEqual(categories.get("contract_interface_incompatibility"), 4)
        self.assertEqual(categories.get("configuration_parsing_edge_cases"), 3)
        self.assertEqual(categories.get("resource_teardown_cleanup"), 3)
        self.assertEqual(sum(categories.values()), 20)

    def test_task_type_distribution(self) -> None:
        """Verify distribution across direct-file, navigation-sensitive, and recovery-infeasible types."""
        types: dict[str, int] = {}
        for task in PROSPECTIVE_20_TASK_SPECIFICATIONS.values():
            tt = task["task_type"]
            types[tt] = types.get(tt, 0) + 1

        self.assertEqual(types.get("direct_file_control"), 4)
        self.assertEqual(types.get("navigation_sensitive"), 14)
        self.assertEqual(types.get("recovery_infeasible_control"), 2)
        self.assertEqual(sum(types.values()), 20)

    def test_split_isolation_and_holdout_purity(self) -> None:
        """Verify holdout tasks have zero prior exposure and barred tasks are excluded from holdout."""
        tasks = list(PROSPECTIVE_20_TASK_SPECIFICATIONS.values())
        violations = validate_split_isolation(tasks, allow_legacy=True)
        self.assertEqual(violations, [], f"Split isolation violations detected: {violations}")

        splits: dict[str, int] = {}
        for t in tasks:
            s = t["split"]
            splits[s] = splits.get(s, 0) + 1
            if s == "holdout":
                exposures = t.get("prior_evaluation_exposure", ())
                self.assertEqual(exposures, (), f"Holdout task '{t['task_id']}' has prior exposure: {exposures}")
                self.assertNotIn(t["task_id"], ("rsa-int2bytes-fill-size", "rsa-assert-int-bool"))

        self.assertEqual(splits.get("development"), 6)
        self.assertEqual(splits.get("validation"), 6)
        self.assertEqual(splits.get("holdout"), 8)
        self.assertEqual(sum(splits.values()), 20)

    def test_observed_tinydb_task_cannot_be_relabelled_as_holdout(self) -> None:
        from tokenpilot.benchmark.tasks import get_task_by_id

        task_id = "tinydb-queries-matches-flags"
        self.assertEqual(
            get_task_by_id(task_id).prior_evaluation_exposure,
            ("stage10b_development_pilot_run",),
        )
        violations = validate_split_isolation([{"task_id": task_id, "split": "holdout"}])
        self.assertEqual(len(violations), 1)
        self.assertIn("stage10b_development_pilot_run", violations[0])

    def test_revised_catalog_uses_runtime_cases_and_quarantines_unsound_tasks(self) -> None:
        from tokenpilot.benchmark.prospective_checks import GRADERS
        from tokenpilot.benchmark.tasks import PROSPECTIVE_TASK_SPECIFICATIONS_V2

        revised = PROSPECTIVE_TASK_SPECIFICATIONS_V2
        self.assertEqual(len(revised), 19)
        self.assertEqual(len(GRADERS), 8)
        self.assertEqual(len([t for t in revised.values() if t["split"] == "holdout"]), 7)
        self.assertEqual(validate_split_isolation(list(revised.values())), [])
        self.assertEqual(revised["requests-redirect-history-cycle"]["split"], "validation")
        for task_id, method in GRADERS.items():
            with self.subTest(task_id=task_id):
                self.assertEqual(revised[task_id]["failing_test_name"], method)
                self.assertEqual(revised[task_id]["grader_status"], "offline_audit_only")
                self.assertEqual(revised[task_id]["test_command"], ())
        for task_id in ("requests-headers-mutability", "requests-session-hooks-copy"):
            with self.subTest(task_id=task_id):
                self.assertIn(task_id, PROSPECTIVE_20_TASK_SPECIFICATIONS)
                self.assertNotIn(task_id, revised)
                self.assertTrue(validate_split_isolation([{"task_id": task_id, "split": "holdout"}]))

    def test_commit_and_parent_commit_provenance(self) -> None:
        """Verify all tasks define verified 40-character commit and parent_commit hashes."""
        sha_regex = re.compile(r"^[0-9a-f]{40}$")
        for task_id, task in PROSPECTIVE_20_TASK_SPECIFICATIONS.items():
            commit = task["commit"]
            parent = task["parent_commit"]
            issue_pr = task["issue_or_pr"]

            self.assertTrue(sha_regex.match(commit), f"Task '{task_id}' has invalid commit SHA: {commit}")
            self.assertTrue(sha_regex.match(parent), f"Task '{task_id}' has invalid parent commit SHA: {parent}")
            self.assertNotEqual(commit, parent, f"Task '{task_id}' commit and parent_commit must differ")
            self.assertTrue(len(issue_pr.strip()) > 0, f"Task '{task_id}' missing issue/PR provenance")

    def test_threat_model_no_solution_leakage_in_descriptions(self) -> None:
        """Verify that navigation-sensitive tasks do not disclose target_file in their description."""
        for task_id, task in PROSPECTIVE_20_TASK_SPECIFICATIONS.items():
            if task["task_type"] == "navigation_sensitive":
                target_file = task["target_file"]
                desc = task["defect_description"]
                self.assertNotIn(
                    target_file,
                    desc,
                    f"Navigation-sensitive task '{task_id}' leaks target_file '{target_file}' in description!",
                )

    def test_grader_status_accounting(self) -> None:
        """Verify exact accounting of executable integrated graders vs candidate pre-registered specifications."""
        graders: dict[str, int] = {}
        for task in PROSPECTIVE_20_TASK_SPECIFICATIONS.values():
            status = task["grader_status"]
            graders[status] = graders.get(status, 0) + 1

        # Exactly 4 integrated executable tasks in the prospective 20 set
        self.assertEqual(graders.get("integrated_executable"), 4)
        # Exactly 16 candidate pre-registered tasks
        self.assertEqual(graders.get("candidate_preregistered"), 16)

        # In the local repository suite (BENCHMARK_TASKS), exactly 6 tasks have verified test suites
        self.assertEqual(len(BENCHMARK_TASKS), 6)

    def test_integrated_graders_red_green_verification(self) -> None:
        """Verify all 4 prospective integrated tasks fail (RED) unpatched and pass (GREEN) with reference repair."""
        integrated_ids = [
            t["task_id"]
            for t in PROSPECTIVE_20_TASK_SPECIFICATIONS.values()
            if t["grader_status"] == "integrated_executable"
        ]
        self.assertEqual(len(integrated_ids), 4)

        # 1. Verify RED state on clean unpatched local checkout
        red_tasks = [
            (RSA_REPO_SOURCE, ["python3", "-m", "unittest", "tests.test_integers", "-k", "test_assert_int_rejects_bool"]),
            (RSA_REPO_SOURCE, ["python3", "-m", "unittest", "tests.test_common", "-k", "test_byte_size_rejects_negative"]),
            (RSA_REPO_SOURCE, ["python3", "-m", "unittest", "tests.test_transform", "-k", "test_raises_ValueError_when_negative_fill_size"]),
            (TINYDB_REPO_SOURCE, ["python3", "-m", "unittest", "tests.test_queries", "-k", "test_matches_query_hash_includes_flags"]),
        ]
        for cwd, cmd in red_tasks:
            proc = subprocess.run(
                cmd,
                check=False,
                cwd=str(cwd),
                env={"PYTHONPATH": str(cwd), "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            self.assertEqual(proc.returncode, 1, f"Unexpected RED exit code: {proc.stderr}")
            self.assertRegex(proc.stderr, r"Ran 1 test in")
            self.assertRegex(proc.stderr, r"FAILED \(failures=1\)")
            self.assertNotIn("ImportError", proc.stderr)
            self.assertNotIn("ModuleNotFoundError", proc.stderr)

        # 2. Verify GREEN state when reference fix is applied in a temporary workspace
        with tempfile.TemporaryDirectory() as td_rsa, tempfile.TemporaryDirectory() as td_tinydb:
            rsa_copy = Path(td_rsa)
            tinydb_copy = Path(td_tinydb)
            shutil.copytree(RSA_REPO_SOURCE, rsa_copy, dirs_exist_ok=True)
            shutil.copytree(TINYDB_REPO_SOURCE, tinydb_copy, dirs_exist_ok=True)

            # Apply reference fixes
            # rsa-assert-int-bool
            core_file = rsa_copy / "rsa" / "core.py"
            core_file.write_text(
                core_file.read_text(encoding="utf-8").replace(
                    "def assert_int(var: int, name: str) -> None:\n    if isinstance(var, int):",
                    "def assert_int(var: int, name: str) -> None:\n    if isinstance(var, bool):\n        raise TypeError('bool not int')\n    if isinstance(var, int):",
                ),
                encoding="utf-8",
            )
            # rsa-byte-size-negative
            common_file = rsa_copy / "rsa" / "common.py"
            common_file.write_text(
                common_file.read_text(encoding="utf-8").replace(
                    "def byte_size(number: int) -> int:\n",
                    "def byte_size(number: int) -> int:\n    if number < 0:\n        raise ValueError('Negative number')\n",
                ),
                encoding="utf-8",
            )
            # rsa-int2bytes-fill-size
            tf_file = rsa_copy / "rsa" / "transform.py"
            tf_file.write_text(
                tf_file.read_text(encoding="utf-8").replace(
                    "def int2bytes(number: int, fill_size: int = 0) -> bytes:\n",
                    "def int2bytes(number: int, fill_size: int = 0) -> bytes:\n    if fill_size is not None and fill_size < 0:\n        raise ValueError('Negative fill_size')\n",
                ),
                encoding="utf-8",
            )
            # tinydb-queries-matches-flags
            q_file = tinydb_copy / "tinydb" / "queries.py"
            q_file.write_text(
                q_file.read_text(encoding="utf-8").replace(
                    "        return self._generate_test(test, ('matches', self._path, regex))",
                    "        return self._generate_test(test, ('matches', self._path, regex, flags))",
                ),
                encoding="utf-8",
            )

            green_tasks = [
                (rsa_copy, ["python3", "-m", "unittest", "tests.test_integers", "-k", "test_assert_int_rejects_bool"]),
                (rsa_copy, ["python3", "-m", "unittest", "tests.test_common", "-k", "test_byte_size_rejects_negative"]),
                (rsa_copy, ["python3", "-m", "unittest", "tests.test_transform", "-k", "test_raises_ValueError_when_negative_fill_size"]),
                (tinydb_copy, ["python3", "-m", "unittest", "tests.test_queries", "-k", "test_matches_query_hash_includes_flags"]),
            ]
            for cwd, cmd in green_tasks:
                proc = subprocess.run(
                    cmd,
                    check=False,
                    cwd=str(cwd),
                    env={"PYTHONPATH": str(cwd), "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )
                self.assertEqual(proc.returncode, 0, f"Command {cmd} failed on patched repo (expected GREEN): {proc.stderr}")
                self.assertRegex(proc.stderr, r"Ran 1 test in")
                self.assertRegex(proc.stderr, r"\bOK\b")


if __name__ == "__main__":
    unittest.main()
