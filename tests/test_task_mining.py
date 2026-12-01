"""Stage 11C task mining on a local fixture repository (no network, own code only)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tokenpilot.benchmark.mining import (
    CATALOG_SCHEMA,
    RepoSpec,
    assign_splits,
    changed_unittest_ids,
    load_catalog,
    materialize,
    mine_repo,
    mined_coding_tasks,
    test_command,
    tree_sha256,
    verify_snapshot,
    write_catalog,
)

CORE_V1 = "def clamp(x, low, high):\n    return max(low, x)\n"
CORE_V2 = "def clamp(x, low, high):\n    return max(low, min(x, high))\n"
TEST_V1 = (
    "import unittest\nfrom mypkg.core import clamp\n\n\n"
    "class ClampTests(unittest.TestCase):\n"
    "    def test_low(self):\n        self.assertEqual(clamp(-1, 0, 5), 0)\n"
)
TEST_V2 = TEST_V1 + "\n    def test_high(self):\n        self.assertEqual(clamp(9, 0, 5), 5)\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for path, text in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class MiningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.origin = root / "origin"
        cls.origin.mkdir()
        _git(cls.origin, "init", "-q")
        cls.base = _commit(cls.origin, {"mypkg/__init__.py": "", "mypkg/core.py": CORE_V1,
                                        "tests/__init__.py": "", "tests/test_core.py": TEST_V1}, "init")
        cls.fix = _commit(cls.origin, {"mypkg/core.py": CORE_V2, "tests/test_core.py": TEST_V2,
                                       "CHANGES.rst": "clamp fix\n"}, "Fix clamp upper bound")
        _commit(cls.origin, {"mypkg/core.py": CORE_V2 + "\n# refactor\n"}, "Refactor without tests")
        _commit(cls.origin, {"setup.cfg": "[x]\n", "mypkg/core.py": CORE_V2 + "\n# r2\n",
                             "tests/test_core.py": TEST_V2 + "\n"}, "Build change is rejected")
        cls.spec = RepoSpec("fixture", str(cls.origin), "MIT", ("mypkg",))
        cls.cache = root / "cache"
        cls.found = mine_repo(cls.spec, cls.cache, max_commits=50)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_only_the_verified_fix_is_mined(self) -> None:
        self.assertEqual([c.fix_commit for c in self.found], [self.fix])
        candidate = self.found[0]
        self.assertEqual(candidate.parent_commit, self.base)
        self.assertEqual(candidate.test_ids, ["tests.test_core.ClampTests.test_high"])
        self.assertEqual(candidate.source_files, ["mypkg/core.py"])
        self.assertEqual((candidate.red_outcome, candidate.green_outcome), ("failed", "passed"))
        self.assertEqual(candidate.upstream_subject, "Fix clamp upper bound")

    def test_snapshot_is_parent_source_with_fix_tests(self) -> None:
        candidate = self.found[0]
        with tempfile.TemporaryDirectory() as tmp:
            digest = materialize(self.cache / "fixture", candidate, Path(tmp) / "ws")
            ws = Path(tmp) / "ws"
            self.assertEqual((ws / "mypkg/core.py").read_text(), CORE_V1)
            self.assertEqual((ws / "tests/test_core.py").read_text(), TEST_V2)
            self.assertEqual(digest, candidate.snapshot_sha256)
            self.assertEqual(tree_sha256(ws), digest)

    def test_catalog_round_trip_and_repo_disjoint_holdout(self) -> None:
        assign_splits(self.found, holdout_repos=["fixture"])
        self.assertEqual(self.found[0].split, "holdout")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            write_catalog(path, self.found, [self.spec], holdout_repos=["fixture"], python_version="3.x")
            data = load_catalog(path)
        self.assertEqual(data["schema"], CATALOG_SCHEMA)
        self.assertEqual(data["tasks"][0]["task_id"], f"fixture-{self.fix[:10]}")
        with self.assertRaises(ValueError):
            path2 = Path(tempfile.mkdtemp()) / "bad.json"
            path2.write_text(json.dumps({"schema": "x"}))
            load_catalog(path2)

    def test_catalog_entries_become_runnable_coding_tasks(self) -> None:
        assign_splits(self.found, holdout_repos=[])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = root / "catalog.json"
            write_catalog(catalog, self.found, [self.spec], holdout_repos=[], python_version="3.x")
            snapshots = root / "snapshots"
            self.assertEqual(mined_coding_tasks(catalog, snapshots), [])
            entry = self.found[0]
            materialize(self.cache / "fixture", entry, snapshots / entry.task_id)
            self.assertTrue(verify_snapshot(snapshots / entry.task_id, entry.snapshot_sha256))
            (task,) = mined_coding_tasks(catalog, snapshots)
            self.assertEqual(task.task_id, entry.task_id)
            self.assertEqual(task.repo_commit, self.base)
            self.assertEqual(task.allowed_source_prefixes, ("mypkg",))
            self.assertIn("tests.test_core.ClampTests.test_high", task.description)
            self.assertNotIn("upper bound", task.description)  # the commit subject is not shown
            proc = subprocess.run(list(task.test_command), cwd=task.repo_source, capture_output=True, check=False)
            self.assertNotEqual(proc.returncode, 0)

    def test_changed_unittest_ids_ignores_plain_functions(self) -> None:
        source = "import unittest\n\ndef test_plain():\n    pass\n\nclass T(unittest.TestCase):\n    def test_a(self):\n        pass\n"
        self.assertEqual(changed_unittest_ids("tests/test_x.py", source, {3, 7, 8}), ["tests.test_x.T.test_a"])

    def test_src_layout_command(self) -> None:
        command = test_command(RepoSpec("x", "u", "MIT", ("src/x",), "src"), ["tests.t.C.test_a"])
        self.assertEqual(command[:2], ["python3", "-c"])
        self.assertIn("sys.path.insert(0, 'src')", command[2])
        self.assertEqual(command[-1], "tests.t.C.test_a")



class BoundedReadTests(unittest.TestCase):
    def test_reads_are_capped_with_a_continuation_hint(self) -> None:
        from tokenpilot.ollama_agent import CodingToolExecutor

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "big.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 401)))
            executor = CodingToolExecutor(Path(tmp), ["python3", "-c", "pass"])
            self.assertEqual(executor.execute("read_file", {"path": "big.py"})["end_line"], 400)
            executor.max_read_lines = 150
            first = executor.execute("read_file", {"path": "big.py"})
            self.assertEqual((first["start_line"], first["end_line"], first["next_start_line"]), (1, 150, 151))
            self.assertTrue(first["truncated"])
            self.assertEqual(first["content"].count("\n"), 150)
            tail = executor.execute("read_file", {"path": "big.py", "start_line": 390})
            self.assertEqual((tail["end_line"], "truncated" in tail), (400, False))


class FileHintTests(unittest.TestCase):
    def test_hint_only_for_hint_arm_and_mined_tasks(self) -> None:
        from types import SimpleNamespace

        from tokenpilot.benchmark.runner import _task_description

        mined = SimpleNamespace(description="These tests fail.", task_type="test_driven_repair", target_file="pkg/core.py")
        hand = SimpleNamespace(description="Fix x.", task_type="navigation_sensitive", target_file="a.py")
        self.assertEqual(_task_description(mined, "baseline"), "These tests fail.")
        self.assertEqual(_task_description(mined, "baseline_file_hint"), "These tests fail. The code to fix is in pkg/core.py.")
        self.assertEqual(_task_description(hand, "baseline_file_hint"), "Fix x.")


class LocalizerHintTests(unittest.TestCase):
    def test_hint_only_for_localizer_arm(self) -> None:
        from types import SimpleNamespace

        from tokenpilot.benchmark.runner import _task_description

        mined = SimpleNamespace(description="These tests fail.", task_type="test_driven_repair", target_file="pkg/core.py")
        hint = "The failing tests most likely exercise code in pkg/core.py."
        self.assertEqual(_task_description(mined, "baseline", hint), "These tests fail.")
        self.assertEqual(_task_description(mined, "baseline_localizer_hint", hint), f"These tests fail. {hint}")
        self.assertEqual(_task_description(mined, "baseline_localizer_hint", ""), "These tests fail.")

    def test_failing_test_ids_from_command(self) -> None:
        from types import SimpleNamespace

        from tokenpilot.benchmark.runner import _failing_test_ids

        task = SimpleNamespace(test_command=("python3", "-c", "import sys; x = 1", "tests.test_a.T.test_x",
                                             "tests.test_a.T.test_y"))
        self.assertEqual(_failing_test_ids(task), ["tests.test_a.T.test_x", "tests.test_a.T.test_y"])

    def test_localizer_hint_uses_workspace_and_tests_only(self) -> None:
        import tempfile
        from types import SimpleNamespace

        from tokenpilot.benchmark.runner import _localizer_hint

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            (ws / "pkg").mkdir(parents=True)
            (ws / "tests").mkdir()
            (ws / "pkg" / "__init__.py").write_text("from .core import double\n")
            (ws / "pkg" / "core.py").write_text("def double(x):\n    return x + x + 1\n")
            (ws / "tests" / "__init__.py").write_text("")
            (ws / "tests" / "test_core.py").write_text(
                "import unittest\nimport pkg\n\n\nclass DoubleTests(unittest.TestCase):\n"
                "    def test_double(self):\n        self.assertEqual(pkg.double(2), 4)\n")
            command = ("python3", "-c",
                       "import sys, unittest; unittest.main(module=None, argv=['unittest', *sys.argv[1:]])",
                       "tests.test_core.DoubleTests.test_double")
            task = SimpleNamespace(test_command=command, allowed_source_prefixes=("pkg",))
            info = _localizer_hint(task, ws)
        self.assertEqual(info["top_file"], "pkg/core.py")
        self.assertIn("`double`", info["hint"])
        self.assertGreaterEqual(info["overhead_ms"], 0.0)


class MinedProtocolTests(unittest.TestCase):
    def test_factory_rejects_holdout_and_filters_split(self) -> None:
        from types import SimpleNamespace

        from tokenpilot.benchmark.protocol import create_stage11c_mined_baseline_protocol

        tasks = [SimpleNamespace(split="holdout")]
        with self.assertRaises(ValueError):
            create_stage11c_mined_baseline_protocol("0" * 64, tasks, split="holdout")
        with self.assertRaises(ValueError):
            create_stage11c_mined_baseline_protocol("0" * 64, tasks, split="validation")
        with self.assertRaises(ValueError):
            create_stage11c_mined_baseline_protocol("short", tasks)
        with self.assertRaises(ValueError):
            create_stage11c_mined_baseline_protocol("0" * 64, tasks, split="validation", confirmatory=True)

    def test_confirmatory_factory_builds_holdout_protocol(self) -> None:
        from pathlib import Path as _P

        from tokenpilot.benchmark.mining import mined_coding_tasks
        from tokenpilot.benchmark.protocol import create_stage11c_mined_baseline_protocol

        root = _P(__file__).resolve().parents[1]
        tasks = mined_coding_tasks(root / "benchmarks/tasks/mined_catalog.json", root / ".tokenpilot/task-snapshots")
        if not [t for t in tasks if t.split == "holdout"]:
            self.skipTest("mined snapshots not materialized")
        proto = create_stage11c_mined_baseline_protocol(
            "0" * 64, tasks, split="holdout", max_turns=20, confirmatory=True,
            conditions=("baseline", "baseline_localizer_hint"),
        ).to_dict()
        self.assertEqual({t["split"] for t in proto["tasks"]}, {"holdout"})
        self.assertEqual(len(proto["execution_order"]), 90)

    def test_repetitions_balance_positions(self) -> None:
        from collections import Counter
        from pathlib import Path as _P

        from tokenpilot.benchmark.mining import mined_coding_tasks
        from tokenpilot.benchmark.protocol import create_stage11c_mined_baseline_protocol

        root = _P(__file__).resolve().parents[1]
        tasks = mined_coding_tasks(root / "benchmarks/tasks/mined_catalog.json", root / ".tokenpilot/task-snapshots")
        if not [t for t in tasks if t.split == "validation"]:
            self.skipTest("mined snapshots not materialized")
        proto = create_stage11c_mined_baseline_protocol(
            "0" * 64, tasks, max_turns=20, conditions=("baseline", "guarded_early_stop_v2"), repetitions=2,
        ).to_dict()
        order = proto["execution_order"]
        self.assertEqual(len(order), 188)
        self.assertTrue(proto["protocol_id"].endswith("-rep2"))
        positions: Counter[str] = Counter()
        for index, (_task, condition, _rep) in enumerate(order):
            positions[condition] += index
        self.assertEqual(positions["baseline"], positions["guarded_early_stop_v2"])
        self.assertEqual(order[94][2], 2)
        self.assertEqual(order[94][:2], order[93][:2])  # second repetition starts with the reversed last attempt


@unittest.skipUnless(__import__("tokenpilot.sandbox", fromlist=["x"]).sandbox_available(), "needs sandbox-exec")
class SandboxTests(unittest.TestCase):
    def test_executor_sandbox_blocks_writes_outside_workspace(self) -> None:
        import sys as _sys

        from tokenpilot.ollama_agent import CodingToolExecutor

        probe = Path.home() / f"aurolio-sandbox-probe-{id(self)}"
        script = f"open({str(probe)!r}, 'w').write('x')"
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as scratch:
            executor = CodingToolExecutor(Path(tmp), ["python3", "-c", script])
            executor.sandbox_tests = True
            executor.sandbox_tmp = Path(scratch)
            try:
                result = executor.execute("run_tests", {})
                self.assertEqual(result["status"], "failed")
                self.assertFalse(probe.exists())
                (Path(tmp) / "inside.py").write_text("x = 1\n")
                executor.allowlisted_test_command = ("python3", "-c", "open('ok.txt', 'w').write('x')")
                self.assertEqual(executor.execute("run_tests", {})["status"], "passed")
                self.assertTrue((Path(tmp) / "ok.txt").exists())
                self.assertNotEqual(_sys.executable, "")
            finally:
                probe.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
