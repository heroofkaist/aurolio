"""Tests for the coding benchmark suite, task definitions, and comparison runner."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import httpx2

from tokenpilot.benchmark.runner import (
    BenchmarkRunner,
    prepare_benchmark_workspace,
)
from tokenpilot.benchmark.tasks import (
    BENCHMARK_REPO_COMMIT,
    BENCHMARK_REPO_LICENSE,
    BENCHMARK_REPO_NAME,
    BENCHMARK_REPO_UPSTREAM,
    BENCHMARK_TASKS,
    DEFAULT_REPO_SOURCE,
    TASK_ASSERT_INT,
    get_task_by_id,
)
from tokenpilot.ollama_agent import OllamaAgentConfig


class BenchmarkTasksAndProvenanceTests(unittest.TestCase):
    def test_provenance_metadata(self) -> None:
        self.assertEqual(BENCHMARK_REPO_NAME, "python-rsa")
        self.assertEqual(BENCHMARK_REPO_UPSTREAM, "https://github.com/sybrenstuvel/python-rsa")
        self.assertEqual(BENCHMARK_REPO_COMMIT, "42b0e14ffbeeb9d99d1037e6440a2cc61780e4ea")
        self.assertEqual(BENCHMARK_REPO_LICENSE, "Apache-2.0")

    def test_tasks_are_unique_and_defined(self) -> None:
        self.assertEqual(len(BENCHMARK_TASKS), 3)
        task_ids = [t.task_id for t in BENCHMARK_TASKS]
        self.assertEqual(len(set(task_ids)), 3)
        self.assertIn("rsa-assert-int-bool", task_ids)
        self.assertIn("rsa-byte-size-negative", task_ids)
        self.assertIn("rsa-int2bytes-fill-size", task_ids)

        for task in BENCHMARK_TASKS:
            self.assertTrue(task.title.strip())
            self.assertTrue(task.description.strip())
            self.assertTrue(task.target_file.endswith(".py"))
            self.assertGreater(len(task.test_command), 0)

        # Lookup by ID
        self.assertEqual(get_task_by_id("rsa-assert-int-bool"), TASK_ASSERT_INT)
        with self.assertRaises(KeyError):
            get_task_by_id("nonexistent-task")

    def test_baseline_repo_fails_all_tasks_before_fix(self) -> None:
        self.assertTrue(DEFAULT_REPO_SOURCE.is_dir())
        env = {
            "PYTHONPATH": str(DEFAULT_REPO_SOURCE),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for task in BENCHMARK_TASKS:
            proc = subprocess.run(
                list(task.test_command),
                check=False,
                cwd=str(DEFAULT_REPO_SOURCE),
                env=env,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            # Before the fix, the specific failing test must fail
            self.assertNotEqual(
                proc.returncode,
                0,
                f"Task {task.task_id} unexpectedly passed before fix!",
            )


class BenchmarkRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.td_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_prepare_workspace_conditions(self) -> None:
        # 1. Baseline
        base_ws = self.td_path / "base"
        prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, base_ws, "baseline")
        self.assertTrue((base_ws / "rsa" / "core.py").is_file())
        self.assertFalse((base_ws / "CATALOG.md").exists())

        # 2. Static
        static_ws = self.td_path / "static"
        prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, static_ws, "static")
        self.assertTrue((static_ws / "CATALOG.md").is_file())
        catalog_text = (static_ws / "CATALOG.md").read_text(encoding="utf-8")
        self.assertIn("Repository Navigation Catalog", catalog_text)
        self.assertIn("rsa/core.py", catalog_text)
        self.assertIn("assert_int", catalog_text)

        # 3. TokenPilot
        tp_ws = self.td_path / "tp"
        prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, tp_ws, "tokenpilot")
        self.assertTrue((tp_ws / "CATALOG.md").is_file())

    def test_runner_three_arm_comparison_with_mock(self) -> None:
        call_count = 0

        def mock_agent_responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            call_count += 1
            # Mock agent immediately calls run_tests
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "Running test.",
                        "tool_calls": [
                            {
                                "id": f"call_{call_count}",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": {},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 80,
                    "prompt_eval_cached_count": 40,
                    "eval_count": 10,
                    "total_duration": 200_000_000,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_agent_responder))
        config = OllamaAgentConfig(max_turns=2, allow_local_inference=True)

        # Run 1 task to keep test fast
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
        )

        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
            optimization_overhead_tokens=150,
            optimization_overhead_ms=500.0,
        )

        self.assertEqual(report.model, "qwen3:4b")
        self.assertIn("baseline", report.conditions)
        self.assertIn("static", report.conditions)
        self.assertIn("tokenpilot", report.conditions)

        base_summary = report.conditions["baseline"]
        self.assertEqual(base_summary.tasks_attempted, 1)
        self.assertEqual(base_summary.external_api_billing_usd, "0.00")
        self.assertEqual(report.optimization_overhead["external_api_billing_usd"], "0.00")
        self.assertEqual(report.optimization_overhead["researcher_and_screening_tokens"], 150)

        # Serialize to dict / json
        as_dict = report.to_dict()
        self.assertIsInstance(json.dumps(as_dict), str)
        client.close()


if __name__ == "__main__":
    unittest.main()
