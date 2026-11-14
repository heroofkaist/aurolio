"""Tests for the coding benchmark suite, task definitions, and comparison runner."""
from __future__ import annotations

import json
import os
import shutil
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
from tokenpilot.optimization.candidates import Candidate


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
            self.assertTrue(task.initial_failure_reason.strip())
            self.assertTrue(task.reference_fix_description.strip())
            self.assertTrue(task.provenance.strip())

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


    def test_reference_fix_passes_all_tasks(self) -> None:
        env = {
            "PYTHONPATH": str(DEFAULT_REPO_SOURCE),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with tempfile.TemporaryDirectory() as td:
            repo_copy = Path(td)
            shutil.copytree(DEFAULT_REPO_SOURCE, repo_copy, dirs_exist_ok=True)
            env["PYTHONPATH"] = str(repo_copy)

            # Reference fix 1: rsa/core.py (reject bool in assert_int)
            core_file = repo_copy / "rsa" / "core.py"
            core_text = core_file.read_text(encoding="utf-8")
            core_fixed = core_text.replace(
                "def assert_int(var: int, name: str) -> None:\n    if isinstance(var, int):",
                "def assert_int(var: int, name: str) -> None:\n    if isinstance(var, bool):\n        raise TypeError('bool not int')\n    if isinstance(var, int):",
            )
            core_file.write_text(core_fixed, encoding="utf-8")

            # Reference fix 2: rsa/common.py (reject negative in byte_size)
            common_file = repo_copy / "rsa" / "common.py"
            common_text = common_file.read_text(encoding="utf-8")
            common_fixed = common_text.replace(
                "def byte_size(number: int) -> int:\n",
                "def byte_size(number: int) -> int:\n    if number < 0:\n        raise ValueError('Negative number')\n",
            )
            common_file.write_text(common_fixed, encoding="utf-8")

            # Reference fix 3: rsa/transform.py (reject negative fill_size)
            tf_file = repo_copy / "rsa" / "transform.py"
            tf_text = tf_file.read_text(encoding="utf-8")
            tf_fixed = tf_text.replace(
                "def int2bytes(number: int, fill_size: int = 0) -> bytes:\n",
                "def int2bytes(number: int, fill_size: int = 0) -> bytes:\n    if fill_size is not None and fill_size < 0:\n        raise ValueError('Negative fill_size')\n",
            )
            tf_file.write_text(tf_fixed, encoding="utf-8")

            for task in BENCHMARK_TASKS:
                proc = subprocess.run(
                    list(task.test_command),
                    check=False,
                    cwd=str(repo_copy),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Task {task.task_id} failed with reference fix: {proc.stderr}",
                )


class BenchmarkRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.td_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_prepare_workspace_conditions(self) -> None:
        # 1. Baseline: pure repo, no navigation or catalog files
        base_ws = self.td_path / "base"
        prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, base_ws, "baseline")
        self.assertTrue((base_ws / "rsa" / "core.py").is_file())
        self.assertFalse((base_ws / "CATALOG.md").exists())
        self.assertFalse((base_ws / "NAVIGATION.md").exists())

        # 2. Static: metadata catalog
        static_ws = self.td_path / "static"
        prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, static_ws, "static")
        self.assertTrue((static_ws / "CATALOG.md").is_file())
        self.assertFalse((static_ws / "NAVIGATION.md").exists())
        catalog_text = (static_ws / "CATALOG.md").read_text(encoding="utf-8")
        self.assertIn("Repository Navigation Catalog", catalog_text)
        self.assertIn("rsa/core.py", catalog_text)
        self.assertIn("assert_int", catalog_text)

        # 3. Static navigation map fallback
        fallback_ws = self.td_path / "fallback"
        prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, fallback_ws, "static_navigation_map")
        self.assertTrue((fallback_ws / "NAVIGATION.md").is_file())

        # 4. TokenPilot without candidate raises ValueError (Gate B enforcement)
        tp_ws = self.td_path / "tp"
        with self.assertRaises(ValueError):
            prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, tp_ws, "tokenpilot")

        # 5. TokenPilot with candidate renders correctly
        candidate = Candidate(
            candidate_id="cand-1",
            parent_hash="p1",
            transform="navigation_map",
            parameters={"match_policy": "all"},
            artifact_hash="hash1",
            artifact_payload={},
            evidence_event_ids=("e1",),
        )
        prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, tp_ws, "tokenpilot", selected_candidate=candidate)
        self.assertTrue((tp_ws / "NAVIGATION.md").is_file())
        self.assertFalse((tp_ws / "CATALOG.md").exists())
        nav_text = (tp_ws / "NAVIGATION.md").read_text(encoding="utf-8")
        self.assertIn("Repository Navigation Map", nav_text)
        self.assertIn("Term Postings", nav_text)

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

        mock_candidate = Candidate(
            candidate_id="cand-1",
            parent_hash="p1",
            transform="navigation_map",
            parameters={"match_policy": "all"},
            artifact_hash="hash1",
            artifact_payload={},
            evidence_event_ids=("e1",),
        )

        # Run 1 task to keep test fast
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
        )

        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
            selected_candidate=mock_candidate,
            optimization_overhead_tokens=150,
            optimization_overhead_ms=500.0,
            optimization_measured=True,
        )

        self.assertEqual(report.model, "qwen3:4b")
        self.assertIn("baseline", report.conditions)
        self.assertIn("static", report.conditions)
        self.assertIn("tokenpilot", report.conditions)
        self.assertIsNotNone(report.selected_candidate)
        self.assertEqual(report.selected_candidate["candidate_id"], "cand-1")
        self.assertEqual(report.selected_candidate["artifact_hash"], "hash1")

        base_summary = report.conditions["baseline"]
        self.assertEqual(base_summary.tasks_attempted, 1)
        self.assertEqual(base_summary.total_input_tokens, 160)
        self.assertEqual(base_summary.total_cached_tokens, 80)
        self.assertEqual(base_summary.total_uncached_tokens, 80)
        self.assertEqual(base_summary.external_api_billing_usd, "0.00")
        self.assertTrue(base_summary.telemetry_complete)

        # Optimization overhead measured
        self.assertEqual(report.optimization_overhead["external_api_billing_usd"], "0.00")
        self.assertEqual(report.optimization_overhead["researcher_and_screening_tokens"], 150)
        self.assertTrue(report.optimization_overhead["optimization_measured"])

        # Per task results breakdown
        self.assertIn("rsa-assert-int-bool", report.per_task_results)
        self.assertIn("baseline", report.per_task_results["rsa-assert-int-bool"])

        # Savings eligibility is False when 0 tasks passed
        self.assertFalse(report.tokenpilot_delta_vs_baseline["savings_eligible"])
        self.assertIn("Zero tasks passed", report.tokenpilot_delta_vs_baseline["savings_ineligible_reasons"][0])
        self.assertFalse(report.tokenpilot_delta_vs_static["savings_eligible"])

        # Verify run diagnostics serialized
        self.assertEqual(len(report.runs), 3)
        self.assertIn("turn_diagnostics", report.runs[0])
        self.assertTrue(report.runs[0]["integrity_verified"])

        # Serialize to dict / json
        as_dict = report.to_dict()
        self.assertIsInstance(json.dumps(as_dict), str)
        client.close()

    def test_runner_unmeasured_overhead_handling(self) -> None:
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 10,
                        "eval_count": 5,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(config, http_client=client, tasks=[TASK_ASSERT_INT])

        report = runner.run_comparison(
            conditions=("baseline", "static_navigation_map"),
            repetitions=1,
            optimization_overhead_tokens=0,
            optimization_overhead_ms=0.0,
            optimization_measured=False,
        )

        self.assertFalse(report.optimization_overhead["optimization_measured"])
        self.assertIsNone(report.optimization_overhead["researcher_and_screening_tokens"])
        self.assertIsNone(report.optimization_overhead["overhead_elapsed_ms"])
        client.close()

    def test_runner_alternating_arm_order_across_repetitions(self) -> None:
        execution_order: list[str] = []

        def tracking_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "Ok"},
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(tracking_responder))
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(config, http_client=client, tasks=[TASK_ASSERT_INT])

        mock_candidate = Candidate(
            candidate_id="cand-1",
            parent_hash="p1",
            transform="navigation_map",
            parameters={"match_policy": "all"},
            artifact_hash="hash1",
            artifact_payload={},
            evidence_event_ids=("e1",),
        )

        # Spy on run_arm
        original_run_arm = runner.run_arm

        def spied_run_arm(condition: str, **kwargs):
            execution_order.append(condition)
            return original_run_arm(condition, **kwargs)

        runner.run_arm = spied_run_arm  # type: ignore[method-assign]

        runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=2,
            selected_candidate=mock_candidate,
        )

        # Repetition 0 should be normal order; Repetition 1 should be reversed order
        expected = ["baseline", "static", "tokenpilot", "tokenpilot", "static", "baseline"]
        self.assertEqual(execution_order, expected)
        client.close()

    def test_runner_gate_b_relabels_to_static_navigation_map_when_no_candidate(self) -> None:
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 10,
                        "eval_count": 5,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(config, http_client=client, tasks=[TASK_ASSERT_INT])

        # Without selected_candidate and without mock diagnoses, researcher proposes 0 candidates
        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        # Arm must be relabeled to static_navigation_map per Gate B
        self.assertNotIn("tokenpilot", report.conditions)
        self.assertIn("static_navigation_map", report.conditions)
        self.assertIsNone(report.selected_candidate)
        self.assertFalse(report.tokenpilot_delta_vs_baseline["savings_eligible"])
        self.assertIn(
            "Researcher candidate not selected; evaluated as static_navigation_map",
            report.tokenpilot_delta_vs_baseline["savings_ineligible_reasons"],
        )
        client.close()


if __name__ == "__main__":
    unittest.main()
