"""Tests for the coding benchmark suite, task definitions, and comparison runner."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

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
    RSA_REPO_SOURCE,
    RSA_TASKS,
    TASK_ASSERT_INT,
    TASK_BYTE_SIZE,
    TASK_INT2BYTES,
    TASK_TINYDB_OPERATIONS_INCREMENT,
    TASK_TINYDB_QUERIES_MATCHES_FLAGS,
    TASK_TINYDB_STORAGE_READONLY_WRITE,
    TINYDB_REPO_COMMIT,
    TINYDB_REPO_LICENSE,
    TINYDB_REPO_NAME,
    TINYDB_REPO_SOURCE,
    TINYDB_REPO_UPSTREAM,
    TINYDB_TASKS,
    CodingTask,
    get_task_by_id,
)
from tokenpilot.ollama_agent import (
    CodingAgentRun,
    CodingToolExecutor,
    OllamaAgentConfig,
    OllamaTargetAgent,
)
from tokenpilot.optimization.candidates import Candidate, candidate_identity, make_candidate
from tokenpilot.optimization.workspace import WorkspaceSnapshot


class BenchmarkTasksAndProvenanceTests(unittest.TestCase):
    def test_provenance_metadata(self) -> None:
        self.assertEqual(BENCHMARK_REPO_NAME, "python-rsa")
        self.assertEqual(BENCHMARK_REPO_UPSTREAM, "https://github.com/sybrenstuvel/python-rsa")
        self.assertEqual(BENCHMARK_REPO_COMMIT, "42b0e14ffbeeb9d99d1037e6440a2cc61780e4ea")
        self.assertEqual(BENCHMARK_REPO_LICENSE, "Apache-2.0")

        self.assertEqual(TINYDB_REPO_NAME, "tinydb")
        self.assertEqual(TINYDB_REPO_UPSTREAM, "https://github.com/msiemens/tinydb")
        self.assertEqual(TINYDB_REPO_COMMIT, "429b27a513f0ad301632379e55667dd99865fb16")
        self.assertEqual(TINYDB_REPO_LICENSE, "MIT")

    def test_tasks_are_unique_and_defined(self) -> None:
        self.assertEqual(len(BENCHMARK_TASKS), 6)
        self.assertEqual(len(RSA_TASKS), 3)
        self.assertEqual(len(TINYDB_TASKS), 3)

        task_ids = [t.task_id for t in BENCHMARK_TASKS]
        self.assertEqual(len(set(task_ids)), 6)
        self.assertIn("rsa-assert-int-bool", task_ids)
        self.assertIn("rsa-byte-size-negative", task_ids)
        self.assertIn("rsa-int2bytes-fill-size", task_ids)
        self.assertIn("tinydb-operations-increment-type", task_ids)
        self.assertIn("tinydb-queries-matches-flags", task_ids)
        self.assertIn("tinydb-storage-readonly-write", task_ids)

        for task in BENCHMARK_TASKS:
            self.assertTrue(task.title.strip())
            self.assertTrue(task.description.strip())
            self.assertTrue(task.target_file.endswith(".py"))
            self.assertGreater(len(task.test_command), 0)
            self.assertTrue(task.initial_failure_reason.strip())
            self.assertTrue(task.reference_fix_description.strip())
            self.assertTrue(task.provenance.strip())
            self.assertIn(task.task_type, ("navigation_sensitive", "direct_file_control"))
            self.assertIn(task.defect_origin, ("upstream_historical", "synthetic_injected"))
            self.assertTrue(task.repo_source.is_dir())
            self.assertTrue(len(task.allowed_source_prefixes) > 0)

        # Lookup by ID
        for t in BENCHMARK_TASKS:
            self.assertEqual(get_task_by_id(t.task_id), t)
        with self.assertRaises(KeyError):
            get_task_by_id("nonexistent-task")

    def test_baseline_repo_fails_all_tasks_before_fix(self) -> None:
        self.assertTrue(RSA_REPO_SOURCE.is_dir())
        self.assertTrue(TINYDB_REPO_SOURCE.is_dir())

        for task in BENCHMARK_TASKS:
            env = {
                "PYTHONPATH": str(task.repo_source),
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            proc = subprocess.run(
                list(task.test_command),
                check=False,
                cwd=str(task.repo_source),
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
        with tempfile.TemporaryDirectory() as td_rsa, tempfile.TemporaryDirectory() as td_tinydb:
            rsa_copy = Path(td_rsa)
            shutil.copytree(RSA_REPO_SOURCE, rsa_copy, dirs_exist_ok=True)

            tinydb_copy = Path(td_tinydb)
            shutil.copytree(TINYDB_REPO_SOURCE, tinydb_copy, dirs_exist_ok=True)

            # --- RSA Fixes ---
            # Reference fix 1: rsa/core.py (reject bool in assert_int)
            core_file = rsa_copy / "rsa" / "core.py"
            core_text = core_file.read_text(encoding="utf-8")
            core_fixed = core_text.replace(
                "def assert_int(var: int, name: str) -> None:\n    if isinstance(var, int):",
                "def assert_int(var: int, name: str) -> None:\n    if isinstance(var, bool):\n        raise TypeError('bool not int')\n    if isinstance(var, int):",
            )
            core_file.write_text(core_fixed, encoding="utf-8")

            # Reference fix 2: rsa/common.py (reject negative in byte_size)
            common_file = rsa_copy / "rsa" / "common.py"
            common_text = common_file.read_text(encoding="utf-8")
            common_fixed = common_text.replace(
                "def byte_size(number: int) -> int:\n",
                "def byte_size(number: int) -> int:\n    if number < 0:\n        raise ValueError('Negative number')\n",
            )
            common_file.write_text(common_fixed, encoding="utf-8")

            # Reference fix 3: rsa/transform.py (reject negative fill_size)
            tf_file = rsa_copy / "rsa" / "transform.py"
            tf_text = tf_file.read_text(encoding="utf-8")
            tf_fixed = tf_text.replace(
                "def int2bytes(number: int, fill_size: int = 0) -> bytes:\n",
                "def int2bytes(number: int, fill_size: int = 0) -> bytes:\n    if fill_size is not None and fill_size < 0:\n        raise ValueError('Negative fill_size')\n",
            )
            tf_file.write_text(tf_fixed, encoding="utf-8")

            # --- TinyDB Fixes ---
            # Reference fix 4: tinydb/operations.py (reject non-numeric in increment)
            op_file = tinydb_copy / "tinydb" / "operations.py"
            op_text = op_file.read_text(encoding="utf-8")
            op_fixed = op_text.replace(
                "    def transform(doc):\n        doc[field] += 1",
                "    def transform(doc):\n        if isinstance(doc[field], bool) or not isinstance(doc[field], (int, float)):\n            raise TypeError('Cannot increment non-numeric field')\n        doc[field] += 1",
            )
            op_file.write_text(op_fixed, encoding="utf-8")

            # Reference fix 5: tinydb/queries.py (include flags in Query.matches hash tuple)
            q_file = tinydb_copy / "tinydb" / "queries.py"
            q_text = q_file.read_text(encoding="utf-8")
            q_fixed = q_text.replace(
                "        return self._generate_test(test, ('matches', self._path, regex))",
                "        return self._generate_test(test, ('matches', self._path, regex, flags))",
            )
            q_file.write_text(q_fixed, encoding="utf-8")

            # Reference fix 6: tinydb/storages.py (reject write on read-only JSONStorage)
            s_file = tinydb_copy / "tinydb" / "storages.py"
            s_text = s_file.read_text(encoding="utf-8")
            s_fixed = s_text.replace(
                "    def write(self, data: Dict[str, Dict[str, Any]]):\n        # Move the cursor to the beginning of the file just in case\n        self._handle.seek(0)",
                "    def write(self, data: Dict[str, Dict[str, Any]]):\n        if not any(c in self._mode for c in ('+', 'w', 'a')):\n            raise PermissionError('Cannot write to read-only storage')\n        # Move the cursor to the beginning of the file just in case\n        self._handle.seek(0)",
            )
            s_file.write_text(s_fixed, encoding="utf-8")

            for task in BENCHMARK_TASKS:
                repo_target = rsa_copy if task.repo_name == "python-rsa" else tinydb_copy
                env = {
                    "PYTHONPATH": str(repo_target),
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                proc = subprocess.run(
                    list(task.test_command),
                    check=False,
                    cwd=str(repo_target),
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

    def test_prepare_workspace_conditions_and_artifact_integrity(self) -> None:
        # 1. Baseline: pure repo, no navigation or catalog files
        base_ws = self.td_path / "base"
        prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, base_ws, "baseline")
        self.assertTrue((base_ws / "rsa" / "core.py").is_file())
        self.assertFalse((base_ws / "CATALOG.md").exists())
        self.assertFalse((base_ws / "NAVIGATION.md").exists())

        # 2. Static: metadata catalog
        static_ws = self.td_path / "static"
        static_meta = prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, static_ws, "static")
        self.assertIsNotNone(static_meta)
        self.assertTrue((static_ws / "CATALOG.md").is_file())
        self.assertFalse((static_ws / "NAVIGATION.md").exists())
        self.assertEqual(static_meta["file_name"], "CATALOG.md")
        self.assertEqual(len(static_meta["rendered_markdown_sha256"]), 64)

        # 3. Static navigation map fallback
        fallback_ws = self.td_path / "fallback"
        fallback_meta = prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, fallback_ws, "static_navigation_map")
        self.assertIsNotNone(fallback_meta)
        self.assertTrue((fallback_ws / "NAVIGATION.md").is_file())
        self.assertEqual(fallback_meta["file_name"], "NAVIGATION.md")
        self.assertEqual(len(fallback_meta["rendered_markdown_sha256"]), 64)

        # 4. TokenPilot without candidate raises ValueError (Gate B enforcement)
        tp_ws = self.td_path / "tp"
        with self.assertRaises(ValueError):
            prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, tp_ws, "tokenpilot")

        # 5. TokenPilot with candidate parent mismatch raises ValueError
        bad_parent = Candidate(
            candidate_id=candidate_identity("wrong-hash", "navigation_map", {"match_policy": "all"}, "hash1"),
            parent_hash="wrong-hash",
            transform="navigation_map",
            parameters={"match_policy": "all"},
            artifact_hash="hash1",
            artifact_payload={},
            evidence_event_ids=("e1",),
        )
        with self.assertRaises(ValueError):
            prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, tp_ws, "tokenpilot", selected_candidate=bad_parent)

        # 6. TokenPilot with valid candidate renders and authenticates separately
        snap = WorkspaceSnapshot.capture(DEFAULT_REPO_SOURCE)
        candidate = make_candidate(
            parent_hash=snap.content_hash,
            transform="navigation_map",
            parameters={"match_policy": "all"},
            artifact_hash="hash1",
            artifact_payload={},
            evidence_event_ids=("e1",),
        )
        tp_meta = prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, tp_ws, "tokenpilot", selected_candidate=candidate)
        self.assertIsNotNone(tp_meta)
        self.assertTrue((tp_ws / "NAVIGATION.md").is_file())
        self.assertEqual(tp_meta["artifact_hash"], "hash1")
        self.assertEqual(len(tp_meta["rendered_markdown_sha256"]), 64)
        self.assertNotEqual(tp_meta["artifact_hash"], tp_meta["rendered_markdown_sha256"])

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

        snap = WorkspaceSnapshot.capture(DEFAULT_REPO_SOURCE)
        mock_candidate = make_candidate(
            parent_hash=snap.content_hash,
            transform="navigation_map",
            parameters={"match_policy": "all"},
            artifact_hash="hash1",
            artifact_payload={},
            evidence_event_ids=("e1",),
        )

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
        self.assertEqual(report.selected_candidate["artifact_hash"], "hash1")

        base_summary = report.conditions["baseline"]
        self.assertEqual(base_summary.tasks_attempted, 1)
        self.assertEqual(base_summary.total_input_tokens, 160)
        self.assertEqual(base_summary.total_output_tokens, 20)
        self.assertTrue(base_summary.telemetry_complete)

        # Delta checks
        delta_base = report.tokenpilot_delta_vs_baseline
        self.assertEqual(delta_base["input_tokens_diff"], 0)
        self.assertEqual(delta_base["output_tokens_diff"], 0)
        # Because input_diff is 0, zero token savings cannot claim positive net savings
        self.assertFalse(delta_base["positive_net_savings"])
        self.assertFalse(delta_base["savings_eligible"])
        self.assertIn("Zero or negative token reduction over baseline", delta_base["savings_ineligible_reasons"])
        client.close()

    def test_no_economic_savings_claim_when_fewer_tokens_cost_more(self) -> None:
        holdout = [
            replace(TASK_BYTE_SIZE, task_id=f"untouched-{index}", split="holdout")
            for index in range(2)
        ]
        runner = BenchmarkRunner(
            OllamaAgentConfig(),
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_BYTE_SIZE],
            holdout_tasks=holdout,
        )

        def measured_runs(condition, *, tasks, **kwargs):
            baseline = condition == "baseline"
            return [
                CodingAgentRun(
                    task_id=task.task_id, condition=condition, success=True, turns=1,
                    tool_calls=1, failed_tool_calls=0, modified_files=(task.target_file,),
                    input_tokens=100 if baseline else 50, cached_tokens=0,
                    uncached_tokens=100 if baseline else 50, output_tokens=10,
                    model_duration_ms=100, wall_clock_ms=1000 if baseline else 9000,
                    tool_time_ms=0, tool_events=(),
                )
                for task in tasks
            ]

        with patch.object(runner, "run_arm", side_effect=measured_runs):
            result = runner.run_comparison(
                conditions=("baseline", "no_change"), optimization_measured=True,
                require_sealed_holdout=True,
            )
        delta = result.tokenpilot_delta_vs_baseline
        self.assertTrue(result.comparison_eligible)
        self.assertGreater(delta["net_total_token_savings"], 0)
        self.assertTrue(delta["net_economic_savings_usd"].startswith("-"))
        self.assertFalse(delta["positive_net_savings"])

    def test_runner_rejects_exposed_task_in_an_otherwise_disjoint_holdout(self) -> None:
        runner = BenchmarkRunner(
            OllamaAgentConfig(),
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_BYTE_SIZE],
            holdout_tasks=[TASK_TINYDB_QUERIES_MATCHES_FLAGS, TASK_TINYDB_STORAGE_READONLY_WRITE],
        )
        with self.assertRaisesRegex(ValueError, "stage10b_development_pilot_run"):
            runner.run_comparison(conditions=("baseline",), require_sealed_holdout=True)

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
        self.assertFalse(report.tokenpilot_delta_vs_baseline["savings_eligible"])
        self.assertIn(
            "Optimization overhead was not measured",
            report.tokenpilot_delta_vs_baseline["savings_ineligible_reasons"],
        )
        client.close()

    def test_runner_alternating_repetition_order(self) -> None:
        execution_order: list[str] = []

        def tracking_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "Done"},
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(tracking_responder))
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(config, http_client=client, tasks=[TASK_ASSERT_INT])

        snap = WorkspaceSnapshot.capture(DEFAULT_REPO_SOURCE)
        mock_candidate = make_candidate(
            parent_hash=snap.content_hash,
            transform="navigation_map",
            parameters={"match_policy": "all"},
            artifact_hash="hash1",
            artifact_payload={},
            evidence_event_ids=("e1",),
        )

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

    def test_runner_repeated_trials_preserves_unique_attempt_ids(self) -> None:
        call_count = 0

        def mock_agent_responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            call_count += 1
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

        h_task = RSA_TASKS[2]
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=RSA_TASKS,
        )

        report = runner.run_comparison(
            conditions=("baseline", "static"),
            repetitions=2,
            optimization_overhead_tokens=100,
            optimization_overhead_ms=200.0,
            optimization_measured=True,
        )

        # 2 conditions x 1 holdout task x 2 repetitions = 4 runs
        self.assertEqual(len(report.runs), 4)

        seen_attempts: set[str] = set()
        condition_reps: dict[tuple[str, int], int] = {}
        for r in report.runs:
            aid = r["attempt_id"]
            c = r["condition"]
            rep = r["repetition"]
            self.assertNotIn(aid, seen_attempts, f"Duplicate attempt_id: {aid}")
            seen_attempts.add(aid)
            self.assertIn(rep, (1, 2))
            self.assertEqual(r["split"], "holdout")
            self.assertEqual(aid, f"run-{c}-{h_task.task_id}-{rep}")
            condition_reps[(c, rep)] = condition_reps.get((c, rep), 0) + 1

        self.assertEqual(condition_reps, {
            ("baseline", 1): 1,
            ("baseline", 2): 1,
            ("static", 1): 1,
            ("static", 2): 1,
        })

        from tokenpilot.evidence import export_evidence_bundle, verify_evidence_bundle
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir)
            result = verify_evidence_bundle(bundle_dir)
            self.assertTrue(result.valid, f"Verification failed: {result.errors}")
            self.assertTrue(result.checks["check_run_completeness"])
            exported_lines = (bundle_dir / "runs.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(exported_lines), 4)

        client.close()

    def test_runner_selects_no_change_when_no_benefit(self) -> None:
        # Mock agent returns identical token consumption for all conditions
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 100,
                        "eval_count": 20,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_BYTE_SIZE],
            holdout_tasks=[TASK_INT2BYTES],
        )

        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        # Since no condition showed token reduction, optimizer chooses no_change
        self.assertEqual(report.selected_decision, "no_change")
        self.assertIn("optimizer chose NO CHANGE", report.selection_rationale)
        self.assertIn("no_change", report.conditions)
        self.assertNotIn("tokenpilot", report.conditions)
        self.assertIsNone(report.selected_candidate)
        self.assertFalse(report.tokenpilot_delta_vs_baseline["savings_eligible"])
        client.close()

    def test_train_validation_holdout_isolation(self) -> None:
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)

        # 1. Disjoint splits: sealed
        runner_clean = BenchmarkRunner(
            config,
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_BYTE_SIZE],
            holdout_tasks=[TASK_INT2BYTES],
        )
        is_sealed, reason, mode = runner_clean._verify_holdout_isolation()
        self.assertTrue(is_sealed)
        self.assertIsNone(reason)
        self.assertEqual(mode, "independent_benchmark")

        # 2. Contaminated splits: unsealed
        runner_contaminated = BenchmarkRunner(
            config,
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_BYTE_SIZE],
            holdout_tasks=[TASK_ASSERT_INT],
        )
        is_sealed, reason, mode = runner_contaminated._verify_holdout_isolation()
        self.assertFalse(is_sealed)
        self.assertIsNotNone(reason)
        self.assertIn("split_contamination", reason)
        self.assertEqual(mode, "smoke_only")

    def test_runner_selects_static_when_static_outperforms(self) -> None:
        dummy_task = CodingTask(
            task_id="dummy-test-task",
            title="Dummy Task",
            description="Fix dummy bug",
            target_file="rsa/core.py",
            test_command=("python3", "-c", "import sys; sys.exit(0)"),
            failing_test_name="dummy_test",
            initial_failure_reason="dummy failure",
            reference_fix_description="dummy fix",
            split="validation",
        )

        def dynamic_responder(request: httpx2.Request) -> httpx2.Response:
            content = request.content.decode("utf-8")
            # If CATALOG.md is being read or mentioned in message history, use fewer tokens
            prompt_eval = 40 if "CATALOG.md" in content else 100
            # If it's the static arm and first turn, read CATALOG.md then run tests
            if "static" in content or "CATALOG.md" in content:
                tool_call = {
                    "id": "call_1",
                    "function": {"name": "run_tests", "arguments": {}},
                }
            else:
                tool_call = {
                    "id": "call_1",
                    "function": {"name": "run_tests", "arguments": {}},
                }
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "Done",
                        "tool_calls": [tool_call],
                    },
                    "prompt_eval_count": prompt_eval,
                    "eval_count": 10,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(dynamic_responder))
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            train_tasks=[dummy_task],
            validation_tasks=[dummy_task],
            holdout_tasks=[dummy_task],
        )

        # Force static_val to have fewer tokens than baseline in validation
        original_run_arm = runner.run_arm

        def mock_run_arm(condition: str, **kwargs):
            runs = original_run_arm(condition, **kwargs)
            # Give static arm lower tokens to simulate static advantage
            if condition == "static":
                modified = []
                for r in runs:
                    mod_r = CodingAgentRun(
                        task_id=r.task_id,
                        condition=r.condition,
                        success=True,
                        turns=r.turns,
                        tool_calls=r.tool_calls,
                        failed_tool_calls=r.failed_tool_calls,
                        modified_files=r.modified_files,
                        input_tokens=40,
                        cached_tokens=r.cached_tokens,
                        uncached_tokens=40,
                        output_tokens=r.output_tokens,
                        model_duration_ms=r.model_duration_ms,
                        wall_clock_ms=r.wall_clock_ms,
                        tool_time_ms=r.tool_time_ms,
                        tool_events=r.tool_events,
                        turn_diagnostics=r.turn_diagnostics,
                        failure_reason=None,
                        task_output="OK",
                        integrity_verified=True,
                    )
                    modified.append(mod_r)
                return modified
            elif condition == "baseline":
                modified = []
                for r in runs:
                    mod_r = CodingAgentRun(
                        task_id=r.task_id,
                        condition=r.condition,
                        success=True,
                        turns=r.turns,
                        tool_calls=r.tool_calls,
                        failed_tool_calls=r.failed_tool_calls,
                        modified_files=r.modified_files,
                        input_tokens=100,
                        cached_tokens=r.cached_tokens,
                        uncached_tokens=100,
                        output_tokens=r.output_tokens,
                        model_duration_ms=r.model_duration_ms,
                        wall_clock_ms=r.wall_clock_ms,
                        tool_time_ms=r.tool_time_ms,
                        tool_events=r.tool_events,
                        turn_diagnostics=r.turn_diagnostics,
                        failure_reason=None,
                        task_output="OK",
                        integrity_verified=True,
                    )
                    modified.append(mod_r)
                return modified
            return runs

        runner.run_arm = mock_run_arm  # type: ignore[method-assign]

        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        # When static outperforms baseline on validation and researcher candidates do not beat static,
        # optimizer selects static baseline
        self.assertEqual(report.selected_decision, "static")
        self.assertIn("chose static baseline", report.selection_rationale)
        self.assertIn("static_catalog", report.conditions)
        self.assertNotIn("static_navigation_map", report.conditions)
        self.assertNotIn("tokenpilot", report.conditions)
        self.assertIsNone(report.selected_candidate)
        client.close()

    def test_incomplete_telemetry_marks_run_ineligible(self) -> None:
        # Mock agent missing prompt_eval_count
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        # prompt_eval_count omitted
                        "eval_count": 10,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
        )

        report = runner.run_comparison(
            conditions=("baseline", "static_navigation_map"),
            repetitions=1,
            optimization_measured=True,
        )

        self.assertFalse(report.measurable_run)
        self.assertFalse(report.comparison_eligible)
        self.assertFalse(report.tokenpilot_delta_vs_baseline["savings_eligible"])
        self.assertIn("Incomplete provider token telemetry", report.tokenpilot_delta_vs_baseline["savings_ineligible_reasons"])
        client.close()

    def test_navigation_artifact_access_recorded(self) -> None:
        call_turn = 0

        def navigation_access_responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal call_turn
            call_turn += 1
            if call_turn == 1:
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "Reading catalog.",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": {"path": "CATALOG.md"},
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 50,
                        "eval_count": 10,
                    },
                )
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "Done"},
                    "prompt_eval_count": 60,
                    "eval_count": 5,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(navigation_access_responder))
        config = OllamaAgentConfig(max_turns=2, allow_local_inference=True)
        runner = BenchmarkRunner(config, http_client=client, tasks=[TASK_BYTE_SIZE])

        runs = runner.run_arm("static")
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertTrue(run.accessed_navigation_artifact)
        self.assertEqual(run.navigation_artifact_access_count, 1)
        self.assertEqual(run.navigation_artifact_paths, ("CATALOG.md",))
        client.close()


    def test_sealed_holdout_refuses_overlapping_splits_and_single_task(self) -> None:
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

        # 1. Overlapping splits with require_sealed_holdout=True must raise ValueError
        runner_overlap = BenchmarkRunner(
            config,
            http_client=client,
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_BYTE_SIZE],
            holdout_tasks=[TASK_ASSERT_INT],
        )
        with self.assertRaises(ValueError) as ctx:
            runner_overlap.run_comparison(require_sealed_holdout=True)
        self.assertIn("Cannot execute sealed holdout", str(ctx.exception))
        self.assertIn("split_contamination", str(ctx.exception))

        # 2. Single-task run with require_sealed_holdout=True must raise ValueError
        runner_single = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
        )
        with self.assertRaises(ValueError) as ctx2:
            runner_single.run_comparison(require_sealed_holdout=True)
        self.assertIn("Cannot execute sealed holdout", str(ctx2.exception))
        self.assertIn("single_task_run", str(ctx2.exception))
        client.close()

    def test_smoke_only_mode_and_ineligibility_on_overlapping_splits(self) -> None:
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 10,
                        "prompt_eval_cached_count": 0,
                        "eval_count": 5,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
        )

        report = runner.run_comparison(
            conditions=("baseline", "no_change"),
            repetitions=1,
            optimization_measured=True,
            optimization_overhead_tokens=10,
        )

        self.assertEqual(report.benchmark_mode, "smoke_only")
        self.assertFalse(report.splits["holdout_sealed"])
        self.assertEqual(report.splits["benchmark_mode"], "smoke_only")
        self.assertFalse(report.comparison_eligible)
        self.assertFalse(report.tokenpilot_delta_vs_baseline["savings_eligible"])
        self.assertIn(
            "Smoke-only run or overlapping splits cannot be reported as independent benchmark savings",
            report.tokenpilot_delta_vs_baseline["savings_ineligible_reasons"],
        )
        client.close()

    def test_static_selection_materializes_catalog_md(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            meta = prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, ws, "static_catalog")
            self.assertIsNotNone(meta)
            self.assertEqual(meta["file_name"], "CATALOG.md")
            self.assertEqual(meta["artifact_type"], "metadata_catalog")
            self.assertEqual(meta["source"], "selected_static_catalog")
            self.assertTrue((ws / "CATALOG.md").is_file())
            self.assertFalse((ws / "NAVIGATION.md").is_file())

    def test_cache_telemetry_missing_vs_known_zero(self) -> None:
        # 1. Missing cache counter: cache_telemetry_complete is False, cached_tokens is None, total tokens preserved
        client_missing = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 50,
                        # prompt_eval_cached_count missing / None
                        "eval_count": 15,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        with (
            OllamaTargetAgent(config, http_client=client_missing) as agent,
            tempfile.TemporaryDirectory() as td,
        ):
            ws = Path(td)
            prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, ws, "baseline")
            run = agent.run_task(
                task_id=TASK_ASSERT_INT.task_id,
                issue_description=TASK_ASSERT_INT.description,
                test_command=TASK_ASSERT_INT.test_command,
                workspace=ws,
                condition="baseline",
            )
            self.assertTrue(run.telemetry_complete)
            self.assertFalse(run.cache_telemetry_complete)
            self.assertEqual(run.input_tokens, 50)
            self.assertEqual(run.output_tokens, 15)
            self.assertIsNone(run.cached_tokens)
            self.assertIsNone(run.uncached_tokens)
        client_missing.close()

        # 2. Known zero cache counter: cache_telemetry_complete is True, cached_tokens is 0
        client_zero = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 50,
                        "prompt_eval_cached_count": 0,
                        "eval_count": 15,
                    },
                )
            )
        )
        with (
            OllamaTargetAgent(config, http_client=client_zero) as agent,
            tempfile.TemporaryDirectory() as td,
        ):
            ws = Path(td)
            prepare_benchmark_workspace(DEFAULT_REPO_SOURCE, ws, "baseline")
            run_zero = agent.run_task(
                task_id=TASK_ASSERT_INT.task_id,
                issue_description=TASK_ASSERT_INT.description,
                test_command=TASK_ASSERT_INT.test_command,
                workspace=ws,
                condition="baseline",
            )
            self.assertTrue(run_zero.telemetry_complete)
            self.assertTrue(run_zero.cache_telemetry_complete)
            self.assertEqual(run_zero.input_tokens, 50)
            self.assertEqual(run_zero.output_tokens, 15)
            self.assertEqual(run_zero.cached_tokens, 0)
            self.assertEqual(run_zero.uncached_tokens, 50)
        client_zero.close()

    def test_economic_accounting_and_proxy_separation(self) -> None:
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 80,
                        "prompt_eval_cached_count": 20,
                        "eval_count": 10,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_BYTE_SIZE],
            holdout_tasks=[TASK_INT2BYTES],
        )

        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
            optimization_overhead_tokens=100,
            optimization_overhead_ms=5000.0,
            optimization_measured=True,
        )

        delta = report.tokenpilot_delta_vs_baseline
        # Check separated token categories
        self.assertIn("gross_input_token_savings", delta)
        self.assertIn("gross_output_token_savings", delta)
        self.assertIn("gross_total_token_savings", delta)
        self.assertIn("net_input_token_savings", delta)
        self.assertIn("net_total_token_savings", delta)
        self.assertIn("tasks_attempted_diff", delta)
        self.assertIn("tasks_passed_diff", delta)

        # Check separated economic compute and overhead costs (USD)
        self.assertIn("base_compute_usd", delta)
        self.assertIn("treatment_compute_usd", delta)
        self.assertIn("overhead_compute_usd", delta)
        self.assertIn("gross_economic_savings_usd", delta)
        self.assertIn("net_economic_savings_usd", delta)
        self.assertIn("cache_telemetry_complete", delta)
        self.assertIn("cache_dependent_cost_complete", delta)
        self.assertTrue(delta["cache_telemetry_complete"])
        self.assertIn("Token reduction is a physical proxy", delta["economic_cost_accounting"])
        client.close()

    def test_multi_repo_splits_and_holdout_isolation(self) -> None:
        """Default configuration uses balanced multi-repo splits that are fully isolated."""
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(config)

        # Split compositions
        self.assertEqual(len(runner.train_tasks), 2)
        self.assertEqual(len(runner.validation_tasks), 2)
        self.assertEqual(len(runner.holdout_tasks), 2)

        # Disjoint task IDs
        train_ids = {t.task_id for t in runner.train_tasks}
        val_ids = {t.task_id for t in runner.validation_tasks}
        holdout_ids = {t.task_id for t in runner.holdout_tasks}
        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & holdout_ids), 0)
        self.assertEqual(len(val_ids & holdout_ids), 0)

        # Multi-repo representation across splits
        self.assertEqual({t.repo_name for t in runner.train_tasks}, {"python-rsa", "tinydb"})
        self.assertEqual({t.repo_name for t in runner.validation_tasks}, {"python-rsa", "tinydb"})
        self.assertEqual({t.repo_name for t in runner.holdout_tasks}, {"python-rsa", "tinydb"})

        # Holdout isolation check
        is_sealed, reason, mode = runner._verify_holdout_isolation()
        self.assertTrue(is_sealed)
        self.assertIsNone(reason)
        self.assertEqual(mode, "independent_benchmark")

        # Explicit task types and withheld file checks
        # Negative controls explicitly name their target file
        for t in (TASK_ASSERT_INT, TASK_TINYDB_OPERATIONS_INCREMENT):
            self.assertEqual(t.task_type, "direct_file_control")
            self.assertIn(t.target_file, t.description)

        # Navigation-sensitive tasks withhold target file locations
        for t in (
            TASK_BYTE_SIZE,
            TASK_INT2BYTES,
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,
            TASK_TINYDB_STORAGE_READONLY_WRITE,
        ):
            self.assertEqual(t.task_type, "navigation_sensitive")
            self.assertNotIn(t.target_file, t.description)

        # Provenance defect origins
        self.assertEqual(TASK_ASSERT_INT.defect_origin, "upstream_historical")
        self.assertEqual(TASK_BYTE_SIZE.defect_origin, "upstream_historical")
        self.assertEqual(TASK_INT2BYTES.defect_origin, "upstream_historical")
        self.assertEqual(TASK_TINYDB_QUERIES_MATCHES_FLAGS.defect_origin, "upstream_historical")
        self.assertEqual(TASK_TINYDB_OPERATIONS_INCREMENT.defect_origin, "synthetic_injected")
        self.assertEqual(TASK_TINYDB_STORAGE_READONLY_WRITE.defect_origin, "synthetic_injected")

    def test_multi_repo_benchmark_run_and_evidence_export(self) -> None:
        """Multi-repository benchmark executes across repos and exports a verifier-valid evidence bundle."""
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 60,
                        "prompt_eval_cached_count": 10,
                        "eval_count": 12,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(config, http_client=client)

        report = runner.run_comparison(
            conditions=("baseline", "static"),
            repetitions=1,
            optimization_overhead_tokens=150,
            optimization_overhead_ms=3000.0,
            optimization_measured=True,
        )
        self.assertEqual(report.benchmark_mode, "smoke_only")
        self.assertIn("split_contamination", report.splits["holdout_unsealed_reason"])

        # 2 conditions x 2 holdout tasks (1 RSA + 1 TinyDB) x 1 rep = 4 runs
        self.assertEqual(len(report.runs), 4)
        run_task_ids = {r["task_id"] for r in report.runs}
        self.assertEqual(run_task_ids, {"rsa-int2bytes-fill-size", "tinydb-storage-readonly-write"})
        self.assertEqual(report.runtime_configuration["max_turns"], 1)
        self.assertTrue(report.runtime_configuration["allow_local_inference"])

        from tokenpilot.evidence import export_evidence_bundle, verify_evidence_bundle

        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "multi_repo_bundle"
            export_evidence_bundle(report, bundle_dir)

            # Verify bundle manifest has multi-repo structure and captured runtime config
            manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["configuration"]["max_turns"], 1)
            self.assertTrue(manifest["configuration"]["allow_local_inference"])
            self.assertEqual(manifest["configuration_provenance"], "authenticated_runtime")
            repo_meta = manifest["benchmark_repo"]
            self.assertIn("multi-repo", repo_meta["name"])
            self.assertIn("python-rsa", repo_meta["name"])
            self.assertIn("tinydb", repo_meta["name"])
            self.assertIn("repositories", repo_meta)
            self.assertEqual(len(repo_meta["repositories"]), 2)
            self.assertEqual(repo_meta["license"], "Apache-2.0, MIT")

            # Verify through independent offline evidence verifier
            result = verify_evidence_bundle(bundle_dir)
            self.assertTrue(result.valid, f"Verification failed with errors: {result.errors}")
            self.assertEqual(len(result.errors), 0)
            for check_name, passed in result.checks.items():
                self.assertTrue(passed, f"Check failed: {check_name}")

        client.close()

    def test_tinydb_source_edit_permissions_and_tool_calls(self) -> None:
        """Regression test for Priority 1: verify actual tool-call routing and edit permissions."""
        with tempfile.TemporaryDirectory() as td_tinydb, tempfile.TemporaryDirectory() as td_rsa:
            ws_tinydb = Path(td_tinydb)
            shutil.copytree(TINYDB_REPO_SOURCE, ws_tinydb, dirs_exist_ok=True)

            ws_rsa = Path(td_rsa)
            shutil.copytree(RSA_REPO_SOURCE, ws_rsa, dirs_exist_ok=True)

            # 1. TinyDB task executor: allowlisted for tinydb
            tinydb_exec = CodingToolExecutor(
                ws_tinydb,
                TASK_TINYDB_QUERIES_MATCHES_FLAGS.test_command,
                allowed_source_prefixes=TASK_TINYDB_QUERIES_MATCHES_FLAGS.allowed_source_prefixes,
            )

            # Succeeded tool call: apply_patch to tinydb/queries.py
            patch_result = tinydb_exec.execute(
                "apply_patch",
                {
                    "path": "tinydb/queries.py",
                    "target": "return self._generate_test(test, ('matches', self._path, regex))",
                    "replacement": "return self._generate_test(test, ('matches', self._path, regex, flags))",
                },
            )
            self.assertEqual(patch_result["status"], "success")
            self.assertIn("tinydb/queries.py", tinydb_exec.modified_files)

            # Failed tool call: apply_patch to unrelated path
            unrelated_result = tinydb_exec.execute(
                "apply_patch",
                {
                    "path": "rsa/core.py",
                    "target": "def assert_int",
                    "replacement": "def assert_int_mod",
                },
            )
            self.assertEqual(unrelated_result["status"], "error")
            self.assertEqual(unrelated_result["error_type"], "PermissionError")
            self.assertIn("forbidden", str(unrelated_result["error"]))

            # Failed tool call: apply_patch to test suite is strictly forbidden
            test_edit_result = tinydb_exec.execute(
                "apply_patch",
                {
                    "path": "tests/test_queries.py",
                    "target": "def test_matches",
                    "replacement": "def test_dummy",
                },
            )
            self.assertEqual(test_edit_result["status"], "error")
            self.assertEqual(test_edit_result["error_type"], "PermissionError")
            self.assertIn("Editing test files is strictly forbidden", str(test_edit_result["error"]))

            # 2. RSA task executor: allowlisted for rsa
            rsa_exec = CodingToolExecutor(
                ws_rsa,
                TASK_ASSERT_INT.test_command,
                allowed_source_prefixes=TASK_ASSERT_INT.allowed_source_prefixes,
            )

            # Succeeded tool call: apply_patch to rsa/core.py
            rsa_patch_result = rsa_exec.execute(
                "apply_patch",
                {
                    "path": "rsa/core.py",
                    "target": "def assert_int(var: int, name: str) -> None:\n    if isinstance(var, int):",
                    "replacement": "def assert_int(var: int, name: str) -> None:\n    if isinstance(var, bool):\n        raise TypeError('bool not int')\n    if isinstance(var, int):",
                },
            )
            self.assertEqual(rsa_patch_result["status"], "success")

            # Failed tool call: apply_patch to tinydb path fails for RSA task
            cross_result = rsa_exec.execute(
                "apply_patch",
                {
                    "path": "tinydb/queries.py",
                    "target": "def matches",
                    "replacement": "def matches_mod",
                },
            )
            self.assertEqual(cross_result["status"], "error")
            self.assertEqual(cross_result["error_type"], "PermissionError")
            self.assertIn("forbidden", str(cross_result["error"]))

            # 3. BenchmarkRunner prefix override policy validation
            config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
            runner = BenchmarkRunner(config)

            # Calling with unauthorized expansion beyond task policy raises PermissionError
            with self.assertRaises(PermissionError) as err_expand:
                runner.run_arm(
                    "baseline",
                    tasks=[TASK_ASSERT_INT],
                    allowed_source_prefixes=("rsa", "unauthorized_dir"),
                    authorize_prefix_expansion=False,
                )
            self.assertIn("expands access beyond task security policy", str(err_expand.exception))

    def test_cross_repository_candidate_provenance_recording(self) -> None:
        """Regression test for Priority 2: candidate strategy vs materialized target artifact."""
        with tempfile.TemporaryDirectory() as td_rsa, tempfile.TemporaryDirectory() as td_tinydb:
            ws_rsa = Path(td_rsa)
            ws_tinydb = Path(td_tinydb)

            snap_rsa = WorkspaceSnapshot.capture(RSA_REPO_SOURCE)
            snap_tinydb = WorkspaceSnapshot.capture(TINYDB_REPO_SOURCE)

            # Generate candidate on RSA
            cand_rsa = make_candidate(
                parent_hash=snap_rsa.content_hash,
                transform="navigation_map",
                parameters={"match_policy": "all"},
                artifact_hash="rsa_artifact_hash_abc123",
                artifact_payload={},
                evidence_event_ids=("e1",),
            )

            # 1. Single-repo: RSA candidate evaluated on RSA workspace
            meta_rsa = prepare_benchmark_workspace(
                RSA_REPO_SOURCE,
                ws_rsa,
                "tokenpilot",
                selected_candidate=cand_rsa,
            )
            self.assertIsNotNone(meta_rsa)
            self.assertFalse(meta_rsa["is_cross_repo_adaptation"])
            self.assertEqual(meta_rsa["target_repository_snapshot_hash"], snap_rsa.content_hash)
            self.assertEqual(meta_rsa["artifact_hash"], cand_rsa.artifact_hash)
            self.assertTrue(meta_rsa["target_artifact_validated"])

            # 2. Cross-repo: RSA candidate strategy adapted to TinyDB workspace
            meta_tinydb = prepare_benchmark_workspace(
                TINYDB_REPO_SOURCE,
                ws_tinydb,
                "tokenpilot",
                selected_candidate=cand_rsa,
                allow_cross_repo=True,
            )
            self.assertIsNotNone(meta_tinydb)
            self.assertTrue(meta_tinydb["is_cross_repo_adaptation"])
            # TinyDB canonical artifact hash must NOT equal RSA's artifact hash
            self.assertNotEqual(meta_tinydb["target_artifact_canonical_hash"], cand_rsa.artifact_hash)
            self.assertEqual(meta_tinydb["target_repository_snapshot_hash"], snap_tinydb.content_hash)
            self.assertEqual(meta_tinydb["artifact_hash"], meta_tinydb["target_artifact_canonical_hash"])
            self.assertTrue(meta_tinydb["target_artifact_validated"])

            # Source strategy recorded distinctly
            source_strat = meta_tinydb["source_strategy"]
            self.assertEqual(source_strat["strategy_id"], cand_rsa.candidate_id)
            self.assertEqual(source_strat["source_parent_hash"], snap_rsa.content_hash)
            self.assertEqual(source_strat["source_artifact_hash"], cand_rsa.artifact_hash)

            # File on disk belongs to TinyDB, not RSA
            content_tinydb = (ws_tinydb / "NAVIGATION.md").read_text(encoding="utf-8")
            self.assertIn("tinydb", content_tinydb)
            self.assertNotIn("rsa/", content_tinydb)

    def test_task_integrity_and_immutable_grading(self) -> None:
        """Regression test for Priority 3: task provenance, pinned commit, and immutable grading."""
        # 1. Pinned release confirmation
        self.assertEqual(TINYDB_REPO_COMMIT, "429b27a513f0ad301632379e55667dd99865fb16")
        self.assertEqual(BENCHMARK_REPO_COMMIT, "42b0e14ffbeeb9d99d1037e6440a2cc61780e4ea")

        # 2. Immutable grading: tests corrupted by agent are restored before grading
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            shutil.copytree(TINYDB_REPO_SOURCE, ws, dirs_exist_ok=True)

            # Corrupt the test file manually
            test_file = ws / "tests" / "test_queries.py"
            original_test_content = test_file.read_text(encoding="utf-8")
            test_file.write_text("# Corrupted by agent\n", encoding="utf-8")

            # Run task through OllamaTargetAgent with trusted test source
            client = httpx2.Client(
                transport=httpx2.MockTransport(
                    lambda req: httpx2.Response(
                        200,
                        request=req,
                        json={
                            "model": "qwen3:4b",
                            "message": {"role": "assistant", "content": "Done"},
                            "prompt_eval_count": 20,
                            "eval_count": 5,
                        },
                    )
                )
            )
            config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
            with OllamaTargetAgent(config, http_client=client) as agent:
                run = agent.run_task(
                    task_id=TASK_TINYDB_QUERIES_MATCHES_FLAGS.task_id,
                    issue_description=TASK_TINYDB_QUERIES_MATCHES_FLAGS.description,
                    test_command=TASK_TINYDB_QUERIES_MATCHES_FLAGS.test_command,
                    workspace=ws,
                    trusted_test_source=TINYDB_REPO_SOURCE,
                )
                # Tests restored from trusted source
                restored_content = test_file.read_text(encoding="utf-8")
                self.assertEqual(restored_content, original_test_content)
                # Integrity check caught the tampering
                self.assertFalse(run.integrity_verified)
                self.assertFalse(run.success)
            client.close()


if __name__ == "__main__":
    unittest.main()
