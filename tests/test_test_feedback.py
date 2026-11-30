"""Stage 11B structured test-failure feedback."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import httpx2

from aurolio.test_feedback import FEEDBACK_VERSION, build_test_feedback, parse_test_failures
from tokenpilot.ollama_agent import OllamaAgentConfig, OllamaTargetAgent


def _make_project(root: Path) -> None:
    (root / "pkg").mkdir()
    (root / "pkg/__init__.py").write_text("from .core import size\n")
    (root / "pkg/core.py").write_text("def size(n):\n    return n\n\n\ndef boom():\n    raise KeyError('missing')\n")
    (root / "tests").mkdir()
    (root / "tests/__init__.py").write_text("")
    (root / "tests/test_core.py").write_text(
        "import unittest\n"
        "from pkg import size\n"
        "from pkg.core import boom\n\n\n"
        "class TestSize(unittest.TestCase):\n"
        "    def test_rejects_negative(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            size(-1)\n\n"
        "    def test_boom(self):\n"
        "        boom()\n"
    )


def _run_unittest(root: Path, *names: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", *names], check=False, cwd=root, capture_output=True, text=True,
    )
    return proc.stdout + "\n" + proc.stderr


class FeedbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _make_project(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_assertion_without_source_frame_points_to_called_symbols(self) -> None:
        output = _run_unittest(self.root, "tests.test_core.TestSize.test_rejects_negative")
        feedback = build_test_feedback(output, self.root, edited_files=["pkg/core.py"])
        assert feedback is not None
        failure = feedback["failures"][0]
        self.assertEqual(feedback["version"], FEEDBACK_VERSION)
        self.assertEqual(failure["test"], "tests.test_core.TestSize.test_rejects_negative")
        self.assertEqual(failure["error"], "AssertionError: ValueError not raised")
        self.assertEqual(failure["test_location"], "tests/test_core.py:8")
        self.assertIn("size(-1)", failure["test_source"])
        self.assertEqual(failure["called_symbols"], [{"name": "size", "defined_in": "pkg/core.py"}])
        self.assertIn("Re-read pkg/core.py", feedback["next_step"])
        self.assertNotIn(str(self.root), json.dumps(feedback))

    def test_error_in_source_reports_source_frame(self) -> None:
        output = _run_unittest(self.root, "tests.test_core.TestSize.test_boom")
        failure = build_test_feedback(output, self.root)["failures"][0]
        self.assertEqual(failure["kind"], "ERROR")
        self.assertEqual(failure["error"], "KeyError: 'missing'")
        self.assertEqual(failure["source_frame"], "pkg/core.py:6 in boom: raise KeyError('missing')")

    def test_multiple_failures(self) -> None:
        output = _run_unittest(self.root, "tests.test_core")
        self.assertEqual(len(parse_test_failures(output, self.root)), 2)

    def test_pytest_summary_line(self) -> None:
        output = "tests/test_core.py:9: AssertionError\nFAILED tests/test_core.py::TestSize::test_rejects_negative - AssertionError: ValueError not raised\n"
        failure = build_test_feedback(output, self.root)["failures"][0]
        self.assertEqual(failure["test"], "tests/test_core.py::TestSize::test_rejects_negative")
        self.assertEqual(failure["test_location"], "tests/test_core.py:9")
        self.assertIn("size(-1)", failure["test_source"])

    def test_import_crash_before_any_test_runs(self) -> None:
        (self.root / "pkg/core.py").write_text("def size(n):\n      if n < 0:\n    raise ValueError(n)\n")
        output = _run_unittest(self.root, "tests.test_core.TestSize.test_rejects_negative")
        feedback = build_test_feedback(output, self.root, edited_files=["pkg/core.py"])
        assert feedback is not None
        failure = feedback["failures"][0]
        self.assertEqual(failure["test"], "test collection")
        self.assertIn("IndentationError", failure["error"])
        self.assertTrue(failure["source_frame"].startswith("pkg/core.py:3"), failure)
        self.assertTrue(feedback["next_step"].startswith("The tests could not run"))

    def test_unrecognised_output(self) -> None:
        self.assertIsNone(build_test_feedback("Segmentation fault", self.root))

    def test_paths_outside_workspace_are_not_read(self) -> None:
        output = (
            "FAIL: test_x (tests.test_x.T.test_x)\n"
            "Traceback (most recent call last):\n"
            '  File "/etc/hosts", line 1, in test_x\n    x\nAssertionError: no\n'
        )
        failure = build_test_feedback(output, self.root)["failures"][0]
        self.assertNotIn("test_source", failure)


def _tool(name: str, args: dict) -> httpx2.Response:
    return httpx2.Response(200, json={
        "message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},
        "prompt_eval_count": 50, "eval_count": 20, "done_reason": "stop",
    })


class AgentIntegrationTests(unittest.TestCase):
    """Offline plumbing with a scripted mock model; not evidence of model behaviour."""

    STEPS = (
        ("read_file", {"path": "pkg/core.py"}),
        ("apply_patch", {"path": "pkg/core.py", "target": "    return n\n", "replacement": "    return abs(n)\n"}),
        ("run_tests", {}),
        ("read_file", {"path": "pkg/core.py"}),
        ("apply_patch", {"path": "pkg/core.py", "target": "    return abs(n)\n",
                         "replacement": "    if n < 0:\n        raise ValueError(n)\n    return n\n"}),
        ("run_tests", {}),
    )

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_agent(self, condition: str):
        root = Path(self.tmp.name) / condition
        root.mkdir()
        _make_project(root)
        seen: list[dict] = []
        state = {"n": 0}

        def responder(request: httpx2.Request) -> httpx2.Response:
            seen.append(json.loads(request.content))
            step = self.STEPS[min(state["n"], len(self.STEPS) - 1)]
            state["n"] += 1
            return _tool(*step)

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        config = OllamaAgentConfig(max_turns=8, allow_local_inference=True)
        try:
            run = OllamaTargetAgent(config, http_client=client).run_task(
                task_id="feedback",
                issue_description="size must reject negative numbers",
                test_command=[sys.executable, "-m", "unittest", "tests.test_core.TestSize.test_rejects_negative"],
                workspace=root,
                condition=condition,
                max_tokens_budget=100_000,
                max_context_tokens_per_turn=4096,
            )
        finally:
            client.close()
        return run, seen

    def test_early_stop_ends_after_first_failed_tests(self) -> None:
        run, _ = self.run_agent("early_stop")
        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "early_stop_failed_verification")
        self.assertEqual(run.turns, 3)

    def test_retry_arm_allows_one_corrected_patch(self) -> None:
        run, seen = self.run_agent("retry_early_stop")
        self.assertTrue(run.success, run.failure_reason)
        self.assertIsNone(run.test_feedback)
        tool_messages = [m["content"] for m in seen[3]["messages"] if m["role"] == "tool"]
        self.assertIn("stderr", json.loads(tool_messages[-1]))

    def test_full_output_is_never_sent_to_the_model(self) -> None:
        for condition in ("retry_early_stop", "feedback_early_stop"):
            _run, seen = self.run_agent(condition)
            for request in seen:
                for message in request["messages"]:
                    self.assertNotIn("full_output_tail", message["content"])

    def test_feedback_arm_replaces_raw_output(self) -> None:
        run, seen = self.run_agent("feedback_early_stop")
        self.assertTrue(run.success, run.failure_reason)
        self.assertEqual(run.test_feedback, FEEDBACK_VERSION)
        self.assertEqual(run.test_feedback_count, 1)
        result = json.loads([m["content"] for m in seen[3]["messages"] if m["role"] == "tool"][-1])
        self.assertNotIn("stderr", result)
        self.assertEqual(result["test_feedback"]["failures"][0]["called_symbols"],
                         [{"name": "size", "defined_in": "pkg/core.py"}])


class ProtocolTests(unittest.TestCase):
    def test_frozen_protocol(self) -> None:
        from tokenpilot.benchmark.protocol import (
            ExperimentProtocol,
            create_stage11b_test_feedback_protocol,
        )

        root = Path(__file__).resolve().parents[1] / "benchmarks/protocols"
        for revision, name in ((1, "stage11b_test_feedback_development.json"),
                               (2, "stage11b_test_feedback_development_v2.json")):
            frozen = ExperimentProtocol.from_dict(json.loads((root / name).read_text(encoding="utf-8")))
            self.assertEqual(frozen.protocol_hash, create_stage11b_test_feedback_protocol(revision=revision).protocol_hash)
        built = create_stage11b_test_feedback_protocol()
        data = built.to_dict()
        self.assertEqual(len({json.dumps(v, sort_keys=True) for v in data["canonical_prompts"]["arm_prompts"].values()}), 1)
        self.assertNotIn("holdout", {a["split"] for a in data["attempt_matrix"]})


if __name__ == "__main__":
    unittest.main()
