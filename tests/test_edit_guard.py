"""Stage 11B edit guard: re-indentation, compile check, no-op rejection."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import httpx2

from aurolio.edit_guard import (
    EDIT_GUARD_VERSION,
    guard_python_edit,
    repair_continuation_indentation,
)
from aurolio.reliability import ToolErrorCategory, classify_tool_error
from tokenpilot.ollama_agent import CodingToolExecutor, OllamaAgentConfig, OllamaTargetAgent

SOURCE = (
    "def increment(field):\n"
    "    def transform(doc):\n"
    "        doc[field] += 1\n"
    "\n"
    "    return transform\n"
)
BROKEN_REPLACEMENT = "if isinstance(doc[field], bool):\n    raise TypeError(field)\ndoc[field] += 1"


class GuardTests(unittest.TestCase):
    def test_reindents_continuation_lines_of_a_mid_line_insert(self) -> None:
        after = SOURCE.replace("doc[field] += 1", BROKEN_REPLACEMENT, 1)
        decision = guard_python_edit("ops.py", SOURCE, after)
        self.assertEqual(decision.action, "reindented")
        self.assertIn(
            "        if isinstance(doc[field], bool):\n"
            "            raise TypeError(field)\n"
            "        doc[field] += 1\n",
            decision.content,
        )

    def test_edit_that_already_compiles_is_untouched(self) -> None:
        after = SOURCE.replace("doc[field] += 1", "doc[field] += 2", 1)
        decision = guard_python_edit("ops.py", SOURCE, after)
        self.assertEqual((decision.action, decision.content), ("apply", after))

    def test_unrepairable_syntax_error_is_rejected_with_excerpt(self) -> None:
        after = SOURCE.replace("doc[field] += 1", "doc[field] +=", 1)
        decision = guard_python_edit("ops.py", SOURCE, after)
        self.assertEqual(decision.action, "reject")
        self.assertEqual(decision.category, "EDIT_SYNTAX_ERROR")
        self.assertIn("at line 3", decision.message)
        self.assertIn("   3         doc[field] +=", decision.message)

    def test_no_op_is_rejected(self) -> None:
        decision = guard_python_edit("ops.py", SOURCE, SOURCE)
        self.assertEqual((decision.action, decision.category), ("reject", "NO_OP_EDIT"))

    def test_files_that_did_not_compile_and_non_python_files_are_not_judged(self) -> None:
        self.assertEqual(guard_python_edit("ops.py", "def (:\n", "def ((:\n").action, "apply")
        self.assertEqual(guard_python_edit("notes.md", "a\n", "  b\nc\n").action, "apply")

    def test_repair_returns_none_without_base_indentation(self) -> None:
        self.assertIsNone(repair_continuation_indentation("x = 1\n", "x = 2\ny = 3\n"))

    def test_error_messages_are_classified(self) -> None:
        after = SOURCE.replace("doc[field] += 1", "doc[field] +=", 1)
        reject = guard_python_edit("ops.py", SOURCE, after)
        self.assertEqual(classify_tool_error({"status": "error", "error": reject.message}),
                         ToolErrorCategory.EDIT_SYNTAX_ERROR)
        noop = guard_python_edit("ops.py", SOURCE, SOURCE)
        self.assertEqual(classify_tool_error({"status": "error", "error": noop.message}),
                         ToolErrorCategory.NO_OP_EDIT)


class ExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "ops.py").write_text(SOURCE)
        self.executor = CodingToolExecutor(self.root, [sys.executable, "-c", "pass"])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def patch(self, target: str, replacement: str) -> dict:
        return self.executor.execute("apply_patch", {"path": "ops.py", "target": target, "replacement": replacement})

    def test_without_guard_the_broken_edit_is_written(self) -> None:
        result = self.patch("doc[field] += 1", BROKEN_REPLACEMENT)
        self.assertEqual(result["status"], "success")
        with self.assertRaises(SyntaxError):
            compile((self.root / "ops.py").read_text(), "ops.py", "exec")

    def test_guard_reindents_and_reports(self) -> None:
        self.executor.edit_guard = True
        result = self.patch("doc[field] += 1", BROKEN_REPLACEMENT)
        self.assertEqual(result["status"], "success")
        self.assertIn("reindented", result["matched_mode"])
        self.assertIn("edit_guard", result)
        compile((self.root / "ops.py").read_text(), "ops.py", "exec")
        self.assertEqual(self.executor.edit_guard_stats, {"reindented": 1, "rejected": 0})

    def test_guard_rejection_leaves_file_unchanged(self) -> None:
        self.executor.edit_guard = True
        result = self.patch("doc[field] += 1", "doc[field] +=")
        self.assertEqual(result["status"], "error")
        self.assertEqual((self.root / "ops.py").read_text(), SOURCE)
        self.assertEqual(self.executor.modified_files, ())
        no_op = self.patch("doc[field] += 1", "doc[field] += 1")
        self.assertIn("changes nothing", no_op["error"])


def _tool(name: str, args: dict) -> httpx2.Response:
    return httpx2.Response(200, json={
        "message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},
        "prompt_eval_count": 50, "eval_count": 20, "done_reason": "stop",
    })


class AgentTests(unittest.TestCase):
    """Offline plumbing with a scripted mock model; not evidence of model behaviour."""

    STEPS = (
        ("read_file", {"path": "ops.py"}),
        ("apply_patch", {"path": "ops.py", "target": "doc[field] += 1", "replacement": BROKEN_REPLACEMENT}),
        ("run_tests", {}),
    )
    TEST = (
        "from ops import increment\n"
        "d = {'v': True}\n"
        "try:\n    increment('v')(d)\nexcept TypeError:\n    pass\nelse:\n    raise SystemExit(1)\n"
    )

    def run_agent(self, condition: str):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "ops.py").write_text(SOURCE)
        state = {"n": 0}

        def responder(request: httpx2.Request) -> httpx2.Response:
            step = self.STEPS[min(state["n"], len(self.STEPS) - 1)]
            state["n"] += 1
            return _tool(*step)

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        try:
            return OllamaTargetAgent(OllamaAgentConfig(max_turns=6, allow_local_inference=True), http_client=client).run_task(
                task_id="guard", issue_description="Reject booleans", workspace=root, condition=condition,
                test_command=[sys.executable, "-c", self.TEST],
                max_tokens_budget=100_000, max_context_tokens_per_turn=4096,
            )
        finally:
            client.close()

    def test_guarded_arm_repairs_and_records(self) -> None:
        run = self.run_agent("guarded_early_stop")
        self.assertTrue(run.success, run.failure_reason)
        self.assertEqual(run.edit_guard, EDIT_GUARD_VERSION)
        self.assertEqual(run.edit_guard_reindented, 1)

    def test_unguarded_arm_breaks_the_module(self) -> None:
        run = self.run_agent("early_stop")
        self.assertFalse(run.success)
        self.assertIsNone(run.edit_guard)


class ProtocolTests(unittest.TestCase):
    def test_frozen_protocol(self) -> None:
        from tokenpilot.benchmark.protocol import (
            ExperimentProtocol,
            create_stage11b_edit_guard_protocol,
        )

        path = Path(__file__).resolve().parents[1] / "benchmarks/protocols/stage11b_edit_guard_development.json"
        frozen = ExperimentProtocol.from_dict(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(frozen.protocol_hash, create_stage11b_edit_guard_protocol().protocol_hash)
        self.assertNotIn("holdout", {a["split"] for a in frozen.to_dict()["attempt_matrix"]})



class StrongerModelProtocolTests(unittest.TestCase):
    def test_factory_requires_a_full_digest_and_mirrors_the_7b_design(self) -> None:
        from tokenpilot.benchmark.protocol import (
            create_stage11b_edit_guard_protocol,
            create_stage11b_stronger_model_protocol,
        )

        with self.assertRaises(ValueError):
            create_stage11b_stronger_model_protocol("abc")
        built = create_stage11b_stronger_model_protocol("0" * 64).to_dict()
        reference = create_stage11b_edit_guard_protocol().to_dict()
        self.assertEqual(built["target_model"], "qwen2.5-coder:14b")
        self.assertEqual(built["protocol_id"], "protocol-stage11b-stronger-model-qwen2.5-coder-14b-rep1")
        self.assertEqual(len(built["attempt_matrix"]), 15)
        self.assertEqual(
            [t["task_id"] for t in built["tasks"]], [t["task_id"] for t in reference["tasks"]],
        )
        self.assertEqual(
            built["canonical_prompts"]["arm_prompts"]["baseline"],
            reference["canonical_prompts"]["arm_prompts"]["baseline"],
        )
        self.assertNotIn("holdout", {a["split"] for a in built["attempt_matrix"]})


if __name__ == "__main__":
    unittest.main()
