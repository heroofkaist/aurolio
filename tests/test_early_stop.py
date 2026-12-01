"""Stage 11B early stopping: monitor rules, agent integration, grading invariance."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import httpx2

from aurolio.stopping import (
    STOP_POLICY_V2_VERSION,
    STOP_POLICY_VERSION,
    AttemptMonitor,
    StopPolicy,
    stop_policy_v2,
)
from tokenpilot.ollama_agent import OllamaAgentConfig, OllamaTargetAgent


class MonitorTests(unittest.TestCase):
    def test_no_edit_limit(self) -> None:
        monitor = AttemptMonitor(StopPolicy(max_turns_without_edit=3))
        self.assertIsNone(monitor.end_turn())
        self.assertIsNone(monitor.end_turn())
        self.assertEqual(monitor.end_turn(), "early_stop_no_edit")

    def test_edit_disables_no_edit_limit(self) -> None:
        monitor = AttemptMonitor(StopPolicy(max_turns_without_edit=2))
        monitor.observe_tool(edited=True)
        for _ in range(5):
            self.assertIsNone(monitor.end_turn())

    def test_failed_verification_counts_only_after_an_edit(self) -> None:
        monitor = AttemptMonitor()
        monitor.observe_tool(verification_failed=True)
        self.assertIsNone(monitor.end_turn())
        monitor.observe_tool(edited=True)
        self.assertIsNone(monitor.end_turn())
        monitor.observe_tool(verification_failed=True)
        self.assertEqual(monitor.end_turn(), "early_stop_failed_verification")

    def test_generation_abort(self) -> None:
        self.assertEqual(AttemptMonitor().observe_generation_abort(), "early_stop_generation_aborted")
        self.assertIsNone(AttemptMonitor(StopPolicy(stop_on_generation_abort=False)).observe_generation_abort())

    def test_disabled_limits_and_validation(self) -> None:
        monitor = AttemptMonitor(StopPolicy(max_turns_without_edit=None, max_failed_verifications=None))
        monitor.observe_tool(edited=True)
        monitor.observe_tool(verification_failed=True)
        for _ in range(10):
            self.assertIsNone(monitor.end_turn())
        with self.assertRaises(ValueError):
            StopPolicy(max_turns_without_edit=0)
        with self.assertRaises(ValueError):
            OllamaAgentConfig(early_stop="v0")


class StopPolicyV2Tests(unittest.TestCase):
    """Stage 11E: the two repairs v1 cut off in Stage 11D must survive v2."""

    def test_rejected_edit_counts_as_progress(self) -> None:
        v1, v2 = AttemptMonitor(), AttemptMonitor(stop_policy_v2())
        for monitor in (v1, v2):
            monitor.observe_tool(edit_attempted=True)  # apply_patch rejected
            for _ in range(4):
                monitor.end_turn()
        self.assertEqual(v1.end_turn(), "early_stop_no_edit")
        self.assertIsNone(v2.end_turn())

    def test_second_patch_allowed_after_failed_tests(self) -> None:
        v1, v2 = AttemptMonitor(), AttemptMonitor(stop_policy_v2())
        for monitor in (v1, v2):
            monitor.observe_tool(edited=True)
            monitor.observe_tool(verification_failed=True)
        self.assertEqual(v1.end_turn(), "early_stop_failed_verification")
        self.assertIsNone(v2.end_turn())
        v2.observe_tool(edited=True)
        v2.observe_tool(verification_failed=True)
        self.assertEqual(v2.end_turn(), "early_stop_failed_verification")

    def test_still_stops_without_any_edit_attempt(self) -> None:
        monitor = AttemptMonitor(stop_policy_v2())
        reasons = [monitor.end_turn() for _ in range(5)]
        self.assertEqual(reasons[-1], "early_stop_no_edit")

    def test_describe_keeps_v1_string_and_marks_v2(self) -> None:
        self.assertNotIn("count_edit_attempts", StopPolicy().describe())
        self.assertTrue(stop_policy_v2().describe().startswith(STOP_POLICY_V2_VERSION))
        self.assertIn("count_edit_attempts=True", stop_policy_v2().describe())


def _tool(name: str, args: dict) -> httpx2.Response:
    return httpx2.Response(200, json={
        "message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},
        "prompt_eval_count": 50, "eval_count": 20, "done_reason": "stop",
    })


def _script(steps):
    """Each step is ("tool", name, args) or ("http", status, body). The last step repeats."""
    state = {"n": 0}

    def responder(request: httpx2.Request) -> httpx2.Response:
        step = steps[min(state["n"], len(steps) - 1)]
        state["n"] += 1
        if step[0] == "http":
            return httpx2.Response(step[1], json={"error": step[2]})
        return _tool(step[1], step[2])

    return responder


READ = ("tool", "read_file", {"path": "main.py"})
GOOD_PATCH = ("tool", "apply_patch", {"path": "main.py", "target": "x = 1\n", "replacement": "x = 2\n"})
BAD_PATCH = ("tool", "apply_patch", {"path": "main.py", "target": "x = 1\n", "replacement": "x = 3\n"})
TESTS = ("tool", "run_tests", {})
ABORT = ("http", 500, "prediction aborted, token repeat limit reached")


class AgentIntegrationTests(unittest.TestCase):
    """Offline plumbing with a scripted mock model; not evidence of model behaviour."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)
        (self.workspace / "main.py").write_text("x = 1\n", encoding="utf-8")
        (self.workspace / "other.py").write_text("y = 1\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_agent(self, condition: str, steps):
        client = httpx2.Client(transport=httpx2.MockTransport(_script(steps)))
        config = OllamaAgentConfig(max_turns=8, allow_local_inference=True)
        try:
            return OllamaTargetAgent(config, http_client=client).run_task(
                task_id="early-stop",
                issue_description="Set x to 2",
                test_command=["python3", "-c", "assert 'x = 2' in open('main.py').read()"],
                workspace=self.workspace,
                condition=condition,
                max_tokens_budget=100_000,
                max_context_tokens_per_turn=4096,
            )
        finally:
            client.close()

    def test_success_is_unchanged(self) -> None:
        for condition in ("baseline", "early_stop", "reliable_early_stop"):
            with self.subTest(condition=condition):
                (self.workspace / "main.py").write_text("x = 1\n", encoding="utf-8")
                run = self.run_agent(condition, [READ, GOOD_PATCH, TESTS])
                self.assertTrue(run.success, run.failure_reason)
                self.assertEqual(run.turns, 3)
                self.assertIsNone(run.early_stop_reason)

    def test_no_edit_stops_after_five_turns(self) -> None:
        reads = [("tool", "read_file", {"path": p}) for p in ("main.py", "other.py")]
        steps = reads + [("tool", "search_code", {"query": f"q{i}"}) for i in range(10)]
        baseline = self.run_agent("baseline", steps)
        stopped = self.run_agent("early_stop", steps)
        self.assertEqual(baseline.turns, 8)
        self.assertEqual(stopped.turns, 5)
        self.assertEqual(stopped.failure_reason, "early_stop_no_edit")
        self.assertTrue(stopped.early_stop_policy.startswith(STOP_POLICY_VERSION))
        self.assertLess(stopped.input_tokens, baseline.input_tokens)

    def test_v2_arm_allows_a_second_patch(self) -> None:
        steps = [READ, BAD_PATCH, TESTS, READ, ("tool", "apply_patch", {"path": "main.py", "target": "x = 3\n", "replacement": "x = 2\n"}), TESTS]
        run = self.run_agent("guarded_early_stop_v2", steps)
        self.assertTrue(run.success, run.failure_reason)
        self.assertTrue(run.early_stop_policy.startswith(STOP_POLICY_V2_VERSION))

    def test_failed_verification_stops(self) -> None:
        steps = [READ, BAD_PATCH, TESTS, READ, GOOD_PATCH, TESTS]
        baseline = self.run_agent("baseline", steps)
        (self.workspace / "main.py").write_text("x = 1\n", encoding="utf-8")
        stopped = self.run_agent("early_stop", steps)
        self.assertEqual(stopped.failure_reason, "early_stop_failed_verification")
        self.assertEqual(stopped.turns, 3)
        self.assertFalse(stopped.success)
        self.assertNotEqual(baseline.failure_reason, "early_stop_failed_verification")

    def test_generation_abort_ends_attempt_with_complete_telemetry(self) -> None:
        run = self.run_agent("early_stop", [READ, ABORT, GOOD_PATCH, TESTS])
        self.assertEqual(run.failure_reason, "early_stop_generation_aborted")
        self.assertTrue(run.telemetry_complete)
        self.assertEqual(run.usage_upper_bound_tokens, 4096)
        self.assertEqual(run.provider_errors_recovered, 0)

    def test_baseline_abort_stays_fail_closed(self) -> None:
        run = self.run_agent("baseline", [READ, ABORT])
        self.assertEqual(run.failure_reason, "ollama_http_500")
        self.assertIsNone(run.early_stop_policy)

    def test_stopping_never_changes_grading(self) -> None:
        run = self.run_agent("early_stop", [READ, GOOD_PATCH, ABORT])
        self.assertTrue(run.success)
        self.assertIsNone(run.failure_reason)
        self.assertEqual(run.early_stop_reason, "early_stop_generation_aborted")


class ContextGuardTests(unittest.TestCase):
    """The attempt ends before a prompt could overflow the context; grading still runs."""

    def run_with_prompt_size(self, prompt_tokens: int, steps, guard: int | None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "main.py").write_text("x = 1\n", encoding="utf-8")
        state = {"n": 0}

        def responder(request: httpx2.Request) -> httpx2.Response:
            step = steps[min(state["n"], len(steps) - 1)]
            state["n"] += 1
            return httpx2.Response(200, json={
                "message": {"role": "assistant", "content": "",
                            "tool_calls": [{"function": {"name": step[1], "arguments": step[2]}}]},
                "prompt_eval_count": prompt_tokens, "eval_count": 20, "done_reason": "stop",
            })

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        try:
            return OllamaTargetAgent(OllamaAgentConfig(max_turns=8, allow_local_inference=True), http_client=client).run_task(
                task_id="ctx", issue_description="Set x to 2", workspace=root,
                test_command=["python3", "-c", "assert 'x = 2' in open('main.py').read()"],
                max_tokens_budget=100_000, max_context_tokens_per_turn=16_384, context_guard_tokens=guard,
            )
        finally:
            client.close()

    def test_guard_ends_attempt_and_reports_reason(self) -> None:
        run = self.run_with_prompt_size(13_000, [READ, READ, READ], guard=12_860)
        self.assertEqual(run.turns, 1)
        self.assertEqual(run.failure_reason, "context_budget_exhausted")
        self.assertTrue(run.telemetry_complete)

    def test_guard_never_changes_grading(self) -> None:
        run = self.run_with_prompt_size(13_000, [GOOD_PATCH, TESTS], guard=12_860)
        self.assertTrue(run.success, run.failure_reason)
        self.assertIsNone(run.failure_reason)

    def test_no_guard_keeps_old_behaviour(self) -> None:
        run = self.run_with_prompt_size(13_000, [READ, READ, READ], guard=None)
        self.assertGreater(run.turns, 1)
        self.assertNotEqual(run.failure_reason, "context_budget_exhausted")


class ProtocolTests(unittest.TestCase):
    def test_frozen_protocol(self) -> None:
        from tokenpilot.benchmark.protocol import (
            ExperimentProtocol,
            create_stage11b_early_stop_protocol,
        )

        built = create_stage11b_early_stop_protocol()
        path = Path(__file__).resolve().parents[1] / "benchmarks/protocols/stage11b_early_stop_development.json"
        frozen = ExperimentProtocol.from_dict(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(frozen.protocol_hash, built.protocol_hash)
        data = built.to_dict()
        arms = data["canonical_prompts"]["arm_prompts"]
        self.assertEqual(len({json.dumps(v, sort_keys=True) for v in arms.values()}), 1)
        self.assertNotIn("holdout", {a["split"] for a in data["attempt_matrix"]})
        positions: Counter[str] = Counter()
        for index, (_task, condition, _rep) in enumerate(data["execution_order"][:16]):
            positions[condition] += index % 4
        self.assertEqual(len(set(positions.values())), 1)


if __name__ == "__main__":
    unittest.main()
