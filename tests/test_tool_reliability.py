"""Stage 11B tool-call reliability: repairs, typed errors, path resolution, repeat blocking."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import httpx2

from aurolio.diagnostics import diagnose_runs, load_runs
from aurolio.reliability import (
    RELIABILITY_VERSION,
    PathResolver,
    ToolCallGuard,
    ToolErrorCategory,
    canonical_tool_name,
    classify_tool_error,
    coding_tool_specs,
    normalize_tool_call,
)
from tokenpilot.ollama_agent import (
    CodingToolExecutor,
    OllamaAgentConfig,
    OllamaTargetAgent,
    _extract_tool_calls,
)

SPECS = coding_tool_specs()


class NormalizeToolCallTests(unittest.TestCase):
    def test_tool_name_aliases_and_case(self) -> None:
        names = list(SPECS)
        self.assertEqual(canonical_tool_name("read_file", names), "read_file")
        self.assertEqual(canonical_tool_name("readFile", names), "read_file")
        self.assertEqual(canonical_tool_name("functions.cat", names), "read_file")
        self.assertEqual(canonical_tool_name("grep", names), "search_code")
        self.assertEqual(canonical_tool_name("ls", names), "list_files")
        self.assertEqual(canonical_tool_name("pytest", names), "run_tests")
        self.assertIsNone(canonical_tool_name("delete_everything", names))

    def test_alias_is_ignored_when_target_tool_is_not_available(self) -> None:
        self.assertIsNone(canonical_tool_name("cat", ["list_files"]))

    def test_argument_aliases_and_integer_coercion(self) -> None:
        prepared = normalize_tool_call("read_file", {"file_path": "a.py", "start": "3", "end_line": 9.0}, SPECS)
        self.assertIsNone(prepared.error)
        self.assertEqual(prepared.arguments, {"path": "a.py", "start_line": 3, "end_line": 9})
        kinds = sorted(r.kind for r in prepared.repairs)
        self.assertEqual(kinds, ["argument_name", "argument_name", "argument_type", "argument_type"])

    def test_list_files_accepts_path_as_directory(self) -> None:
        prepared = normalize_tool_call("list_files", {"path": "src"}, SPECS)
        self.assertEqual(prepared.arguments, {"directory": "src"})

    def test_string_arguments_are_parsed(self) -> None:
        prepared = normalize_tool_call("search_code", '{"pattern": "foo"}', SPECS)
        self.assertEqual(prepared.arguments, {"query": "foo"})

    def test_read_only_tool_drops_unknown_arguments(self) -> None:
        prepared = normalize_tool_call("read_file", {"path": "a.py", "encoding": "utf-8"}, SPECS)
        self.assertIsNone(prepared.error)
        self.assertEqual(prepared.arguments, {"path": "a.py"})
        self.assertEqual(prepared.repairs[0].kind, "dropped_argument")

    def test_editing_tool_rejects_unknown_arguments(self) -> None:
        prepared = normalize_tool_call(
            "apply_patch", {"path": "a.py", "target": "x", "replacement": "y", "replace_all": True}, SPECS
        )
        self.assertIsNotNone(prepared.error)
        assert prepared.error is not None
        self.assertEqual(prepared.error.category, ToolErrorCategory.UNEXPECTED_ARGUMENT)

    def test_missing_argument_has_usage_hint(self) -> None:
        prepared = normalize_tool_call("apply_patch", {"path": "a.py", "replacement": "y"}, SPECS)
        assert prepared.error is not None
        self.assertEqual(prepared.error.category, ToolErrorCategory.MISSING_ARGUMENT)
        self.assertIn("target", prepared.error.message)
        self.assertIn("apply_patch(", prepared.error.hint)

    def test_uncoercible_type_is_rejected(self) -> None:
        prepared = normalize_tool_call("read_file", {"path": "a.py", "start_line": "three"}, SPECS)
        assert prepared.error is not None
        self.assertEqual(prepared.error.category, ToolErrorCategory.INVALID_ARGUMENT)

    def test_bool_is_not_accepted_as_int(self) -> None:
        prepared = normalize_tool_call("read_file", {"path": "a.py", "start_line": True}, SPECS)
        assert prepared.error is not None
        self.assertEqual(prepared.error.category, ToolErrorCategory.INVALID_ARGUMENT)

    def test_unknown_tool(self) -> None:
        prepared = normalize_tool_call("rm_rf", {}, SPECS)
        assert prepared.error is not None
        self.assertEqual(prepared.error.category, ToolErrorCategory.UNKNOWN_TOOL)
        self.assertEqual(prepared.error.to_result()["status"], "error")


class PathResolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "proj"
        (self.root / "src/pkg").mkdir(parents=True)
        (self.root / "src/other").mkdir(parents=True)
        (self.root / "tests").mkdir()
        (self.root / "src/pkg/models.py").write_text("x = 1\n")
        (self.root / "src/pkg/utils.py").write_text("")
        (self.root / "src/other/utils.py").write_text("")
        (self.root / "tests/test_models.py").write_text("")
        (self.root / ".hidden").mkdir()
        (self.root / ".hidden/secret.py").write_text("")
        self.resolver = PathResolver(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_exact_path(self) -> None:
        self.assertEqual(self.resolver.resolve("src/pkg/models.py").status, "exact")

    def test_cleans_prefixes(self) -> None:
        for raw in ("./src/pkg/models.py", "/src/pkg/models.py", "proj/src/pkg/models.py", "`src/pkg/models.py`", "b/src/pkg/models.py"):
            with self.subTest(raw=raw):
                res = self.resolver.resolve(raw)
                self.assertEqual((res.status, res.path), ("repaired", "src/pkg/models.py"))

    def test_unique_suffix(self) -> None:
        res = self.resolver.resolve("pkg/models.py", allow_basename=False)
        self.assertEqual((res.status, res.path), ("repaired", "src/pkg/models.py"))

    def test_unique_basename_only_when_allowed(self) -> None:
        self.assertEqual(self.resolver.resolve("models.py").path, "src/pkg/models.py")
        res = self.resolver.resolve("models.py", allow_basename=False)
        self.assertEqual(res.status, "ambiguous")
        self.assertEqual(res.candidates, ("src/pkg/models.py",))

    def test_ambiguous_basename(self) -> None:
        res = self.resolver.resolve("utils.py")
        self.assertEqual(res.status, "ambiguous")
        self.assertEqual(res.candidates, ("src/other/utils.py", "src/pkg/utils.py"))

    def test_missing_with_close_candidates(self) -> None:
        res = self.resolver.resolve("src/pkg/model.py")
        self.assertEqual(res.status, "missing")
        self.assertIn("src/pkg/models.py", res.candidates)

    def test_directories(self) -> None:
        self.assertEqual(self.resolver.resolve("pkg", kind="dir").path, "src/pkg")
        self.assertEqual(self.resolver.resolve(".", kind="dir").status, "exact")

    def test_never_resolves_hidden_outside_or_symlinked_files(self) -> None:
        self.assertEqual(self.resolver.resolve("secret.py").status, "missing")
        self.assertEqual(self.resolver.resolve("../proj/src/pkg/models.py").status, "repaired")
        outside = Path(self.tmp.name) / "outside.py"
        outside.write_text("")
        self.assertEqual(self.resolver.resolve("outside.py").status, "missing")
        if hasattr(os, "symlink"):
            os.symlink(outside, self.root / "src/link.py")
            self.resolver.invalidate()
            self.assertEqual(self.resolver.resolve("link.py").status, "missing")


class GuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "src").mkdir()
        (self.root / "src/main.py").write_text("x = 1\n")
        self.guard = ToolCallGuard(SPECS, workspace_root=self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_repairs_are_recorded_and_reported(self) -> None:
        prepared = self.guard.prepare("cat", {"file": "main.py"}, turn=1)
        self.assertTrue(prepared.executable)
        self.assertEqual(prepared.arguments, {"path": "src/main.py"})
        reviewed = self.guard.review(prepared, {"status": "ok", "content": "x = 1\n"})
        self.assertEqual(reviewed["repaired_call"]["arguments"], {"path": "src/main.py"})
        self.assertEqual(self.guard.stats.repaired_calls, 1)

    def test_missing_path_is_typed_before_execution(self) -> None:
        prepared = self.guard.prepare("read_file", {"path": "src/mian.py"})
        assert prepared.error is not None
        result = prepared.error.to_result()
        self.assertEqual(result["error_category"], "PATH_NOT_FOUND")
        self.assertEqual(result["candidates"], ["src/main.py"])
        self.assertEqual(self.guard.stats.errors["PATH_NOT_FOUND"], 1)

    def test_identical_call_is_blocked_until_workspace_changes(self) -> None:
        first = self.guard.prepare("search_code", {"query": "x"}, turn=1)
        self.guard.review(first, {"status": "ok", "matches": []})
        repeat = self.guard.prepare("search_code", {"query": "x"}, turn=2)
        self.assertFalse(repeat.executable)
        assert repeat.cached_result is not None
        self.assertEqual(repeat.cached_result["status"], "skipped")
        self.assertIn("turn 1", repeat.cached_result["note"])
        self.assertEqual(self.guard.stats.blocked_repeats, 1)

        edit = self.guard.prepare("apply_patch", {"path": "src/main.py", "target": "x = 1", "replacement": "x = 2"})
        self.guard.review(edit, {"status": "success"})
        again = self.guard.prepare("search_code", {"query": "x"}, turn=3)
        self.assertTrue(again.executable)

    def test_failed_call_may_be_retried(self) -> None:
        call = self.guard.prepare("run_tests", {})
        reviewed = self.guard.review(call, {"status": "error", "error": "Cannot run tests before applying a fix."})
        self.assertEqual(reviewed["error_category"], "PRECONDITION_FAILED")
        self.assertIn("hint", reviewed)
        self.assertTrue(self.guard.prepare("run_tests", {}).executable)

    def test_max_identical_calls_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            ToolCallGuard(SPECS, max_identical_calls=0)

    def test_stats_dict(self) -> None:
        self.guard.prepare("nope", {})
        stats = self.guard.stats.to_dict()
        self.assertEqual(stats["version"], RELIABILITY_VERSION)
        self.assertEqual(stats["errors"], {"UNKNOWN_TOOL": 1})


class ClassifyExecutorErrorsTests(unittest.TestCase):
    """Categories for the error messages the coding executor actually produces."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "main.py").write_text("x = 1\nx = 1\n")
        self.executor = CodingToolExecutor(self.root, ["python3", "-c", "pass"], require_modifications_for_tests=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def category(self, name: str, args: dict) -> ToolErrorCategory:
        result = self.executor.execute(name, args)
        self.assertEqual(result["status"], "error", result)
        return classify_tool_error(result)

    def test_categories(self) -> None:
        self.assertEqual(self.category("read_file", {"path": "missing.py"}), ToolErrorCategory.PATH_NOT_FOUND)
        self.assertEqual(self.category("list_files", {"directory": "main.py"}), ToolErrorCategory.NOT_A_DIRECTORY)
        self.assertEqual(self.category("read_file", {"path": "../etc/passwd"}), ToolErrorCategory.PERMISSION_DENIED)
        self.assertEqual(self.category("run_tests", {}), ToolErrorCategory.PRECONDITION_FAILED)
        self.assertEqual(self.category("nope", {}), ToolErrorCategory.UNKNOWN_TOOL)
        self.assertEqual(
            self.category("apply_patch", {"path": "main.py", "target": "y = 3", "replacement": "y"}),
            ToolErrorCategory.PATCH_TARGET_NOT_FOUND,
        )
        self.assertEqual(
            self.category("apply_patch", {"path": "main.py", "target": "x = 1", "replacement": "x = 2"}),
            ToolErrorCategory.PATCH_TARGET_AMBIGUOUS,
        )
        self.assertEqual(
            self.category("apply_patch", {"path": "main.py", "target": "x = 1", "replacement": "x", "expected_file_hash": "0" * 64}),
            ToolErrorCategory.STALE_FILE,
        )


class ExtractionTests(unittest.TestCase):
    def test_malformed_native_call_is_dropped_by_default_and_kept_with_repair(self) -> None:
        msg = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "readFile", "arguments": {"file_path": "a.py"}}}]}
        self.assertEqual(_extract_tool_calls(msg), [])
        kept = _extract_tool_calls(msg, repair=True)
        self.assertEqual(kept[0]["function"], {"name": "readFile", "arguments": {"file_path": "a.py"}})

    def test_valid_call_is_unchanged_with_repair(self) -> None:
        msg = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}]}
        self.assertEqual(_extract_tool_calls(msg)[0]["function"], _extract_tool_calls(msg, repair=True)[0]["function"])

    def test_config_rejects_unknown_reliability_version(self) -> None:
        with self.assertRaises(ValueError):
            OllamaAgentConfig(tool_reliability="v0")
        self.assertEqual(OllamaAgentConfig(tool_reliability=RELIABILITY_VERSION).tool_reliability, RELIABILITY_VERSION)
        self.assertIsNone(OllamaAgentConfig().tool_reliability)


def _scripted_model(calls: tuple[tuple[str, dict], ...]):
    """Mock Ollama endpoint that returns one native tool call per turn."""
    state = {"turn": 0}

    def responder(request: httpx2.Request) -> httpx2.Response:
        index = min(state["turn"], len(calls) - 1)
        state["turn"] += 1
        name, args = calls[index]
        return httpx2.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},
                "prompt_eval_count": 50,
                "eval_count": 20,
                "done_reason": "stop",
            },
        )

    return responder


class AgentIntegrationTests(unittest.TestCase):
    """Offline plumbing test with a scripted mock model; not evidence of model behaviour."""

    CALLS = (
        ("readFile", {"file_path": "main.py"}),
        ("apply_patch", {"path": "pkg/main.py", "old_code": "x = 1\n", "new_code": "x = 2\n"}),
        ("run_tests", {}),
    )

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)
        (self.workspace / "src/pkg").mkdir(parents=True)
        (self.workspace / "src/pkg/main.py").write_text("x = 1\n", encoding="utf-8")
        self.test_command = ["python3", "-c", "assert 'x = 2' in open('src/pkg/main.py').read()"]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_agent(self, reliability: str | None):
        client = httpx2.Client(transport=httpx2.MockTransport(_scripted_model(self.CALLS)))
        config = OllamaAgentConfig(max_turns=5, allow_local_inference=True, tool_reliability=reliability)
        try:
            return OllamaTargetAgent(config, http_client=client).run_task(
                task_id="reliability-plumbing",
                issue_description="Set x to 2",
                test_command=self.test_command,
                workspace=self.workspace,
            )
        finally:
            client.close()

    def test_repairs_let_the_scripted_run_succeed(self) -> None:
        run = self.run_agent(RELIABILITY_VERSION)
        self.assertTrue(run.success, run.failure_reason)
        self.assertEqual(run.tool_reliability, RELIABILITY_VERSION)
        self.assertEqual(run.tool_call_repairs, 2)
        self.assertEqual(run.rejected_tool_calls, 0)
        self.assertEqual(json.loads(json.dumps(run.tool_error_categories)), {})

    def test_same_script_fails_without_reliability_layer(self) -> None:
        run = self.run_agent(None)
        self.assertFalse(run.success)
        self.assertIsNone(run.tool_reliability)
        self.assertEqual(run.tool_call_repairs, 0)


class DiagnosticsTests(unittest.TestCase):
    def test_summary_of_recorded_runs(self) -> None:
        runs = [
            {"condition": "baseline", "success": False, "failure_reason": "invalid_tool_arguments",
             "tool_calls": 2, "failed_tool_calls": 2,
             "turn_diagnostics": [{"tool_names": ["read_file"]}, {"tool_names": ["read_file"]}]},
            {"condition": "baseline", "success": False, "failure_reason": "turn_limit_reached",
             "tool_calls": 4, "failed_tool_calls": 0,
             "turn_diagnostics": [{"tool_names": ["search_code"]}] * 3
             + [{"tool_names": [], "is_recovery": True, "recovery_for": "no_tool_called"}]},
            {"condition": "reliable", "success": True, "tool_calls": 3, "failed_tool_calls": 0,
             "tool_reliability": RELIABILITY_VERSION, "tool_call_repairs": 2,
             "tool_error_categories": {"PATH_NOT_FOUND": 1}, "turn_diagnostics": []},
        ]
        report = diagnose_runs(runs)
        self.assertEqual(report["attempts"], 3)
        self.assertEqual(report["invalid_tool_argument_aborts"], 1)
        base = report["conditions"]["baseline"]
        self.assertEqual(base["failed_tool_call_rate"], 0.3333)
        self.assertEqual(base["recovery_turns"], {"no_tool_called": 1})
        self.assertEqual(base["runs_with_repeated_action_streak"], {"search_code": 1})
        reliable = report["conditions"]["reliable"]
        self.assertEqual(reliable["successes"], 1)
        self.assertEqual(reliable["tool_call_repairs"], 2)
        self.assertEqual(reliable["tool_error_categories"], {"PATH_NOT_FOUND": 1})

    def test_load_runs_from_bundle_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "runs.jsonl").write_text('{"condition": "a", "success": true}\n\n', encoding="utf-8")
            self.assertEqual(load_runs(Path(tmp)), [{"condition": "a", "success": True}])
            (Path(tmp) / "runs.jsonl").write_text("[1]\n", encoding="utf-8")
            with self.assertRaises(TypeError):
                load_runs(Path(tmp))

    def test_stage10g_bundle_is_readable(self) -> None:
        bundle = Path(__file__).resolve().parents[1] / "benchmarks/evidence/stage10g_sealed_readiness"
        report = diagnose_runs(load_runs(bundle))
        self.assertEqual(report["attempts"], 42)
        self.assertEqual(report["conditions"]["baseline"]["failure_reasons"]["invalid_tool_arguments"], 12)


class ProviderParseErrorRecoveryTests(unittest.TestCase):
    """Offline plumbing test: Ollama returns HTTP 500 when it cannot parse the model's tool call."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)
        (self.workspace / "main.py").write_text("x = 1\n", encoding="utf-8")
        self.test_command = ["python3", "-c", "assert 'x = 2' in open('main.py').read()"]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    PARSE_ERROR = "error parsing tool call: raw={name: ...}, err=unexpected end of JSON input"

    def run_agent(self, condition: str, failures: int, body: str = PARSE_ERROR):
        good = _scripted_model((
            ("read_file", {"path": "main.py"}),
            ("apply_patch", {"path": "main.py", "target": "x = 1\n", "replacement": "x = 2\n"}),
            ("run_tests", {}),
        ))
        state = {"n": 0}

        def responder(request: httpx2.Request) -> httpx2.Response:
            state["n"] += 1
            if state["n"] <= failures:
                return httpx2.Response(500, json={"error": body})
            return good(request)

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        config = OllamaAgentConfig(max_turns=6, allow_local_inference=True, max_invalid_arg_recoveries=2)
        try:
            return OllamaTargetAgent(config, http_client=client).run_task(
                task_id="provider-parse",
                issue_description="Set x to 2",
                test_command=self.test_command,
                workspace=self.workspace,
                condition=condition,
                max_tokens_budget=50_000,
                max_context_tokens_per_turn=4096,
            )
        finally:
            client.close()

    def test_reliable_arm_recovers_and_charges_upper_bound(self) -> None:
        run = self.run_agent("reliable_tools", failures=1)
        self.assertTrue(run.success, run.failure_reason)
        self.assertTrue(run.telemetry_complete)
        self.assertEqual(run.provider_errors_recovered, 1)
        self.assertEqual(run.usage_upper_bound_tokens, 4096)
        self.assertEqual(run.tool_error_categories.get("PROVIDER_TOOL_PARSE_ERROR"), 1)
        self.assertEqual(run.input_tokens, 4096 + 3 * 50)
        self.assertEqual(sum(t.prompt_tokens or 0 for t in run.turn_diagnostics), run.input_tokens)

    def test_consecutive_parse_errors_stop_at_the_invalid_call_limit(self) -> None:
        run = self.run_agent("reliable_tools", failures=5)
        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "invalid_tool_arguments")
        self.assertEqual(run.provider_errors_recovered, 1)

    def test_reliable_arm_recovers_from_aborted_generation(self) -> None:
        run = self.run_agent("reliable_tools", failures=1, body="prediction aborted, token repeat limit reached")
        self.assertTrue(run.success, run.failure_reason)
        self.assertEqual(run.tool_error_categories.get("PROVIDER_GENERATION_ABORTED"), 1)

    def test_other_provider_errors_stay_fail_closed(self) -> None:
        run = self.run_agent("reliable_tools", failures=1, body="model runner has unexpectedly stopped")
        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "ollama_http_500")
        self.assertEqual(run.provider_errors_recovered, 0)

    def test_baseline_keeps_historical_fail_closed_behaviour(self) -> None:
        run = self.run_agent("baseline", failures=1)
        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "ollama_http_500")
        self.assertEqual(run.provider_errors_recovered, 0)


class Stage11BProtocolTests(unittest.TestCase):
    def test_frozen_protocol_matches_factory(self) -> None:
        from collections import Counter

        from tokenpilot.benchmark.protocol import (
            ExperimentProtocol,
            create_stage11b_tool_reliability_protocol,
        )

        root = Path(__file__).resolve().parents[1] / "benchmarks/protocols"
        for revision, name in ((1, "stage11b_tool_reliability_development.json"),
                               (2, "stage11b_tool_reliability_development_v2.json"),
                               (3, "stage11b_tool_reliability_development_v3.json")):
            frozen = ExperimentProtocol.from_dict(json.loads((root / name).read_text(encoding="utf-8")))
            self.assertEqual(frozen.protocol_hash, create_stage11b_tool_reliability_protocol(revision=revision).protocol_hash)
        built = create_stage11b_tool_reliability_protocol()
        self.assertTrue(built.protocol_id.endswith("-v3"))
        self.assertEqual(built.conditions, ("baseline", "reliable_tools"))
        arms = built.to_dict()["canonical_prompts"]["arm_prompts"]
        self.assertEqual(arms["baseline"], arms["reliable_tools"])
        order = built.to_dict()["execution_order"]
        self.assertEqual(len(order), 12)
        positions: Counter[str] = Counter()
        for index, (_task, condition, _rep) in enumerate(order):
            positions[condition] += index
        self.assertEqual(positions["baseline"], positions["reliable_tools"])
        self.assertNotIn("holdout", {entry["split"] for entry in built.to_dict()["attempt_matrix"]})


if __name__ == "__main__":
    unittest.main()
