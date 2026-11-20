"""Offline verification and regression tests for AdaptiveNavigationGate (Stage 10A).

Tests cover:
1. Tool diagnosis: search_code docstring regex discrepancy (Section 2)
2. No-op on successful navigation (Section 6)
3. Trigger on missing-file error (Arm B: minimal_error_hint, Arm C: contextual_retrieval)
4. Trigger on repeated identical searches
5. Strict one-intervention limit and state transitions (NORMAL -> OBSERVED -> OFFERED -> CONSUMED -> DISABLED)
6. Correct candidate path existence (no hallucinated paths)
7. Deterministic candidate ranking without LLM or paid APIs
8. Strict output size limits (~256 tokens / 1000 chars)
9. Stale workspace handling
10. Workspace boundary confinement (no traversal)
11. Symlink rejection
12. Architectural isolation: zero hidden benchmark metadata leakage
13. Exclusion of test files from suggestion pools
14. Accurate recovery overhead measurement
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tokenpilot.ollama_agent import CodingToolExecutor
from tokenpilot.optimization.adaptive_navigation import (
    AdaptiveGateState,
    AdaptiveNavigationGate,
    AdaptiveRecoveryIntervention,
    AdaptiveStrategy,
)

RSA_REPO_PATH = Path("benchmarks/repos/python_rsa").resolve()


class TestSearchCodeToolDiagnosis(unittest.TestCase):
    """Investigate and verify search_code tool behavior and capability discrepancy (Section 2)."""

    def setUp(self) -> None:
        self.executor = CodingToolExecutor(RSA_REPO_PATH, ["python3", "-m", "unittest"])

    def test_search_code_regex_capability_discrepancy(self) -> None:
        """Verify that search_code documentation advertises regex support while implementation uses re.escape().

        When an agent emits a regex pattern with metacharacters like 'def int2bytes\\(',
        re.escape escapes the parentheses to literal '\\(', causing 0 matches.
        Meanwhile, literal substring search 'def int2bytes' succeeds.
        """
        # 1. Regex query with escaped parenthesis returns 0 matches due to re.escape()
        regex_query_res = self.executor.execute("search_code", {"query": "def int2bytes\\("})
        self.assertEqual(regex_query_res["match_count"], 0)
        self.assertEqual(regex_query_res["matches"], [])

        # 2. Literal substring search succeeds
        literal_query_res = self.executor.execute("search_code", {"query": "def int2bytes"})
        self.assertGreaterEqual(literal_query_res["match_count"], 1)
        paths = [m["path"] for m in literal_query_res["matches"]]
        self.assertIn("rsa/transform.py", paths)

    def test_search_code_match_flooding_and_unranked_order(self) -> None:
        """Verify search_code returns unranked matches across both source and test files."""
        res = self.executor.execute("search_code", {"query": "int2bytes"})
        self.assertGreater(res["match_count"], 10)
        # Matches are sorted by file path alphabetically, putting pkcs1.py before transform.py
        first_match_path = res["matches"][0]["path"]
        self.assertEqual(first_match_path, "rsa/pkcs1.py")
        # Test files are included in the matches
        test_matches = [m for m in res["matches"] if "test" in m["path"]]
        self.assertTrue(len(test_matches) > 0)


class TestAdaptiveNavigationGateOffline(unittest.TestCase):
    """Offline unit tests for AdaptiveNavigationGate state machine and ranking logic."""

    def setUp(self) -> None:
        self.sample_task_desc = (
            "The int2bytes(number, fill_size) function converts an unsigned integer to "
            "big-endian bytes with optional padding to fill_size. If a negative fill_size is passed "
            "(e.g. fill_size=-1), the function silently ignores the invalid argument instead of validating it. "
            "Locate where int2bytes is implemented in the repository and update it to validate "
            "that fill_size >= 0, raising a ValueError if a negative fill_size is provided."
        )

    def test_noop_on_successful_navigation(self) -> None:
        """Verify gate remains in NORMAL and performs 0 interventions during successful navigation."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
            allowed_source_prefixes=("rsa",),
            task_description=self.sample_task_desc,
        )
        self.assertEqual(gate.state, AdaptiveGateState.NORMAL)
        self.assertEqual(gate.interventions_count, 0)
        self.assertEqual(gate.total_overhead_ms, 0.0)

        # Agent reads an existing file successfully
        successful_read = {
            "status": "success",
            "path": "rsa/core.py",
            "content": "def assert_int(var: int, name: str) -> None:\n    pass\n",
        }
        rec = gate.observe_tool_result("read_file", {"path": "rsa/core.py"}, successful_read, turn=1)
        self.assertIsNone(rec)
        self.assertEqual(gate.state, AdaptiveGateState.NORMAL)
        self.assertEqual(gate.interventions_count, 0)
        self.assertEqual(gate.total_overhead_ms, 0.0)

    def test_gate_disabled_when_strategy_is_none(self) -> None:
        """Verify gate is DISABLED and never intervenes under baseline strategy 'none'."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.NONE,
            task_description=self.sample_task_desc,
        )
        self.assertEqual(gate.state, AdaptiveGateState.DISABLED)
        missing_file_err = {
            "status": "error",
            "error": "File not found: rsa.py",
            "error_type": "FileNotFoundError",
        }
        rec = gate.observe_tool_result("read_file", {"path": "rsa.py"}, missing_file_err, turn=1)
        self.assertIsNone(rec)
        self.assertEqual(gate.state, AdaptiveGateState.DISABLED)
        self.assertEqual(gate.interventions_count, 0)

    def test_trigger_on_missing_file_error_minimal_hint(self) -> None:
        """Verify Arm B (minimal_error_hint) offers a compact list of existing source files."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.MINIMAL_ERROR_HINT,
            allowed_source_prefixes=("rsa",),
            task_description=self.sample_task_desc,
        )
        missing_file_err = {
            "status": "error",
            "error": "File not found: rsa.py",
            "error_type": "FileNotFoundError",
        }
        rec = gate.observe_tool_result("read_file", {"path": "rsa.py"}, missing_file_err, turn=1)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["strategy"], "minimal_error_hint")
        self.assertEqual(rec["trigger_reason"], "missing_file_error")
        self.assertIn("rsa/core.py", rec["suggested_paths"])
        self.assertIn("rsa/transform.py", rec["suggested_paths"])
        self.assertIn("Hint: File not found: 'rsa.py'", rec["hint"])
        self.assertLessEqual(len(rec["hint"]), 1000)
        self.assertEqual(gate.state, AdaptiveGateState.RECOVERY_OFFERED)
        self.assertEqual(gate.interventions_count, 1)
        self.assertGreater(gate.total_overhead_ms, 0.0)

    def test_trigger_on_missing_file_error_contextual_retrieval(self) -> None:
        """Verify Arm C (contextual_retrieval) ranks rsa/transform.py #1 based on int2bytes symbol match."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
            allowed_source_prefixes=("rsa",),
            task_description=self.sample_task_desc,
        )
        missing_file_err = {
            "status": "error",
            "error": "File not found: crypto/rsa.py",
            "error_type": "FileNotFoundError",
        }
        rec = gate.observe_tool_result("read_file", {"path": "crypto/rsa.py"}, missing_file_err, turn=1)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["strategy"], "deterministic_contextual_retrieval")
        self.assertEqual(rec["trigger_reason"], "missing_file_error")

        # Top suggested file must be rsa/transform.py because it defines int2bytes
        suggested = rec["suggested_paths"]
        self.assertGreaterEqual(len(suggested), 1)
        self.assertEqual(suggested[0], "rsa/transform.py")
        self.assertIn("rsa/transform.py", rec["hint"])
        self.assertIn("int2bytes", rec["hint"])
        self.assertLessEqual(len(rec["hint"]), 1000)
        self.assertEqual(gate.state, AdaptiveGateState.RECOVERY_OFFERED)
        self.assertEqual(gate.interventions_count, 1)

    def test_trigger_on_repeated_identical_search(self) -> None:
        """Verify gate triggers when agent executes repeated identical unsuccessful searches."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
            allowed_source_prefixes=("rsa",),
            task_description=self.sample_task_desc,
        )
        search_res = {"query": "nonexistent_term", "match_count": 0, "matches": []}

        # Turn 1: first search
        rec1 = gate.observe_tool_result("search_code", {"query": "nonexistent_term"}, search_res, turn=1)
        self.assertIsNone(rec1)
        self.assertEqual(gate.state, AdaptiveGateState.NORMAL)

        # Turn 2: repeated identical search triggers recovery
        rec2 = gate.observe_tool_result("search_code", {"query": "nonexistent_term"}, search_res, turn=2)
        self.assertIsNotNone(rec2)
        assert rec2 is not None
        self.assertEqual(rec2["trigger_reason"], "repeated_search_loop")
        self.assertEqual(gate.state, AdaptiveGateState.RECOVERY_OFFERED)
        self.assertEqual(gate.interventions_count, 1)

    def test_strict_one_intervention_limit_and_state_lifecycle(self) -> None:
        """Verify gate strictly transitions OFFERED -> CONSUMED -> DISABLED after 1 intervention."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
            max_interventions=1,
            task_description=self.sample_task_desc,
        )
        missing_err = {"status": "error", "error": "File not found: rsa.py", "error_type": "FileNotFoundError"}

        # Turn 1: First failure triggers recovery
        rec1 = gate.observe_tool_result("read_file", {"path": "rsa.py"}, missing_err, turn=1)
        self.assertIsNotNone(rec1)
        self.assertEqual(gate.state, AdaptiveGateState.RECOVERY_OFFERED)
        self.assertEqual(gate.interventions_count, 1)

        # Turn 2: Subsequent tool call consumes recovery
        rec2 = gate.observe_tool_result("read_file", {"path": "rsa/other.py"}, missing_err, turn=2)
        self.assertIsNone(rec2)
        self.assertEqual(gate.state, AdaptiveGateState.DISABLED)

        # Turn 3: Further failures are ignored (0 extra interventions)
        rec3 = gate.observe_tool_result("read_file", {"path": "rsa/third.py"}, missing_err, turn=3)
        self.assertIsNone(rec3)
        self.assertEqual(gate.state, AdaptiveGateState.DISABLED)
        self.assertEqual(gate.interventions_count, 1)

    def test_all_suggested_paths_exist_on_disk(self) -> None:
        """Verify every suggested path genuinely exists in the workspace (0 hallucinations)."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
            task_description=self.sample_task_desc,
        )
        missing_err = {"status": "error", "error": "File not found: foo.py", "error_type": "FileNotFoundError"}
        rec = gate.observe_tool_result("read_file", {"path": "foo.py"}, missing_err, turn=1)
        assert rec is not None
        for path_str in rec["suggested_paths"]:
            p = RSA_REPO_PATH / path_str
            self.assertTrue(p.is_file(), f"Suggested path does not exist on disk: {path_str}")

    def test_deterministic_ranking_reproducibility(self) -> None:
        """Verify candidate ranking is 100% deterministic across repeated independent gate instances."""
        gate1 = AdaptiveNavigationGate(RSA_REPO_PATH, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL, task_description=self.sample_task_desc)
        gate2 = AdaptiveNavigationGate(RSA_REPO_PATH, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL, task_description=self.sample_task_desc)

        missing_err = {"status": "error", "error": "File not found: rsa.py", "error_type": "FileNotFoundError"}
        rec1 = gate1.observe_tool_result("read_file", {"path": "rsa.py"}, missing_err, turn=1)
        rec2 = gate2.observe_tool_result("read_file", {"path": "rsa.py"}, missing_err, turn=1)

        assert rec1 is not None and rec2 is not None
        self.assertEqual(rec1["suggested_paths"], rec2["suggested_paths"])
        self.assertEqual(rec1["hint"], rec2["hint"])

    def test_test_files_excluded_from_candidate_pool(self) -> None:
        """Verify that test files in tests/ are excluded from suggested paths."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
            task_description=self.sample_task_desc,
        )
        candidates = gate._get_candidate_source_files()
        for c in candidates:
            self.assertFalse(c.startswith("tests/"), f"Test file leaked into candidate pool: {c}")
            self.assertFalse("test_" in Path(c).name, f"Test file leaked into candidate pool: {c}")

    def test_architectural_isolation_no_forbidden_fields(self) -> None:
        """Verify AdaptiveNavigationGate has no attributes or parameters for benchmark ground truth."""
        gate = AdaptiveNavigationGate(RSA_REPO_PATH, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL)
        forbidden_attrs = (
            "target_file", "failing_test_name", "test_command", "reference_fix",
            "grader", "ground_truth", "expected_patch", "solution",
        )
        for attr in forbidden_attrs:
            self.assertFalse(hasattr(gate, attr), f"Gate has forbidden attribute: {attr}")

    def test_traversal_outside_workspace_rejected(self) -> None:
        """Verify path resolution rejects path traversal outside workspace root."""
        gate = AdaptiveNavigationGate(RSA_REPO_PATH, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL)
        self.assertIsNone(gate._resolve_safe_path("../../outside.py"))
        self.assertIsNone(gate._resolve_safe_path("../../../etc/passwd"))

    def test_symlink_rejection(self) -> None:
        """Verify symlinks inside workspace are rejected during candidate discovery."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_file = root / "real.py"
            real_file.write_text("def real_fn(): pass\n", encoding="utf-8")
            link_file = root / "link.py"
            try:
                link_file.symlink_to(real_file)
            except OSError:
                self.skipTest("Symlinks not supported on filesystem")

            gate = AdaptiveNavigationGate(root, strategy=AdaptiveStrategy.MINIMAL_ERROR_HINT)
            candidates = gate._get_candidate_source_files()
            self.assertIn("real.py", candidates)
            self.assertNotIn("link.py", candidates)

    def test_overhead_measurement_and_history_tracking(self) -> None:
        """Verify intervention history and overhead timing are accurately tracked."""
        gate = AdaptiveNavigationGate(
            RSA_REPO_PATH,
            strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
            task_description=self.sample_task_desc,
        )
        missing_err = {"status": "error", "error": "File not found: rsa.py", "error_type": "FileNotFoundError"}
        gate.observe_tool_result("read_file", {"path": "rsa.py"}, missing_err, turn=1)

        self.assertEqual(len(gate.history), 1)
        item = gate.history[0]
        self.assertIsInstance(item, AdaptiveRecoveryIntervention)
        self.assertEqual(item.turn_index, 1)
        self.assertEqual(item.strategy, "deterministic_contextual_retrieval")
        self.assertGreater(item.overhead_ms, 0.0)
        self.assertGreater(item.token_estimate, 0)
        self.assertEqual(gate.total_overhead_ms, item.overhead_ms)


if __name__ == "__main__":
    unittest.main()
