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

import json
import tempfile
import unittest
from pathlib import Path

from tokenpilot.ollama_agent import CodingToolExecutor
from tokenpilot.optimization.adaptive_navigation import (
    AdaptiveGateState,
    AdaptiveNavigationGate,
    AdaptiveRecoveryIntervention,
    AdaptiveStrategy,
    conservative_token_count,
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

        # Turn 2: repeated identical failing search triggers recovery
        rec2 = gate.observe_tool_result("search_code", {"query": "nonexistent_term"}, search_res, turn=2)
        self.assertIsNotNone(rec2)
        assert rec2 is not None
        self.assertEqual(rec2["trigger_reason"], "repeated_failing_search")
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


class TestStage10BHardenedGate(unittest.TestCase):
    """P0 and P1 verification tests for Stage 10B hardening: token budget, triggers, isolation."""

    def test_conservative_token_count_adversarial(self) -> None:
        """Verify conservative token estimation bounds under adversarial inputs."""
        # 1. Long identifiers
        long_id = "extremely_long_identifier_with_many_segments_" * 10
        count_long = conservative_token_count(long_id)
        self.assertGreater(count_long, 50)
        # 2. Unicode / CJK characters
        cjk_text = "这是一个包含中文字符和特殊标点的测试字符串。"
        count_cjk = conservative_token_count(cjk_text)
        self.assertGreaterEqual(count_cjk, len(cjk_text))
        # 3. Dense punctuation
        punct_text = "!@#$%^&*()_+-=[]{}|;:',.<>?/`~"
        count_punct = conservative_token_count(punct_text)
        self.assertGreaterEqual(count_punct, len(punct_text))
        # 4. Short path segments
        short_paths = "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p"
        count_paths = conservative_token_count(short_paths)
        self.assertGreaterEqual(count_paths, 30)

    def test_clean_omission_without_invalid_truncated_paths(self) -> None:
        """Verify strict token budget omits lower-ranked candidates cleanly rather than emitting broken paths."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i in range(10):
                (root / f"long_package_name_number_{i}_module.py").write_text(f"def func_{i}(): pass\n", encoding="utf-8")

            # Initialize gate with tight budget that accommodates 1 candidate but cleanly omits candidate 2
            gate = AdaptiveNavigationGate(
                root,
                strategy=AdaptiveStrategy.MINIMAL_ERROR_HINT,
                max_token_budget=90,
                max_char_budget=160,
            )
            missing_err = {"status": "error", "error": "File not found: missing.py", "error_type": "FileNotFoundError"}
            rec = gate.observe_tool_result("read_file", {"path": "missing.py"}, missing_err, turn=1)
            self.assertIsNotNone(rec)
            assert rec is not None

            # Must satisfy token and character bounds
            self.assertLessEqual(conservative_token_count(rec["hint"]), 90)
            self.assertLessEqual(len(rec["hint"]), 160)

            # Every suggested path must end with .py and exist on disk (NO truncated paths like 'long_package_name...')
            self.assertEqual(len(rec["suggested_paths"]), 1)
            for p_str in rec["suggested_paths"]:
                self.assertTrue(p_str.endswith(".py"), f"Path was truncated into an invalid suggestion: {p_str}")
                self.assertTrue((root / p_str).is_file())

    def test_search_loop_conservative_trigger_productive_searches_ignored(self) -> None:
        """Verify productive searches discovering new files do NOT trigger the gate."""
        gate = AdaptiveNavigationGate(RSA_REPO_PATH, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL)

        # Search 1: finds rsa/transform.py
        s1 = {"query": "int2bytes", "match_count": 5, "matches": [{"path": "rsa/transform.py", "line": 10}]}
        rec1 = gate.observe_tool_result("search_code", {"query": "int2bytes"}, s1, turn=1)
        self.assertIsNone(rec1)

        # Search 2: finds rsa/pkcs1.py (new file discovered!)
        s2 = {"query": "int2bytes", "match_count": 3, "matches": [{"path": "rsa/pkcs1.py", "line": 20}]}
        rec2 = gate.observe_tool_result("search_code", {"query": "int2bytes"}, s2, turn=2)
        self.assertIsNone(rec2)

        # Search 3: finds rsa/core.py (new file discovered!)
        s3 = {"query": "int2bytes", "match_count": 2, "matches": [{"path": "rsa/core.py", "line": 30}]}
        rec3 = gate.observe_tool_result("search_code", {"query": "int2bytes"}, s3, turn=3)
        self.assertIsNone(rec3)
        self.assertEqual(gate.state, AdaptiveGateState.NORMAL)

    def test_search_loop_different_scope_does_not_trigger_repeated_failing_search(self) -> None:
        """Verify changing path scope does not count as an identical failing search."""
        gate = AdaptiveNavigationGate(RSA_REPO_PATH, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL)
        zero_res = {"query": "missing", "match_count": 0, "matches": []}

        # Search in scope A
        rec1 = gate.observe_tool_result("search_code", {"query": "missing", "path": "pkg_a"}, zero_res, turn=1)
        self.assertIsNone(rec1)

        # Search in scope B (different path scope)
        rec2 = gate.observe_tool_result("search_code", {"query": "missing", "path": "pkg_b"}, zero_res, turn=2)
        self.assertIsNone(rec2)
        self.assertEqual(gate.state, AdaptiveGateState.NORMAL)

    def test_read_file_success_resets_search_consecutive_counter(self) -> None:
        """Verify a successful read_file resets search stagnation counter."""
        gate = AdaptiveNavigationGate(RSA_REPO_PATH, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL)
        zero_res = {"query": "missing", "match_count": 0, "matches": []}

        # 2 unproductive searches
        gate.observe_tool_result("search_code", {"query": "term1"}, zero_res, turn=1)
        gate.observe_tool_result("search_code", {"query": "term2"}, zero_res, turn=2)
        self.assertEqual(gate._consecutive_searches_without_read, 2)

        # Successful file read
        valid_read = {"status": "success", "content": "data"}
        gate.observe_tool_result("read_file", {"path": "rsa/core.py"}, valid_read, turn=3)
        self.assertEqual(gate._consecutive_searches_without_read, 0)

    def test_cheap_symbol_lookup_vs_contextual_retrieval(self) -> None:
        """Verify cheap symbol lookup (Arm C) matches raw terms while contextual retrieval (Arm D) detects AST definitions."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Module A: defines the function
            (root / "mod_a.py").write_text("def target_function(x):\n    return x + 1\n", encoding="utf-8")
            # Module B: merely mentions the token in a comment
            (root / "mod_b.py").write_text("# Note: caller should invoke target_function later\ndef other_func(): pass\n", encoding="utf-8")

            desc = "Please fix target_function so it handles negative arguments."

            # Arm C: Cheap symbol lookup
            gate_cheap = AdaptiveNavigationGate(root, strategy=AdaptiveStrategy.CHEAP_SYMBOL_LOOKUP, task_description=desc)
            missing_err = {"status": "error", "error": "File not found: foo.py", "error_type": "FileNotFoundError"}
            rec_cheap = gate_cheap.observe_tool_result("read_file", {"path": "foo.py"}, missing_err, turn=1)
            self.assertIsNotNone(rec_cheap)
            assert rec_cheap is not None
            self.assertEqual(rec_cheap["strategy"], "cheap_symbol_lookup")
            self.assertIn("matches:", rec_cheap["hint"])

            # Arm D: Contextual AST retrieval
            gate_ast = AdaptiveNavigationGate(root, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL, task_description=desc)
            rec_ast = gate_ast.observe_tool_result("read_file", {"path": "foo.py"}, missing_err, turn=1)
            self.assertIsNotNone(rec_ast)
            assert rec_ast is not None
            self.assertEqual(rec_ast["strategy"], "deterministic_contextual_retrieval")
            # mod_a.py is ranked #1 with explicit (defines: target_function)
            self.assertEqual(rec_ast["suggested_paths"][0], "mod_a.py")
            self.assertIn("defines: target_function", rec_ast["hint"])

    def test_multi_package_discovery_without_allowed_prefixes_bias(self) -> None:
        """Verify candidate discovery operates across all packages without requiring allowed_source_prefixes hint."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pkg_one").mkdir()
            (root / "pkg_two").mkdir()
            (root / "utils").mkdir()
            (root / "pkg_one" / "alpha.py").write_text("def func_a(): pass\n", encoding="utf-8")
            (root / "pkg_two" / "beta.py").write_text("def func_b(): pass\n", encoding="utf-8")
            (root / "utils" / "gamma.py").write_text("def func_c(): pass\n", encoding="utf-8")

            # Initialize gate without any allowed_source_prefixes
            gate = AdaptiveNavigationGate(root, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL)
            candidates = gate._get_candidate_source_files()

            self.assertIn("pkg_one/alpha.py", candidates)
            self.assertIn("pkg_two/beta.py", candidates)
            self.assertIn("utils/gamma.py", candidates)

    def test_resilience_to_syntax_errors_and_malicious_comments(self) -> None:
        """Verify gate does not crash on SyntaxErrors and distinguishes comments from AST definitions."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # File with invalid syntax
            (root / "broken.py").write_text("def invalid syntax :::\n", encoding="utf-8")
            # File with malicious/misleading comments pretending to define functions
            (root / "misleading.py").write_text(
                "# def target_calc(x):\n# class MasterCalc:\ndef actual_worker(): pass\n",
                encoding="utf-8",
            )
            # File with real definition
            (root / "valid.py").write_text("def target_calc(x): return x * 2\n", encoding="utf-8")

            desc = "Locate where target_calc is defined and update validation."
            gate = AdaptiveNavigationGate(root, strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL, task_description=desc)
            missing_err = {"status": "error", "error": "File not found: foo.py", "error_type": "FileNotFoundError"}
            rec = gate.observe_tool_result("read_file", {"path": "foo.py"}, missing_err, turn=1)
            self.assertIsNotNone(rec)
            assert rec is not None

            # valid.py must be ranked #1
            self.assertEqual(rec["suggested_paths"][0], "valid.py")
            # misleading.py must NOT claim to define target_calc
            self.assertNotIn("misleading.py (defines: target_calc", rec["hint"])


class TestStage10CExecutionGateAndReadiness(unittest.TestCase):
    """Stage 10C execution gate, holdout isolation, and preflight tests."""

    def test_conservative_token_count_comprehensive_bounds(self) -> None:
        """Verify conservative_token_count upper-bounding invariants across diverse inputs."""
        self.assertEqual(conservative_token_count(""), 0)
        self.assertEqual(conservative_token_count("   "), 1)
        # Word of length 6: (6 + 2) // 3 = 2 tokens
        self.assertEqual(conservative_token_count("symbol"), 2)
        # Dense punctuation: 10 symbols -> at least 10 tokens
        punct = "!@#$%^&*()"
        self.assertGreaterEqual(conservative_token_count(punct), 10)
        # Mixed identifier with underscores and numbers
        mixed = "def_long_identifier_v2_transformed"
        self.assertGreaterEqual(conservative_token_count(mixed), len(mixed) // 3)
        # Multibyte UTF-8 characters: Korean (3 bytes/char) and emoji (4 bytes/char)
        korean = "한글"
        self.assertGreaterEqual(conservative_token_count(korean), 6)
        emoji = "🚀✨"
        self.assertGreaterEqual(conservative_token_count(emoji), 7)

    def test_holdout_metadata_isolation(self) -> None:
        """Verify AdaptiveNavigationGate has no access to sensitive benchmark metadata."""
        from tokenpilot.benchmark.tasks import TASK_TINYDB_STORAGE_READONLY_WRITE

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tinydb").mkdir()
            (root / "tinydb" / "storages.py").write_text("class JSONStorage: pass\n", encoding="utf-8")
            (root / "tinydb" / "queries.py").write_text("class Query: pass\n", encoding="utf-8")

            # Initialize gate strictly with task description and workspace root
            gate = AdaptiveNavigationGate(
                root,
                strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
                task_description=TASK_TINYDB_STORAGE_READONLY_WRITE.description,
            )

            # Gate must not possess target_file, failing_test_name, or test_command attributes
            self.assertFalse(hasattr(gate, "target_file"))
            self.assertFalse(hasattr(gate, "failing_test_name"))
            self.assertFalse(hasattr(gate, "test_command"))
            self.assertFalse(hasattr(gate, "reference_fix_description"))

    def test_clean_tree_and_holdout_execution_gates(self) -> None:
        """Verify execution gates fail closed when dirty or when holdout is un-authorized."""
        import io
        from contextlib import redirect_stdout
        from unittest.mock import MagicMock, patch

        from tokenpilot.cli import main

        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({
            "models": [{
                "name": "qwen2.5-coder:7b",
                "model": "qwen2.5-coder:7b",
                "digest": "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
            }]
        }).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = None

        clean_git = {"git_commit": "a" * 40, "is_dirty": False}
        with patch("urllib.request.urlopen", return_value=mock_resp):
            # 1. Preflight on development pilot succeeds with allow-local-inference
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["benchmark", "--preset", "stage10b-development-pilot", "--allow-local-inference", "--preflight-only"])
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_PASSED")
            self.assertFalse(out["is_holdout_protocol"])
            self.assertTrue(out["model_accessible"])
            self.assertTrue(out["model_digest_matches"])

            # 2. Preflight on holdout evaluation without authorization fails closed
            buf_fail = io.StringIO()
            with redirect_stdout(buf_fail), self.assertRaises(SystemExit) as cm:
                main(["benchmark", "--preset", "stage10b-holdout-evaluation", "--allow-local-inference", "--preflight-only"])
            self.assertEqual(cm.exception.code, 1)
            out_fail = json.loads(buf_fail.getvalue())
            self.assertEqual(out_fail["status"], "PREFLIGHT_FAILED")
            self.assertTrue(out_fail["is_holdout_protocol"])
            self.assertFalse(out_fail["operator_authorized"])

            # 3. Preflight on holdout evaluation with clean tree and authorization succeeds
            with patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git):
                buf_h = io.StringIO()
                with redirect_stdout(buf_h):
                    main([
                        "benchmark",
                        "--preset",
                        "stage10b-holdout-evaluation",
                        "--allow-local-inference",
                        "--authorize-holdout-evaluation",
                        "--preflight-only",
                    ])
                out_h = json.loads(buf_h.getvalue())
                self.assertEqual(out_h["status"], "PREFLIGHT_PASSED")
                self.assertTrue(out_h["is_holdout_protocol"])
                self.assertTrue(out_h["require_clean_tree"])
                self.assertTrue(out_h["operator_authorized"])

        # 4. Running holdout without --authorize-holdout-evaluation raises PermissionError or RuntimeError (if dirty)
        with self.assertRaises((PermissionError, RuntimeError)):
            main(["benchmark", "--preset", "stage10b-holdout-evaluation", "--allow-local-inference"])



class TestAurolioRecoveryBudgetRegression(unittest.TestCase):
    """Regression tests for bounded recovery and deterministic source discovery."""

    def test_oversized_header_fails_closed_without_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            gate = AdaptiveNavigationGate(
                Path(directory),
                strategy=AdaptiveStrategy.CONTEXTUAL_RETRIEVAL,
                max_token_budget=8,
                max_char_budget=24,
            )
            result = gate.observe_tool_result(
                "read_file", {"path": "x" * 4096},
                {"status": "error", "error_type": "FileNotFoundError"}, turn=1,
            )
            self.assertIsNone(result)
            self.assertEqual(gate.interventions_count, 0)
            self.assertEqual(gate.state, AdaptiveGateState.DISABLED)

    def test_zero_interventions_disables_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            gate = AdaptiveNavigationGate(
                Path(directory), strategy=AdaptiveStrategy.MINIMAL_ERROR_HINT,
                max_interventions=0,
            )
            self.assertEqual(gate.state, AdaptiveGateState.DISABLED)

    def test_invalid_limits_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                AdaptiveNavigationGate(Path(directory), max_token_budget=-1)
            with self.assertRaises(ValueError):
                AdaptiveNavigationGate(Path(directory), max_interventions=2)

    def test_source_discovery_caps_and_sorting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in reversed(range(520)):
                (root / f"module_{index:04}.py").write_text("x = 1", encoding="utf-8")
            gate = AdaptiveNavigationGate(root)
            paths = gate._get_candidate_source_files()
            self.assertEqual(len(paths), 512)
            self.assertEqual(paths, sorted(paths))
            self.assertEqual(paths[0], "module_0000.py")

    def test_oversized_source_is_not_read_for_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "large.py").write_bytes(b"x" * 65537)
            (root / "small.py").write_text("x = 1", encoding="utf-8")
            gate = AdaptiveNavigationGate(root)
            self.assertEqual(gate._read_bounded_source("large.py"), "")
            self.assertEqual(gate._read_bounded_source("small.py"), "x = 1")


if __name__ == "__main__":
    unittest.main()
