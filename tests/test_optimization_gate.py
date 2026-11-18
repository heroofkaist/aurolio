"""Deterministic offline unit tests for the Adaptive Optimization Gate and ablation suite."""
from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import httpx2

from tokenpilot.benchmark.runner import BenchmarkRunner
from tokenpilot.benchmark.tasks import (
    DEFAULT_REPO_SOURCE,
    TASK_ASSERT_INT,
    TASK_BYTE_SIZE,
    TASK_INT2BYTES,
    TASK_TINYDB_OPERATIONS_INCREMENT,
    TASK_TINYDB_QUERIES_MATCHES_FLAGS,
    TASK_TINYDB_STORAGE_READONLY_WRITE,
)
from tokenpilot.evidence import (
    compute_file_sha256,
    export_evidence_bundle,
    verify_evidence_bundle,
)
from tokenpilot.ollama_agent import CodingAgentRun, OllamaAgentConfig
from tokenpilot.optimization.ablation import run_policy_ablation
from tokenpilot.optimization.gate import (
    GateDecisionType,
    GateReasonCode,
    OptimizationBudgetPolicy,
    OptimizationGate,
    build_gate_features,
    evaluate_break_even,
    extract_pre_execution_features,
    extract_trace_features,
)
from tokenpilot.tools import ToolEvent


class OptimizationGateTests(unittest.TestCase):
    """Offline unit tests for Adaptive Optimization Gate and Opportunity Model."""

    def setUp(self) -> None:
        self.policy = OptimizationBudgetPolicy(
            version="1.0.0",
            max_researcher_calls=2,
            max_candidate_evaluations=4,
            max_research_tokens=70_000,
            max_compute_time_seconds=300.0,
            default_reuse_n=100,
        )
        self.gate = OptimizationGate(self.policy)

    def test_policy_hash_determinism_and_format(self) -> None:
        hash1 = self.policy.compute_policy_hash()
        hash2 = self.policy.compute_policy_hash()
        self.assertEqual(hash1, hash2)
        self.assertEqual(len(hash1), 64)
        int(hash1, 16)  # must be valid hex

        # Modified policy produces different hash
        modified_policy = OptimizationBudgetPolicy(max_research_tokens=50_000)
        self.assertNotEqual(hash1, modified_policy.compute_policy_hash())

    def test_extract_pre_execution_features_direct_vs_navigation(self) -> None:
        # 1. Direct-file control: TASK_ASSERT_INT
        pre_direct = extract_pre_execution_features(TASK_ASSERT_INT, DEFAULT_REPO_SOURCE)
        self.assertTrue(pre_direct.is_direct_file)
        self.assertGreater(pre_direct.repo_file_count, 5)
        self.assertGreater(pre_direct.repo_python_file_count, 3)
        self.assertGreater(pre_direct.repo_total_lines, 500)
        self.assertGreater(pre_direct.repo_max_directory_depth, 0)
        self.assertEqual(pre_direct.repo_name, "python-rsa")

        # 2. Navigation-sensitive defect: TASK_BYTE_SIZE
        pre_nav = extract_pre_execution_features(TASK_BYTE_SIZE, DEFAULT_REPO_SOURCE)
        self.assertFalse(pre_nav.is_direct_file)
        self.assertEqual(pre_nav.task_type, "navigation_sensitive")

        # 3. TinyDB direct-file negative control
        pre_tinydb_direct = extract_pre_execution_features(
            TASK_TINYDB_OPERATIONS_INCREMENT,
            TASK_TINYDB_OPERATIONS_INCREMENT.repo_source,
        )
        self.assertTrue(pre_tinydb_direct.is_direct_file)
        self.assertEqual(pre_tinydb_direct.task_type, "direct_file_control")

        # 4. TinyDB navigation-sensitive defect
        pre_tinydb_nav = extract_pre_execution_features(
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,
            TASK_TINYDB_QUERIES_MATCHES_FLAGS.repo_source,
        )
        self.assertFalse(pre_tinydb_nav.is_direct_file)
        self.assertEqual(pre_tinydb_nav.task_type, "navigation_sensitive")

    def test_extract_trace_features_from_tool_events(self) -> None:
        events = [
            ToolEvent(
                event_id="e1",
                task_id="t1",
                turn_index=1,
                environment_id="env",
                tool_name="search_files",
                arguments_sha256="s1",
                result_bytes=500,
                result_proxy_tokens=100,
                result_item_count=5,
                duration_ms=20.0,
                success=True,
                error_type=None,
            ),
            ToolEvent(
                event_id="e2",
                task_id="t1",
                turn_index=2,
                environment_id="env",
                tool_name="read_file",
                arguments_sha256="f1",
                result_bytes=1000,
                result_proxy_tokens=200,
                result_item_count=1,
                duration_ms=10.0,
                success=True,
                error_type=None,
            ),
            # Loop: identical search and read
            ToolEvent(
                event_id="e3",
                task_id="t1",
                turn_index=3,
                environment_id="env",
                tool_name="search_files",
                arguments_sha256="s1",
                result_bytes=500,
                result_proxy_tokens=100,
                result_item_count=5,
                duration_ms=20.0,
                success=True,
                error_type=None,
            ),
            ToolEvent(
                event_id="e4",
                task_id="t1",
                turn_index=4,
                environment_id="env",
                tool_name="read_file",
                arguments_sha256="f1",
                result_bytes=1000,
                result_proxy_tokens=200,
                result_item_count=1,
                duration_ms=10.0,
                success=True,
                error_type=None,
            ),
        ]

        trace = extract_trace_features(events)
        self.assertIsNotNone(trace)
        assert trace is not None
        self.assertEqual(trace.total_tool_calls, 4)
        self.assertEqual(trace.search_tool_calls, 2)
        self.assertEqual(trace.read_tool_calls, 2)
        self.assertGreater(trace.repeated_searches, 0)
        self.assertGreater(trace.repeated_file_reads, 0)
        self.assertGreater(trace.navigation_loops, 0)

    def test_split_isolation_forbids_trace_on_holdouts(self) -> None:
        dummy_run = CodingAgentRun(
            task_id="rsa-int2bytes-fill-size",
            condition="baseline",
            success=True,
            turns=3,
            tool_calls=2,
            failed_tool_calls=0,
            modified_files=("rsa/common.py",),
            input_tokens=1000,
            cached_tokens=None,
            uncached_tokens=None,
            output_tokens=200,
            model_duration_ms=500.0,
            wall_clock_ms=600.0,
            tool_time_ms=50.0,
            tool_events=(),
        )

        # When is_holdout=True, build_gate_features MUST set trace=None even if run is passed
        features = build_gate_features(
            TASK_INT2BYTES,
            repo_root=DEFAULT_REPO_SOURCE,
            training_runs=[dummy_run],
            is_holdout=True,
        )
        self.assertTrue(features.is_holdout)
        self.assertIsNone(features.trace)

        # When is_holdout=False, trace features are extracted
        features_train = build_gate_features(
            TASK_INT2BYTES,
            repo_root=DEFAULT_REPO_SOURCE,
            training_runs=[dummy_run],
            is_holdout=False,
        )
        self.assertFalse(features_train.is_holdout)
        self.assertIsNotNone(features_train.trace)

    def test_break_even_scenarios_across_workload_reuse(self) -> None:
        features = build_gate_features(
            TASK_BYTE_SIZE,
            repo_root=DEFAULT_REPO_SOURCE,
            training_runs=None,
            is_holdout=False,
        )
        be = evaluate_break_even(features, self.policy)
        self.assertEqual(len(be.scenarios), 4)
        scenario_map = {s.scenario_n: s for s in be.scenarios}

        # Scenario N=1: Researcher net savings is deeply negative
        s1 = scenario_map[1]
        self.assertLess(s1.researcher_net_savings_tokens, 0)
        self.assertNotEqual(s1.best_strategy, "researcher")

        # Scenario N=10: Researcher net savings is still negative
        s10 = scenario_map[10]
        self.assertLess(s10.researcher_net_savings_tokens, 0)
        self.assertNotEqual(s10.best_strategy, "researcher")

        # Scenario N=100: Researcher achieves positive net savings and break even
        s100 = scenario_map[100]
        self.assertGreater(s100.researcher_net_savings_tokens, 0)

        # Scenario N=1000: Researcher net savings dominates static
        s1000 = scenario_map[1000]
        self.assertGreater(s1000.researcher_net_savings_tokens, s1000.static_net_savings_tokens)
        self.assertEqual(s1000.best_strategy, "researcher")

    def test_gate_decision_direct_file_negative_control_selects_no_change(self) -> None:
        # Direct-file tasks must ALWAYS yield NO_CHANGE with explicit reason code
        for task in (TASK_ASSERT_INT, TASK_TINYDB_OPERATIONS_INCREMENT):
            dec = self.gate.decide(task, repo_root=task.repo_source)
            self.assertEqual(dec.decision, GateDecisionType.NO_CHANGE.value)
            self.assertEqual(dec.reason_code, GateReasonCode.DIRECT_FILE_NEGATIVE_CONTROL.value)
            self.assertIn("direct-file control", dec.rationale)
            self.assertGreater(dec.evaluation_overhead_ms, 0.0)
            self.assertEqual(dec.gate_tokens, 0)

    def test_gate_decision_low_reuse_selects_static(self) -> None:
        # At N=1 on a navigation-sensitive task, researcher is rejected due to break-even N* > 1
        dec = self.gate.decide(
            TASK_BYTE_SIZE,
            repo_root=DEFAULT_REPO_SOURCE,
            target_reuse_n=1,
        )
        self.assertEqual(dec.decision, GateDecisionType.STATIC.value)
        self.assertEqual(dec.reason_code, GateReasonCode.STATIC_DOMINATES_RESEARCHER.value)
        self.assertIn("Researcher break-even point", dec.rationale)

    def test_gate_decision_high_reuse_selects_researcher(self) -> None:
        # At N=1000 on a navigation-sensitive task with loops, researcher is chosen
        loop_events = [
            ToolEvent(
                event_id="e1",
                task_id="t1",
                turn_index=1,
                environment_id="env",
                tool_name="search_files",
                arguments_sha256="s1",
                result_bytes=100,
                result_proxy_tokens=25,
                result_item_count=3,
                duration_ms=10.0,
                success=True,
                error_type=None,
            ),
            ToolEvent(
                event_id="e2",
                task_id="t1",
                turn_index=2,
                environment_id="env",
                tool_name="read_file",
                arguments_sha256="f1",
                result_bytes=500,
                result_proxy_tokens=100,
                result_item_count=1,
                duration_ms=10.0,
                success=True,
                error_type=None,
            ),
            ToolEvent(
                event_id="e3",
                task_id="t1",
                turn_index=3,
                environment_id="env",
                tool_name="search_files",
                arguments_sha256="s1",
                result_bytes=100,
                result_proxy_tokens=25,
                result_item_count=3,
                duration_ms=10.0,
                success=True,
                error_type=None,
            ),
            ToolEvent(
                event_id="e4",
                task_id="t1",
                turn_index=4,
                environment_id="env",
                tool_name="read_file",
                arguments_sha256="f1",
                result_bytes=500,
                result_proxy_tokens=100,
                result_item_count=1,
                duration_ms=10.0,
                success=True,
                error_type=None,
            ),
        ]
        run = CodingAgentRun(
            task_id=TASK_BYTE_SIZE.task_id,
            condition="baseline",
            success=True,
            turns=4,
            tool_calls=4,
            failed_tool_calls=0,
            modified_files=(),
            input_tokens=4000,
            cached_tokens=None,
            uncached_tokens=None,
            output_tokens=400,
            model_duration_ms=1000.0,
            wall_clock_ms=1200.0,
            tool_time_ms=100.0,
            tool_events=tuple(loop_events),
        )

        dec = self.gate.decide(
            TASK_BYTE_SIZE,
            repo_root=DEFAULT_REPO_SOURCE,
            training_runs=[run],
            target_reuse_n=1000,
        )
        self.assertEqual(dec.decision, GateDecisionType.RESEARCHER.value)
        self.assertEqual(dec.reason_code, GateReasonCode.RESEARCHER_BREAK_EVEN_VIABLE.value)
        self.assertIn("breaks even at N*=", dec.rationale)

    def test_gate_decision_budget_exceeded_falls_back_to_static_or_no_change(self) -> None:
        # When research calls or tokens are exhausted, gate refuses researcher
        dec = self.gate.decide(
            TASK_BYTE_SIZE,
            repo_root=DEFAULT_REPO_SOURCE,
            current_research_calls=2,  # max is 2
            target_reuse_n=1000,
        )
        self.assertEqual(dec.decision, GateDecisionType.STATIC.value)
        self.assertEqual(dec.reason_code, GateReasonCode.RESEARCHER_BUDGET_EXCEEDED.value)

        # On direct file, budget exceeded returns NO_CHANGE
        dec_direct = self.gate.decide(
            TASK_ASSERT_INT,
            repo_root=DEFAULT_REPO_SOURCE,
            current_research_calls=2,
            target_reuse_n=1000,
        )
        self.assertEqual(dec_direct.decision, GateDecisionType.NO_CHANGE.value)

    def test_gate_decision_incomplete_telemetry_fails_closed(self) -> None:
        incomplete_run = CodingAgentRun(
            task_id="t1",
            condition="baseline",
            success=True,
            turns=1,
            tool_calls=1,
            failed_tool_calls=0,
            modified_files=(),
            input_tokens=100,
            cached_tokens=None,
            uncached_tokens=None,
            output_tokens=20,
            model_duration_ms=10.0,
            wall_clock_ms=15.0,
            tool_time_ms=5.0,
            tool_events=(),
            telemetry_complete=False,  # missing required telemetry!
        )
        dec = self.gate.decide(
            TASK_BYTE_SIZE,
            repo_root=DEFAULT_REPO_SOURCE,
            training_runs=[incomplete_run],
        )
        self.assertEqual(dec.decision, GateDecisionType.NO_CHANGE.value)
        self.assertEqual(dec.reason_code, GateReasonCode.INCOMPLETE_TELEMETRY_FAIL_CLOSED.value)

    def test_gate_decision_clean_trace_no_waste_selects_no_change(self) -> None:
        # Single efficient search + single read -> no navigation waste observed
        clean_events = [
            ToolEvent(
                event_id="e1",
                task_id="t1",
                turn_index=1,
                environment_id="env",
                tool_name="search_files",
                arguments_sha256="s1",
                result_bytes=50,
                result_proxy_tokens=10,
                result_item_count=1,
                duration_ms=5.0,
                success=True,
                error_type=None,
            ),
            ToolEvent(
                event_id="e2",
                task_id="t1",
                turn_index=2,
                environment_id="env",
                tool_name="read_file",
                arguments_sha256="f1",
                result_bytes=200,
                result_proxy_tokens=40,
                result_item_count=1,
                duration_ms=5.0,
                success=True,
                error_type=None,
            ),
        ]
        clean_run = CodingAgentRun(
            task_id=TASK_BYTE_SIZE.task_id,
            condition="baseline",
            success=True,
            turns=2,
            tool_calls=2,
            failed_tool_calls=0,
            modified_files=(),
            input_tokens=1500,
            cached_tokens=None,
            uncached_tokens=None,
            output_tokens=100,
            model_duration_ms=200.0,
            wall_clock_ms=250.0,
            tool_time_ms=20.0,
            tool_events=tuple(clean_events),
        )
        dec = self.gate.decide(
            TASK_BYTE_SIZE,
            repo_root=DEFAULT_REPO_SOURCE,
            training_runs=[clean_run],
        )
        self.assertEqual(dec.decision, GateDecisionType.NO_CHANGE.value)
        self.assertEqual(dec.reason_code, GateReasonCode.NO_NAVIGATION_WASTE_OBSERVED.value)

    def test_real_tool_event_recognition_in_trace_features(self) -> None:
        """Confirm CodingToolExecutor events (search_code, list_files, read_file) map to accurate features."""
        events = [
            ToolEvent(
                event_id="e-1",
                task_id="t-1",
                turn_index=1,
                environment_id="baseline",
                tool_name="search_code",
                arguments_sha256="arg-hash-1",
                result_bytes=200,
                result_proxy_tokens=50,
                result_item_count=1,
                duration_ms=10.0,
                success=True,
                error_type=None,
            ),
            ToolEvent(
                event_id="e-2",
                task_id="t-1",
                turn_index=2,
                environment_id="baseline",
                tool_name="read_file",
                arguments_sha256="arg-read-1",
                result_bytes=500,
                result_proxy_tokens=125,
                result_item_count=1,
                duration_ms=5.0,
                success=True,
                error_type=None,
            ),
            # Repeat search with search_code (should trigger repeated_search)
            ToolEvent(
                event_id="e-3",
                task_id="t-1",
                turn_index=3,
                environment_id="baseline",
                tool_name="search_code",
                arguments_sha256="arg-hash-1",
                result_bytes=200,
                result_proxy_tokens=50,
                result_item_count=1,
                duration_ms=10.0,
                success=True,
                error_type=None,
            ),
            # Use list_files as another search tool with 0 results (triggers empty_search)
            ToolEvent(
                event_id="e-4",
                task_id="t-1",
                turn_index=4,
                environment_id="baseline",
                tool_name="list_files",
                arguments_sha256="arg-list-1",
                result_bytes=100,
                result_proxy_tokens=25,
                result_item_count=0,
                duration_ms=4.0,
                success=True,
                error_type=None,
            ),
        ]
        features = extract_trace_features(events)
        self.assertIsNotNone(features)
        self.assertEqual(features.total_tool_calls, 4)
        self.assertEqual(features.search_tool_calls, 3)  # 2 search_code + 1 list_files
        self.assertEqual(features.read_tool_calls, 1)    # 1 read_file
        self.assertGreater(features.repeated_searches, 0)
        self.assertGreater(features.empty_searches, 0)   # list_files result_item_count=0

    def test_arbitrary_requested_n_scenario_calculation(self) -> None:
        """Evaluate break-even calculates the exact requested N scenario (e.g. N=50) instead of falling back to N=100."""
        features = build_gate_features(TASK_BYTE_SIZE)
        be = evaluate_break_even(features, self.policy, target_reuse_n=50)
        self.assertEqual(be.target_reuse_n, 50)
        scenario_ns = [s.scenario_n for s in be.scenarios]
        self.assertIn(50, scenario_ns)
        target_s = next(s for s in be.scenarios if s.scenario_n == 50)
        self.assertEqual(target_s.scenario_n, 50)
        # N=50 expected static savings: 50 * 1500 = 75,000 tokens
        self.assertEqual(target_s.static_net_savings_tokens, 75_000)
        # Verify decision reflects exact N=50 scenario metrics
        dec = self.gate.decide(TASK_BYTE_SIZE, target_reuse_n=50)
        self.assertEqual(dec.break_even.target_reuse_n, 50)
        self.assertIn("75,000", dec.rationale)
        self.assertIn("36,000", dec.rationale)

    def test_budget_cap_enforcement_in_candidate_evaluation(self) -> None:
        """Budget caps on compute time and tokens force fallback to static or no_change."""
        # Compute time cap exceeded
        dec_time = self.gate.decide(
            TASK_BYTE_SIZE,
            current_compute_seconds=301.0,
        )
        self.assertEqual(dec_time.decision, GateDecisionType.STATIC.value)
        self.assertEqual(dec_time.reason_code, GateReasonCode.RESEARCHER_BUDGET_EXCEEDED.value)
        self.assertIn("compute time cap reached", dec_time.rationale)

        # Research tokens cap exceeded
        dec_tokens = self.gate.decide(
            TASK_BYTE_SIZE,
            current_research_tokens=75_000,
        )
        self.assertEqual(dec_tokens.decision, GateDecisionType.STATIC.value)
        self.assertEqual(dec_tokens.reason_code, GateReasonCode.RESEARCHER_BUDGET_EXCEEDED.value)
        self.assertIn("research token budget reached", dec_tokens.rationale)


class PolicyAblationTests(unittest.TestCase):
    """Offline research evaluation comparing Always NO_CHANGE, STATIC, RESEARCHER, and Gate."""

    def setUp(self) -> None:
        self.policy = OptimizationBudgetPolicy(default_reuse_n=100)
        self.gate = OptimizationGate(self.policy)

    def test_run_policy_ablation_comparison(self) -> None:
        tasks = (
            TASK_ASSERT_INT,  # direct-file control
            TASK_TINYDB_OPERATIONS_INCREMENT,  # direct-file control
            TASK_BYTE_SIZE,  # navigation-sensitive defect
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,  # navigation-sensitive defect
        )

        def make_run(tid: str, cond: str, success: bool, in_tok: int, out_tok: int) -> CodingAgentRun:
            return CodingAgentRun(
                task_id=tid,
                condition=cond,
                success=success,
                turns=3,
                tool_calls=2,
                failed_tool_calls=0,
                modified_files=(),
                input_tokens=in_tok,
                cached_tokens=None,
                uncached_tokens=None,
                output_tokens=out_tok,
                model_duration_ms=300.0,
                wall_clock_ms=400.0,
                tool_time_ms=50.0,
                tool_events=(),
            )

        # Baseline: All 4 tasks pass with baseline token costs
        base_runs = {
            "rsa-assert-int-bool": make_run("rsa-assert-int-bool", "baseline", True, 2000, 200),
            "tinydb-operations-increment-type": make_run("tinydb-operations-increment-type", "baseline", True, 2200, 200),
            "rsa-byte-size-negative": make_run("rsa-byte-size-negative", "baseline", True, 4500, 400),
            "tinydb-queries-matches-flags": make_run("tinydb-queries-matches-flags", "baseline", True, 5000, 400),
        }

        # Static: Direct-file tasks unchanged; navigation tasks save ~1200 tokens
        static_runs = {
            "rsa-assert-int-bool": make_run("rsa-assert-int-bool", "static", True, 2000, 200),
            "tinydb-operations-increment-type": make_run("tinydb-operations-increment-type", "static", True, 2200, 200),
            "rsa-byte-size-negative": make_run("rsa-byte-size-negative", "static", True, 3300, 400),
            "tinydb-queries-matches-flags": make_run("tinydb-queries-matches-flags", "static", True, 3800, 400),
        }

        # Researcher: Direct-file tasks unchanged; navigation tasks save ~2000 tokens
        res_runs = {
            "rsa-assert-int-bool": make_run("rsa-assert-int-bool", "tokenpilot", True, 2000, 200),
            "tinydb-operations-increment-type": make_run("tinydb-operations-increment-type", "tokenpilot", True, 2200, 200),
            "rsa-byte-size-negative": make_run("rsa-byte-size-negative", "tokenpilot", True, 2500, 400),
            "tinydb-queries-matches-flags": make_run("tinydb-queries-matches-flags", "tokenpilot", True, 3000, 400),
        }

        result = run_policy_ablation(
            tasks=tasks,
            gate=self.gate,
            baseline_runs=base_runs,
            static_runs=static_runs,
            researcher_runs=res_runs,
            researcher_overhead_tokens=58_000,
            researcher_overhead_ms=60_000.0,
            target_reuse_n=100,
        )

        self.assertIn("always_no_change", result.policies)
        self.assertIn("always_static", result.policies)
        self.assertIn("always_researcher", result.policies)
        self.assertIn("adaptive_gate", result.policies)

        gate_summary = result.policies["adaptive_gate"]
        self.assertEqual(gate_summary.tasks_attempted, 4)
        self.assertEqual(gate_summary.tasks_passed, 4)
        self.assertEqual(len(gate_summary.regressions_vs_baseline), 0)

        # On direct file tasks, gate avoided researcher overhead
        self.assertEqual(gate_summary.decisions["rsa-assert-int-bool"], "no_change")
        self.assertEqual(gate_summary.decisions["tinydb-operations-increment-type"], "no_change")

        # Check markdown table generation
        md = result.render_markdown()
        self.assertIn("| Policy | Pass Rate |", md)
        self.assertIn("`adaptive_gate`", md)
        self.assertIn("`always_no_change`", md)

    def test_ablation_includes_measured_gate_compute_costs(self) -> None:
        """Measured gate evaluation compute costs are included in ablation economic totals and cost-per-task."""
        tasks = (
            TASK_ASSERT_INT,
            TASK_BYTE_SIZE,
        )

        def make_run(tid: str, cond: str, in_tok: int, out_tok: int, wall_ms: float) -> CodingAgentRun:
            return CodingAgentRun(
                task_id=tid,
                condition=cond,
                success=True,
                turns=2,
                tool_calls=1,
                failed_tool_calls=0,
                modified_files=(),
                input_tokens=in_tok,
                cached_tokens=None,
                uncached_tokens=None,
                output_tokens=out_tok,
                model_duration_ms=wall_ms * 0.8,
                wall_clock_ms=wall_ms,
                tool_time_ms=10.0,
                tool_events=(),
            )

        base_runs = {
            TASK_ASSERT_INT.task_id: make_run(TASK_ASSERT_INT.task_id, "baseline", 2000, 200, 1000.0),
            TASK_BYTE_SIZE.task_id: make_run(TASK_BYTE_SIZE.task_id, "baseline", 4000, 400, 2000.0),
        }
        static_runs = {
            TASK_ASSERT_INT.task_id: make_run(TASK_ASSERT_INT.task_id, "static", 2000, 200, 1000.0),
            TASK_BYTE_SIZE.task_id: make_run(TASK_BYTE_SIZE.task_id, "static", 3000, 300, 1500.0),
        }
        res_runs = {
            TASK_ASSERT_INT.task_id: make_run(TASK_ASSERT_INT.task_id, "tokenpilot", 2000, 200, 1000.0),
            TASK_BYTE_SIZE.task_id: make_run(TASK_BYTE_SIZE.task_id, "tokenpilot", 2500, 250, 1200.0),
        }

        result = run_policy_ablation(
            tasks=tasks,
            gate=self.gate,
            baseline_runs=base_runs,
            static_runs=static_runs,
            researcher_runs=res_runs,
            compute_rate=Decimal("2.00"),
            target_reuse_n=100,
        )

        self.assertEqual(result.evaluation_mode, "synthetic_simulation")
        md = result.render_markdown()
        self.assertIn("Synthetic Simulation / Offline Policy Ablation", md)

        gate_summary = result.policies["adaptive_gate"]
        self.assertGreater(gate_summary.gate_overhead_ms, 0.0)

        # Expected gate evaluation compute cost: gate_overhead_ms in hours * $2.00/hr
        expected_gate_eval_cost = (
            Decimal(str(gate_summary.gate_overhead_ms / 1000.0)) / Decimal("3600.0")
        ) * Decimal("2.00")

        opt_cost = Decimal(gate_summary.optimization_compute_usd)
        self.assertGreaterEqual(opt_cost, Decimal(f"{expected_gate_eval_cost:.6f}"))

        total_cost = Decimal(gate_summary.total_cost_usd)
        cpp = Decimal(gate_summary.cost_per_successful_task_usd)

        # Confirm gate evaluation cost is incorporated into total_cost and cost_per_successful_task
        self.assertGreater(total_cost, Decimal("0.000000"))
        expected_cpp = Decimal(f"{(total_cost / Decimal(gate_summary.tasks_passed)):.6f}")
        self.assertTrue(
            abs(cpp - expected_cpp) <= Decimal("0.000001"),
            f"Expected cpp close to {expected_cpp}, got {cpp}",
        )


class BenchmarkRunnerGateIntegrationTests(unittest.TestCase):
    """End-to-end integration of Adaptive Optimization Gate with BenchmarkRunner and Evidence."""

    def test_runner_adaptive_gate_selects_no_change_on_direct_file_without_researcher_overhead(self) -> None:
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 80,
                        "eval_count": 15,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        # Using adaptive gate on TASK_ASSERT_INT (direct-file control)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_ASSERT_INT],
            holdout_tasks=[TASK_ASSERT_INT],
            use_adaptive_gate=True,
        )

        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        self.assertEqual(report.selected_decision, "no_change")
        self.assertIn("direct-file control", report.selection_rationale)
        self.assertIsNotNone(report.gate_decision)
        self.assertEqual(report.gate_decision["decision"], "no_change")
        self.assertEqual(report.gate_decision["reason_code"], GateReasonCode.DIRECT_FILE_NEGATIVE_CONTROL.value)
        # Zero researcher tokens spent!
        self.assertEqual(report.optimization_overhead["researcher_and_screening_tokens"], 0)

        # Export and verify evidence bundle
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir)
            result = verify_evidence_bundle(bundle_dir)
            self.assertTrue(result.valid, f"Verification errors: {result.errors}")
            self.assertTrue(result.checks["check_claim_validity"])
            self.assertTrue(result.checks["check_provenance_metadata"])

        client.close()

    def test_evidence_verification_catches_tampered_gate_provenance(self) -> None:
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 80,
                        "eval_count": 15,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_ASSERT_INT],
            holdout_tasks=[TASK_ASSERT_INT],
            use_adaptive_gate=True,
        )
        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        import json
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir)

            # Corrupt the gate policy hash in manifest.json
            manifest_p = bundle_dir / "manifest.json"
            m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
            m_data["candidate_provenance"]["gate_decision"]["policy_hash"] = "invalid_hash"
            manifest_p.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

            # Recompute checksums to isolate policy hash verification failure
            from tokenpilot.evidence import (
                CHECKSUMS_FILENAME,
                MANIFEST_FILENAME,
                compute_file_sha256,
            )
            chk_p = bundle_dir / CHECKSUMS_FILENAME
            lines = chk_p.read_text(encoding="utf-8").splitlines()
            new_lines = []
            for l in lines:
                if MANIFEST_FILENAME in l:
                    new_lines.append(f"{compute_file_sha256(manifest_p)}  {MANIFEST_FILENAME}")
                else:
                    new_lines.append(l)
            chk_p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertFalse(result.checks["check_claim_validity"])
            self.assertTrue(any("Invalid or missing gate policy_version or policy_hash" in e for e in result.errors))

        client.close()

    def test_two_repository_mixed_workload_routing(self) -> None:
        """Mixed workload combining RSA direct-file and TinyDB navigation routes appropriately."""
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 90,
                        "eval_count": 20,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        # Heterogeneous workload: 1 direct-file control (RSA) + 1 navigation-sensitive (TinyDB)
        mixed_tasks = [TASK_ASSERT_INT, TASK_TINYDB_STORAGE_READONLY_WRITE]
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=mixed_tasks,
            train_tasks=[TASK_ASSERT_INT, TASK_TINYDB_OPERATIONS_INCREMENT],
            validation_tasks=[TASK_BYTE_SIZE, TASK_TINYDB_QUERIES_MATCHES_FLAGS],
            holdout_tasks=mixed_tasks,
            use_adaptive_gate=True,
            target_reuse_n=1,  # at N=1, navigation task prefers static, direct-file prefers no_change
        )

        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        self.assertEqual(report.selected_decision, "adaptive_gate")
        self.assertIn("Workload-aware adaptive gate routing", report.selection_rationale)
        self.assertEqual(report.benchmark_mode, "smoke_only")
        self.assertIsNotNone(report.gate_decision)
        self.assertEqual(report.gate_decision.get("decision"), "adaptive_gate")
        self.assertEqual(report.gate_decision.get("aggregate_decision"), "adaptive_gate")
        task_decs = report.gate_decision.get("task_decisions", {})
        self.assertEqual(task_decs[TASK_ASSERT_INT.task_id]["decision"], "no_change")
        self.assertEqual(task_decs[TASK_TINYDB_STORAGE_READONLY_WRITE.task_id]["decision"], "static")
        task_treats = report.gate_decision.get("task_treatments", {})
        self.assertEqual(task_treats[TASK_ASSERT_INT.task_id], "no_change")
        self.assertEqual(task_treats[TASK_TINYDB_STORAGE_READONLY_WRITE.task_id], "static")

        # Confirm the first direct-file task DID NOT force NO_CHANGE across the entire run:
        # The TinyDB task materialized a navigation artifact under the tokenpilot arm
        self.assertIn(f"tokenpilot:{TASK_TINYDB_STORAGE_READONLY_WRITE.task_id}:1", report.materialized_artifacts)
        # The direct-file task did not materialize a navigation artifact
        self.assertNotIn(f"tokenpilot:{TASK_ASSERT_INT.task_id}:1", report.materialized_artifacts)

        # Gate execution time is included in overhead compute
        self.assertGreater(report.optimization_overhead["overhead_elapsed_ms"], 0.0)

        # Export and verify evidence bundle
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir)
            result = verify_evidence_bundle(bundle_dir)
            self.assertTrue(result.valid, f"Verification failed: {result.errors}")
            self.assertTrue(result.checks["check_claim_validity"])
            self.assertEqual(result.summary["benchmark_mode"], "smoke_only")

        client.close()

    def test_evidence_verification_catches_tampered_policy_config(self) -> None:
        """Verifier independently recalculates policy_hash from policy_config and rejects tampering."""
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 80,
                        "eval_count": 15,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_ASSERT_INT],
            holdout_tasks=[TASK_ASSERT_INT],
            use_adaptive_gate=True,
        )
        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        import json
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir)

            # Corrupt policy_config in manifest.json (e.g. changing max_research_tokens)
            manifest_p = bundle_dir / "manifest.json"
            m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
            m_data["candidate_provenance"]["gate_decision"]["policy_config"]["max_research_tokens"] = 999999
            manifest_p.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

            # Recompute file checksums to test policy_hash recalculation failure specifically
            from tokenpilot.evidence import (
                CHECKSUMS_FILENAME,
                MANIFEST_FILENAME,
                compute_file_sha256,
            )
            chk_p = bundle_dir / CHECKSUMS_FILENAME
            lines = chk_p.read_text(encoding="utf-8").splitlines()
            new_lines = [
                f"{compute_file_sha256(manifest_p)}  {MANIFEST_FILENAME}" if MANIFEST_FILENAME in l else l
                for l in lines
            ]
            chk_p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertFalse(result.checks["check_claim_validity"])
            self.assertTrue(any("Gate policy_hash mismatch" in e for e in result.errors))

        client.close()

    def test_verifier_forbids_candidate_claim_without_researcher_execution(self) -> None:
        """Verifier rejects candidate claims when researcher was never executed."""
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 80,
                        "eval_count": 15,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=[TASK_ASSERT_INT],
            train_tasks=[TASK_ASSERT_INT],
            validation_tasks=[TASK_ASSERT_INT],
            holdout_tasks=[TASK_ASSERT_INT],
            use_adaptive_gate=True,
        )
        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        import json
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir)

            # Forge selected_decision to 'candidate' without running researcher
            manifest_p = bundle_dir / "manifest.json"
            summary_p = bundle_dir / "summary.json"
            m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
            s_data = json.loads(summary_p.read_text(encoding="utf-8"))

            m_data["selected_decision"] = "candidate"
            s_data["selected_decision"] = "candidate"
            # Set overhead tokens to 0 and optimization_measured to False
            s_data["optimization_overhead"]["total_overhead_tokens"] = 0
            s_data["optimization_overhead"]["optimization_measured"] = False

            manifest_p.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")
            summary_p.write_text(json.dumps(s_data, indent=2) + "\n", encoding="utf-8")

            # Recompute file checksums
            from tokenpilot.evidence import (
                CHECKSUMS_FILENAME,
                MANIFEST_FILENAME,
                SUMMARY_FILENAME,
                compute_file_sha256,
            )
            chk_p = bundle_dir / CHECKSUMS_FILENAME
            chk_lines = [
                f"{compute_file_sha256(manifest_p)}  {MANIFEST_FILENAME}",
                f"{compute_file_sha256(summary_p)}  {SUMMARY_FILENAME}",
            ]
            for l in chk_p.read_text(encoding="utf-8").splitlines():
                if MANIFEST_FILENAME not in l and SUMMARY_FILENAME not in l:
                    chk_lines.append(l)
            chk_p.write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertTrue(any("researcher was never executed" in e for e in result.errors))

        client.close()

    def test_verifier_catches_tampered_task_decisions_with_recomputed_checksums(self) -> None:
        """Verifier catches tampered task decisions even when bundle checksums are recalculated."""
        client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done"},
                        "prompt_eval_count": 90,
                        "eval_count": 20,
                    },
                )
            )
        )
        config = OllamaAgentConfig(max_turns=1, allow_local_inference=True)
        mixed_tasks = [TASK_ASSERT_INT, TASK_TINYDB_STORAGE_READONLY_WRITE]
        runner = BenchmarkRunner(
            config,
            http_client=client,
            tasks=mixed_tasks,
            train_tasks=[TASK_ASSERT_INT, TASK_TINYDB_OPERATIONS_INCREMENT],
            validation_tasks=[TASK_BYTE_SIZE, TASK_TINYDB_QUERIES_MATCHES_FLAGS],
            holdout_tasks=mixed_tasks,
            use_adaptive_gate=True,
            target_reuse_n=1,
        )
        report = runner.run_comparison(
            conditions=("baseline", "static", "tokenpilot"),
            repetitions=1,
        )

        import json
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir)
            initial_result = verify_evidence_bundle(bundle_dir)
            self.assertTrue(initial_result.valid)

            # Tamper manifest.json: change TinyDB decision from 'static' to 'no_change'
            manifest_p = bundle_dir / "manifest.json"
            m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
            m_data["candidate_provenance"]["gate_decision"]["task_decisions"][
                TASK_TINYDB_STORAGE_READONLY_WRITE.task_id
            ]["decision"] = "no_change"

            manifest_p.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

            # Recompute checksums to isolate task-decision semantic audit
            chk_p = bundle_dir / "checksums.sha256"
            lines = chk_p.read_text(encoding="utf-8").splitlines()
            new_lines = []
            for l in lines:
                if "manifest.json" in l:
                    new_lines.append(f"{compute_file_sha256(manifest_p)}  manifest.json")
                else:
                    new_lines.append(l)
            chk_p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertFalse(result.checks["check_claim_validity"])
            # Fails closed on mismatch between task_decision and task_treatments/runs/materialized artifacts
            self.assertTrue(
                any(
                    "treatment mismatch" in e or "materialization violation" in e
                    for e in result.errors
                ),
                f"Expected treatment or materialization error, got: {result.errors}",
            )

        client.close()


if __name__ == "__main__":
    unittest.main()
