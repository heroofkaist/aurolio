"""Comprehensive test suite for TokenPilot evidence bundle generation and offline verification."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx2

from tokenpilot.benchmark.runner import BenchmarkReport, ConditionSummary
from tokenpilot.cli import main
from tokenpilot.evidence import (
    CHECKSUMS_FILENAME,
    DATA_ORIGIN_OBSERVED,
    DATA_ORIGIN_SYNTHETIC,
    EVIDENCE_SCHEMA_VERSION,
    MANIFEST_FILENAME,
    METHODOLOGY_FILENAME,
    REQUIRED_BUNDLE_FILES,
    RUNS_FILENAME,
    SUMMARY_FILENAME,
    compute_benchmark_config_sha256,
    compute_file_sha256,
    export_evidence_bundle,
    get_ollama_metadata,
    verify_evidence_bundle,
)
from tokenpilot.ollama_agent import OllamaAgentConfig
from tokenpilot.optimization.candidates import candidate_identity


def build_valid_report(
    *,
    tasks_passed: int = 1,
    tasks_attempted: int = 1,
    holdout_sealed: bool = True,
    benchmark_mode: str = "independent_benchmark",
    selected_decision: str = "no_change",
    selected_candidate: dict[str, Any] | None = None,
    net_token_savings: int = -4200,
    net_economic_savings_usd: str = "-0.019444",
    positive_net_savings: bool = False,
    savings_eligible: bool = False,
    external_api_billing_usd: str = "0.00",
    train_tasks: list[str] | None = None,
    val_tasks: list[str] | None = None,
    holdout_tasks: list[str] | None = None,
    allow_local_inference: bool = True,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
) -> BenchmarkReport:
    """Build a mathematically and structurally valid BenchmarkReport for testing."""
    compute_rate = Decimal("2.00")
    wall_sec = 12.5
    cost = f"{(Decimal(str(wall_sec)) / Decimal(3600)) * compute_rate:.6f}"

    c_sum = ConditionSummary(
        condition="baseline",
        tasks_attempted=tasks_attempted,
        tasks_passed=tasks_passed,
        success_rate=float(tasks_passed) / float(tasks_attempted) if tasks_attempted else 0.0,
        total_input_tokens=1820,
        total_cached_tokens=0,
        total_uncached_tokens=1820,
        total_output_tokens=245,
        total_tool_calls=3,
        failed_tool_calls=0,
        total_turns=3,
        wall_clock_seconds=wall_sec,
        model_duration_seconds=11.8,
        estimated_local_compute_usd=cost,
        external_api_billing_usd=external_api_billing_usd,
    )

    h_tasks = holdout_tasks or ["rsa-int2bytes-fill-size"]
    target_task = h_tasks[0]

    runs: list[dict[str, Any]] = []
    tok_in_part = 1820 // tasks_attempted
    tok_out_part = 245 // tasks_attempted
    dur_part = (wall_sec / tasks_attempted) * 1000.0

    for rep in range(1, tasks_attempted + 1):
        is_pass = rep <= tasks_passed
        # adjust last run to perfectly match totals
        in_t = tok_in_part if rep < tasks_attempted else 1820 - (tok_in_part * (tasks_attempted - 1))
        out_t = tok_out_part if rep < tasks_attempted else 245 - (tok_out_part * (tasks_attempted - 1))
        w_ms = dur_part if rep < tasks_attempted else (wall_sec * 1000.0) - (dur_part * (tasks_attempted - 1))

        runs.append({
            "accessed_navigation_artifact": False,
            "attempt_id": f"run-baseline-{target_task}-{rep}",
            "cache_telemetry_complete": True,
            "cached_tokens": 0,
            "condition": "baseline",
            "failed_tool_calls": 0,
            "failure_reason": None if is_pass else "Test command failed with non-zero exit code",
            "input_tokens": in_t,
            "integrity_verified": True,
            "model_duration_ms": 11800.0 / tasks_attempted,
            "modified_files": ["rsa/transform.py"] if is_pass else [],
            "navigation_artifact_access_count": 0,
            "navigation_artifact_paths": [],
            "output_tokens": out_t,
            "repetition": rep,
            "split": "holdout",
            "success": is_pass,
            "task_id": target_task,
            "telemetry_complete": True,
            "tool_calls": 3 if rep == 1 else 0,
            "total_tokens": in_t + out_t,
            "turn_diagnostics": [{"done_reason": "stop", "tool_called": True, "tool_name": "read_file", "turn": 1}],
            "turns": 3 if rep == 1 else 0,
            "uncached_tokens": in_t,
            "wall_clock_ms": w_ms,
        })

    splits = {
        "benchmark_mode": benchmark_mode,
        "holdout": h_tasks,
        "holdout_sealed": holdout_sealed,
        "holdout_unsealed_reason": None,
        "train": train_tasks or ["rsa-assert-int-bool"],
        "validation": val_tasks or ["rsa-byte-size-negative"],
    }

    conditions = {"baseline": c_sum}
    if selected_decision == "candidate":
        conditions["tokenpilot"] = ConditionSummary(
            condition="tokenpilot",
            tasks_attempted=tasks_attempted,
            tasks_passed=tasks_passed,
            success_rate=float(tasks_passed) / float(tasks_attempted) if tasks_attempted else 0.0,
            total_input_tokens=1820,
            total_cached_tokens=0,
            total_uncached_tokens=1820,
            total_output_tokens=245,
            total_tool_calls=3,
            failed_tool_calls=0,
            total_turns=3,
            wall_clock_seconds=wall_sec,
            model_duration_seconds=11.8,
            estimated_local_compute_usd=cost,
            external_api_billing_usd=external_api_billing_usd,
        )
        for rep in range(1, tasks_attempted + 1):
            is_pass = rep <= tasks_passed
            in_t = tok_in_part if rep < tasks_attempted else 1820 - (tok_in_part * (tasks_attempted - 1))
            out_t = tok_out_part if rep < tasks_attempted else 245 - (tok_out_part * (tasks_attempted - 1))
            w_ms = dur_part if rep < tasks_attempted else (wall_sec * 1000.0) - (dur_part * (tasks_attempted - 1))
            runs.append({
                "accessed_navigation_artifact": False,
                "attempt_id": f"run-tokenpilot-{target_task}-{rep}",
                "cache_telemetry_complete": True,
                "cached_tokens": 0,
                "condition": "tokenpilot",
                "failed_tool_calls": 0,
                "failure_reason": None if is_pass else "Test command failed with non-zero exit code",
                "input_tokens": in_t,
                "integrity_verified": True,
                "model_duration_ms": 11800.0 / tasks_attempted,
                "modified_files": ["rsa/transform.py"] if is_pass else [],
                "navigation_artifact_access_count": 0,
                "navigation_artifact_paths": [],
                "output_tokens": out_t,
                "repetition": rep,
                "split": "holdout",
                "success": is_pass,
                "task_id": target_task,
                "telemetry_complete": True,
                "tool_calls": 3 if rep == 1 else 0,
                "total_tokens": in_t + out_t,
                "turn_diagnostics": [{"done_reason": "stop", "tool_called": True, "tool_name": "read_file", "turn": 1}],
                "turns": 3 if rep == 1 else 0,
                "uncached_tokens": in_t,
                "wall_clock_ms": w_ms,
            })
    elif selected_decision == "static":
        conditions["static_catalog"] = ConditionSummary(
            condition="static_catalog",
            tasks_attempted=tasks_attempted,
            tasks_passed=tasks_passed,
            success_rate=float(tasks_passed) / float(tasks_attempted) if tasks_attempted else 0.0,
            total_input_tokens=1820,
            total_cached_tokens=0,
            total_uncached_tokens=1820,
            total_output_tokens=245,
            total_tool_calls=3,
            failed_tool_calls=0,
            total_turns=3,
            wall_clock_seconds=wall_sec,
            model_duration_seconds=11.8,
            estimated_local_compute_usd=cost,
            external_api_billing_usd=external_api_billing_usd,
        )
        for rep in range(1, tasks_attempted + 1):
            is_pass = rep <= tasks_passed
            in_t = tok_in_part if rep < tasks_attempted else 1820 - (tok_in_part * (tasks_attempted - 1))
            out_t = tok_out_part if rep < tasks_attempted else 245 - (tok_out_part * (tasks_attempted - 1))
            w_ms = dur_part if rep < tasks_attempted else (wall_sec * 1000.0) - (dur_part * (tasks_attempted - 1))
            runs.append({
                "accessed_navigation_artifact": True,
                "attempt_id": f"run-static_catalog-{target_task}-{rep}",
                "cache_telemetry_complete": True,
                "cached_tokens": 0,
                "condition": "static_catalog",
                "failed_tool_calls": 0,
                "failure_reason": None if is_pass else "Test command failed with non-zero exit code",
                "input_tokens": in_t,
                "integrity_verified": True,
                "model_duration_ms": 11800.0 / tasks_attempted,
                "modified_files": ["rsa/transform.py"] if is_pass else [],
                "navigation_artifact_access_count": 1,
                "navigation_artifact_paths": ["CATALOG.md"],
                "output_tokens": out_t,
                "repetition": rep,
                "split": "holdout",
                "success": is_pass,
                "task_id": target_task,
                "telemetry_complete": True,
                "tool_calls": 3 if rep == 1 else 0,
                "total_tokens": in_t + out_t,
                "turn_diagnostics": [{"done_reason": "stop", "tool_called": True, "tool_name": "read_file", "turn": 1}],
                "turns": 3 if rep == 1 else 0,
                "uncached_tokens": in_t,
                "wall_clock_ms": w_ms,
            })

    return BenchmarkReport(
        model="qwen3:4b",
        tasks=tuple(h_tasks),
        splits=splits,
        conditions=conditions,
        runs=runs,
        per_task_results={},
        optimization_overhead={
            "optimization_measured": True,
            "overhead_compute_cost_usd": "0.019444",
            "overhead_input_tokens": 3800,
            "overhead_output_tokens": 400,
            "overhead_total_tokens": 4200,
            "overhead_wall_clock_seconds": 35.0,
        },
        tokenpilot_delta_vs_baseline={
            "input_tokens_diff": 0,
            "net_economic_savings_usd": net_economic_savings_usd,
            "net_total_token_savings": net_token_savings,
            "positive_net_savings": positive_net_savings,
            "savings_eligible": savings_eligible,
            "total_tokens_diff": 0,
        },
        tokenpilot_delta_vs_static={},
        selected_decision=selected_decision,
        selection_rationale="Evaluated test strategy",
        validation_evaluations={"baseline": {"tasks_passed": 1, "total_tokens": 1800}},
        selected_candidate=selected_candidate,
        measurable_run=True,
        comparison_eligible=True,
        benchmark_mode=benchmark_mode,
        runtime_configuration={
            "model": "qwen3:4b",
            "endpoint": "http://127.0.0.1:11434",
            "temperature": 0.0,
            "max_tokens": 4096,
            "max_turns": max_turns,
            "timeout_seconds": timeout_seconds,
            "allow_local_inference": allow_local_inference,
            "think": False,
        },
    )


class EvidenceBundleExportAndVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.bundle_dir = Path(self.temp_dir.name) / "bundle"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _rehash_bundle(self) -> None:
        """Helper to recalculate file_manifest and checksums.sha256 after an intentional test mutation."""
        manifest_path = self.bundle_dir / MANIFEST_FILENAME
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_data["file_manifest"] = {
            METHODOLOGY_FILENAME: compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME),
            RUNS_FILENAME: compute_file_sha256(self.bundle_dir / RUNS_FILENAME),
            SUMMARY_FILENAME: compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME),
        }
        manifest_path.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        chk_lines = [
            f"{compute_file_sha256(manifest_path)}  {MANIFEST_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME)}  {METHODOLOGY_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / RUNS_FILENAME)}  {RUNS_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME)}  {SUMMARY_FILENAME}",
        ]
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    def test_offline_pilot_bundle_verifies_cleanly(self) -> None:
        """The committed offline pilot demonstration bundle must verify with 10/10 checks."""
        demo_dir = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "evidence"
            / "offline_pilot_bundle"
        )
        self.assertTrue(demo_dir.is_dir(), f"Missing offline demonstration bundle at {demo_dir}")

        for fname in REQUIRED_BUNDLE_FILES:
            self.assertTrue((demo_dir / fname).is_file(), f"Missing bundle file {fname}")

        result = verify_evidence_bundle(demo_dir)
        self.assertTrue(result.valid, f"Verification failed with errors: {result.errors}")
        self.assertEqual(len(result.errors), 0)
        self.assertEqual(result.schema_version, EVIDENCE_SCHEMA_VERSION)
        self.assertEqual(result.summary.get("data_origin"), DATA_ORIGIN_SYNTHETIC)
        for check_name, passed in result.checks.items():
            self.assertTrue(passed, f"Check {check_name} unexpectedly failed")

        # Confirm expected target file is rsa/transform.py
        runs_path = demo_dir / RUNS_FILENAME
        first_line = json.loads(runs_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(first_line["modified_files"], ["rsa/transform.py"])

    def test_export_and_verify_valid_bundle(self) -> None:
        """Exporting a valid BenchmarkReport creates all required files and verifies 100%."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir, bundle_id="test-export-bundle", data_origin=DATA_ORIGIN_SYNTHETIC)

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertTrue(result.valid, f"Verification failed: {result.errors}")
        self.assertEqual(result.bundle_id, "test-export-bundle")
        self.assertEqual(result.schema_version, EVIDENCE_SCHEMA_VERSION)
        self.assertEqual(len(result.errors), 0)
        self.assertTrue(all(result.checks.values()))

    def test_export_keeps_localizer_hint_record(self) -> None:
        """Stage 11H: the localizer record of a run must reach runs.jsonl and still verify."""
        report = build_valid_report()
        info = {"version": "v", "hint": "h", "top_file": "a.py", "top_symbols": ["f"], "overhead_ms": 1.0}
        report.runs[0]["localizer"] = info
        export_evidence_bundle(report, self.bundle_dir, data_origin=DATA_ORIGIN_SYNTHETIC)

        rows = [json.loads(line) for line in (self.bundle_dir / RUNS_FILENAME).read_text().splitlines()]
        self.assertEqual(rows[0]["localizer"], info)
        self.assertTrue(all("localizer" not in row for row in rows[1:]))
        self.assertTrue(verify_evidence_bundle(self.bundle_dir).valid)

    def test_tampered_summary_fails_checksums(self) -> None:
        """Modifying summary.json without recalculating checksums.sha256 must fail verification."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        summary_path = self.bundle_dir / SUMMARY_FILENAME
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        data["bundle_id"] = "tampered-id"
        summary_path.write_text(json.dumps(data) + "\n", encoding="utf-8")

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_checksums_sha256"])
        self.assertTrue(any("Checksum mismatch for summary.json" in e for e in result.errors))

    def test_tampered_manifest_fails_checksums(self) -> None:
        """Modifying manifest.json must fail root checksum validation."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        manifest_path = self.bundle_dir / MANIFEST_FILENAME
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data["schema_version"] = "tampered-v9"
        manifest_path.write_text(json.dumps(data) + "\n", encoding="utf-8")

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_checksums_sha256"])
        self.assertTrue(any("Checksum mismatch for manifest.json" in e for e in result.errors))

    def test_missing_file_in_bundle_fails(self) -> None:
        """If any required file is missing, check_bundle_directory fails immediately."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        (self.bundle_dir / METHODOLOGY_FILENAME).unlink()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_bundle_directory"])
        self.assertTrue(any("missing required file" in e.lower() for e in result.errors))


class ChecksumHardeningFailClosedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.bundle_dir = Path(self.temp_dir.name) / "bundle"
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_empty_checksum_file_fails_closed(self) -> None:
        """An empty checksums.sha256 file must fail closed."""
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("", encoding="utf-8")
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_checksums_sha256"])
        self.assertTrue(any("empty or contains no valid checksum records" in e for e in result.errors))

    def test_missing_checksum_entry_fails(self) -> None:
        """Missing an entry for one of the 4 required files in checksums.sha256 must fail."""
        chk_lines = (self.bundle_dir / CHECKSUMS_FILENAME).read_text(encoding="utf-8").splitlines()
        # Drop summary.json entry
        filtered = [line for line in chk_lines if SUMMARY_FILENAME not in line]
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(filtered) + "\n", encoding="utf-8")

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_checksums_sha256"])
        self.assertTrue(any("missing required entries" in e for e in result.errors))

    def test_duplicate_checksum_entry_fails(self) -> None:
        """Duplicate checksum lines for the same file in checksums.sha256 must fail."""
        chk_lines = (self.bundle_dir / CHECKSUMS_FILENAME).read_text(encoding="utf-8").splitlines()
        chk_lines.append(chk_lines[0])  # Duplicate first entry
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_checksums_sha256"])
        self.assertTrue(any("Duplicate checksum entries" in e for e in result.errors))

    def test_malicious_path_traversal_checksum_fails(self) -> None:
        """Path traversal or unknown filenames in checksums.sha256 must fail."""
        chk_lines = (self.bundle_dir / CHECKSUMS_FILENAME).read_text(encoding="utf-8").splitlines()
        chk_lines.append("0" * 64 + "  ../etc/passwd")
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_checksums_sha256"])
        self.assertTrue(any("Unsafe or path-traversing filenames" in e for e in result.errors))

    def test_symlink_in_bundle_fails(self) -> None:
        """Symlinks for any bundle file must fail closed."""
        target = self.bundle_dir / SUMMARY_FILENAME
        real_file = Path(self.temp_dir.name) / "external_summary.json"
        target.replace(real_file)
        os.symlink(real_file, target)

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_bundle_directory"])
        self.assertTrue(any("Symlinks are forbidden" in e for e in result.errors))

    def test_malformed_sha256_checksum_fails(self) -> None:
        """Non-hex or wrong-length SHA-256 strings in checksums.sha256 must fail."""
        chk_lines = (self.bundle_dir / CHECKSUMS_FILENAME).read_text(encoding="utf-8").splitlines()
        # Replace first digest with invalid non-hex characters
        bad_first = "z" * 64 + "  " + MANIFEST_FILENAME
        new_lines = [bad_first] + chk_lines[1:]
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(new_lines) + "\n", encoding="utf-8")

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_checksums_sha256"])
        self.assertTrue(any("Malformed SHA-256 digests" in e for e in result.errors))


class MathematicalAndEconomicIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.bundle_dir = Path(self.temp_dir.name) / "bundle"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _rehash_bundle(self) -> None:
        manifest_path = self.bundle_dir / MANIFEST_FILENAME
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_data["file_manifest"] = {
            METHODOLOGY_FILENAME: compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME),
            RUNS_FILENAME: compute_file_sha256(self.bundle_dir / RUNS_FILENAME),
            SUMMARY_FILENAME: compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME),
        }
        manifest_path.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        chk_lines = [
            f"{compute_file_sha256(manifest_path)}  {MANIFEST_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME)}  {METHODOLOGY_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / RUNS_FILENAME)}  {RUNS_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME)}  {SUMMARY_FILENAME}",
        ]
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    def test_gate_time_in_run_cost_is_not_charged_again(self) -> None:
        report = build_valid_report(selected_decision="static", net_economic_savings_usd="-0.016667")
        report.optimization_overhead["gate_already_included_in_wall_clock"] = True
        for run in report.runs:
            if run["condition"] == "static_catalog":
                run["adaptive_gate_overhead_ms"] = 5000.0
        export_evidence_bundle(report, self.bundle_dir)

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertTrue(result.valid, result.errors)
        self.assertTrue(any("net compute: $-0.016667" in warning for warning in result.warnings))

    def test_gate_time_cannot_exceed_its_run_wall_time(self) -> None:
        report = build_valid_report(selected_decision="static")
        report.optimization_overhead["gate_already_included_in_wall_clock"] = True
        for run in report.runs:
            if run["condition"] == "static_catalog":
                run["adaptive_gate_overhead_ms"] = 13000.0
        export_evidence_bundle(report, self.bundle_dir)

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.checks["check_economic_recalculation"])
        self.assertTrue(any("exceeds run wall time" in error for error in result.errors))

    def test_export_fully_loaded_cost_charges_incremental_overhead_to_treatment(self) -> None:
        report = build_valid_report(selected_decision="static", net_economic_savings_usd="-0.016667")
        report.optimization_overhead.update(
            gate_already_included_in_wall_clock=True,
            treatment_condition="static_catalog",
            incremental_overhead_compute_usd="0.016667",
        )
        treatment, = [run for run in report.runs if run["condition"] == "static_catalog"]
        treatment["adaptive_gate_overhead_ms"] = 5000.0
        report.conditions["static"] = replace(report.conditions["static_catalog"], condition="static")
        report.runs.append({
            **treatment,
            "condition": "static",
            "attempt_id": treatment["attempt_id"].replace("static_catalog", "static", 1),
            "adaptive_gate_overhead_ms": 0.0,
        })
        report.materialized_artifacts[f"static:{treatment['task_id']}:1"] = {
            "materialization_elapsed_ms": 1800.0
        }
        report.optimization_overhead["materialization_compute_usd_by_condition"] = {
            "baseline": "0.000000", "static_catalog": "0.000000", "static": "0.001000",
        }
        export_evidence_bundle(report, self.bundle_dir)

        summary_path = self.bundle_dir / SUMMARY_FILENAME
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        conditions = summary["conditions"]
        self.assertEqual(conditions["static"]["fully_loaded_cost_per_successful_task_usd"], "0.007944")
        self.assertEqual(conditions["baseline"]["fully_loaded_cost_per_successful_task_usd"], "0.006944")
        self.assertEqual(
            conditions["static_catalog"]["fully_loaded_cost_per_successful_task_usd"], "0.023611"
        )

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertTrue(result.valid, result.errors)
        conditions["static_catalog"]["fully_loaded_cost_per_successful_task_usd"] = "0.000001"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.checks["check_economic_recalculation"])
        self.assertTrue(any("Fully loaded cost recalculation mismatch" in error for error in result.errors))

    def test_omitted_failed_run_fails_completeness(self) -> None:
        """If a failed run is omitted from runs.jsonl, run completeness check fails."""
        report = build_valid_report(tasks_passed=1, tasks_attempted=2)
        export_evidence_bundle(report, self.bundle_dir)

        # Drop the second run from runs.jsonl
        runs_lines = (self.bundle_dir / RUNS_FILENAME).read_text(encoding="utf-8").splitlines()
        (self.bundle_dir / RUNS_FILENAME).write_text(runs_lines[0] + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_run_completeness"])
        self.assertTrue(any("Run count mismatch" in e for e in result.errors))

    def test_forged_net_economic_savings_with_recomputed_hashes_fails(self) -> None:
        """A forged positive net savings claim with recomputed checksums must fail independent recalculation."""
        report = build_valid_report(net_token_savings=-4200, net_economic_savings_usd="-0.019444")
        export_evidence_bundle(report, self.bundle_dir)

        # Forger edits summary.json to falsely report positive savings
        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["tokenpilot_delta_vs_baseline"]["net_total_token_savings"] = 5000
        s_data["tokenpilot_delta_vs_baseline"]["net_economic_savings_usd"] = "15.000000"
        s_data["tokenpilot_delta_vs_baseline"]["positive_net_savings"] = True
        s_data["tokenpilot_delta_vs_baseline"]["savings_eligible"] = True
        sum_path.write_text(json.dumps(s_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        # Forger recalculates valid SHA-256 digests
        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)

        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_economic_recalculation"])
        self.assertTrue(any("Net token savings mismatch" in e for e in result.errors))

    def test_forged_token_deltas_fails(self) -> None:
        """Mutating input_tokens_diff in summary.json triggers recalculation rejection."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["tokenpilot_delta_vs_baseline"]["input_tokens_diff"] = -999
        sum_path.write_text(json.dumps(s_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_economic_recalculation"])
        self.assertTrue(any("Input token delta mismatch" in e for e in result.errors))

    def test_zero_passed_requires_null_cost_per_successful_task(self) -> None:
        """When tasks_passed == 0, cost_per_successful_task_usd must be null."""
        report = build_valid_report(tasks_passed=0, tasks_attempted=1)
        export_evidence_bundle(report, self.bundle_dir)

        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["conditions"]["baseline"]["cost_per_successful_task_usd"] = "0.006944"
        sum_path.write_text(json.dumps(s_data) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_denominators"])
        self.assertTrue(any("cost_per_successful_task_usd must be null" in e for e in result.errors))

    def test_passed_task_cannot_have_null_cost_per_successful_task(self) -> None:
        """When tasks_passed > 0, cost_per_successful_task_usd cannot be null."""
        report = build_valid_report(tasks_passed=1, tasks_attempted=1)
        export_evidence_bundle(report, self.bundle_dir)

        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["conditions"]["baseline"]["cost_per_successful_task_usd"] = None
        sum_path.write_text(json.dumps(s_data) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_denominators"])
        self.assertTrue(any("cost_per_successful_task_usd is null but 1 tasks passed" in e for e in result.errors))

    def test_mutated_token_total_fails_economic_recalculation(self) -> None:
        """Mutating total_input_tokens in summary.json triggers economic recalculation failure."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["conditions"]["baseline"]["total_input_tokens"] = 9999
        sum_path.write_text(json.dumps(s_data) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_economic_recalculation"])
        self.assertTrue(any("Token recalculation mismatch" in e for e in result.errors))

    def test_false_paid_api_billing_claim_fails(self) -> None:
        """Claiming non-zero external API billing on local inference triggers fraud check."""
        report = build_valid_report(external_api_billing_usd="15.50")
        export_evidence_bundle(report, self.bundle_dir)

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_claim_validity"])
        self.assertTrue(any("False billing claim" in e for e in result.errors))


class FrozenAttemptMatrixAndProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.bundle_dir = Path(self.temp_dir.name) / "bundle"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _rehash_bundle(self) -> None:
        manifest_path = self.bundle_dir / MANIFEST_FILENAME
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_data["file_manifest"] = {
            METHODOLOGY_FILENAME: compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME),
            RUNS_FILENAME: compute_file_sha256(self.bundle_dir / RUNS_FILENAME),
            SUMMARY_FILENAME: compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME),
        }
        manifest_path.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        chk_lines = [
            f"{compute_file_sha256(manifest_path)}  {MANIFEST_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME)}  {METHODOLOGY_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / RUNS_FILENAME)}  {RUNS_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME)}  {SUMMARY_FILENAME}",
        ]
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    def test_duplicate_attempt_id_fails(self) -> None:
        """Duplicate attempt IDs in runs.jsonl must trigger run completeness failure."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        runs_lines = (self.bundle_dir / RUNS_FILENAME).read_text(encoding="utf-8").splitlines()
        # Append duplicate line with same attempt_id
        runs_lines.append(runs_lines[0])
        (self.bundle_dir / RUNS_FILENAME).write_text("\n".join(runs_lines) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_run_completeness"])
        self.assertTrue(any("Duplicate attempt IDs" in e for e in result.errors))

    def test_missing_expected_attempt_fails(self) -> None:
        """Missing an attempt declared in the attempt_matrix triggers completeness failure."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        # Inject an expected attempt not present in runs.jsonl
        m_data["attempt_matrix"]["expected_attempts"].append({
            "attempt_id": "run-baseline-rsa-int2bytes-fill-size-99",
            "condition": "baseline",
            "repetition": 99,
            "split": "holdout",
            "task_id": "rsa-int2bytes-fill-size",
        })
        m_path.write_text(json.dumps(m_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_run_completeness"])
        self.assertTrue(any("Missing expected attempts" in e for e in result.errors))

    def test_holdout_task_split_mismatch_fails(self) -> None:
        """A run in holdout evaluating a training task triggers split mismatch failure."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        # Mutate run to evaluate rsa-assert-int-bool (training task) during holdout
        runs_lines = (self.bundle_dir / RUNS_FILENAME).read_text(encoding="utf-8").splitlines()
        first_run = json.loads(runs_lines[0])
        first_run["task_id"] = "rsa-assert-int-bool"
        (self.bundle_dir / RUNS_FILENAME).write_text(json.dumps(first_run) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_split_isolation"])
        self.assertTrue(any("Holdout task/split mismatch" in e for e in result.errors))

    def test_incorrect_config_fingerprint_fails(self) -> None:
        """A forged or mismatched benchmark_config_sha256 must fail provenance verification."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["configuration"]["benchmark_config_sha256"] = "0" * 64
        m_path.write_text(json.dumps(m_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_provenance_metadata"])
        self.assertTrue(any("Configuration fingerprint mismatch" in e for e in result.errors))

    def test_synthetic_fixture_labeling_verified(self) -> None:
        """Invalid data_origin classification must be rejected."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["data_origin"] = "unverified_internet_claim"
        m_path.write_text(json.dumps(m_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_provenance_metadata"])
        self.assertTrue(any("Invalid or missing data_origin" in e for e in result.errors))

    def test_missing_model_digest_allowed_as_null_but_architecture_name_rejected(self) -> None:
        """model_digest can be null, but substituting architecture name 'qwen2' must fail."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        # 1. Test null digest is allowed
        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["environment"]["model_digest"] = None
        m_path.write_text(json.dumps(m_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self._rehash_bundle()

        res_null = verify_evidence_bundle(self.bundle_dir)
        self.assertTrue(res_null.valid)

        # 2. Test architecture name is rejected
        m_data["environment"]["model_digest"] = "qwen2"
        m_path.write_text(json.dumps(m_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self._rehash_bundle()

        res_arch = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(res_arch.valid)
        self.assertFalse(res_arch.checks["check_provenance_metadata"])
        self.assertTrue(any("Model architecture name 'qwen2' cannot be substituted" in e for e in res_arch.errors))

    def test_contaminated_splits_with_sealed_holdout_fails(self) -> None:
        """If train and validation overlap while holdout_sealed=True, check_split_isolation fails."""
        report = build_valid_report(
            train_tasks=["task-A"],
            val_tasks=["task-A"],
            holdout_tasks=["task-B"],
            holdout_sealed=True,
            benchmark_mode="independent_benchmark",
        )
        export_evidence_bundle(report, self.bundle_dir)

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_split_isolation"])
        self.assertTrue(any("Split contamination" in e for e in result.errors))

    def test_single_task_run_cannot_claim_sealed_holdout(self) -> None:
        """A run with only 1 unique task cannot claim holdout_sealed=True."""
        report = build_valid_report(
            train_tasks=["task-A"],
            val_tasks=["task-A"],
            holdout_tasks=["task-A"],
            holdout_sealed=True,
            benchmark_mode="independent_benchmark",
        )
        export_evidence_bundle(report, self.bundle_dir)

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_split_isolation"])
        self.assertTrue(any("Invalid sealed holdout: single-task run" in e for e in result.errors))

    def test_smoke_only_cannot_claim_savings_eligible(self) -> None:
        """A smoke_only run cannot claim savings_eligible=True."""
        report = build_valid_report(
            train_tasks=["task-A"],
            val_tasks=["task-A"],
            holdout_tasks=["task-A"],
            holdout_sealed=False,
            benchmark_mode="smoke_only",
            savings_eligible=True,
        )
        export_evidence_bundle(report, self.bundle_dir)

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_split_isolation"])
        self.assertTrue(any("Savings eligibility violation: smoke_only mode" in e for e in result.errors))

    def test_missing_repo_provenance_fails(self) -> None:
        """Missing repository name, commit, or license triggers provenance failure."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["benchmark_repo"]["name"] = ""
        m_path.write_text(json.dumps(m_data) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_provenance_metadata"])
        self.assertTrue(any("Benchmark repository provenance incomplete" in e for e in result.errors))

    def test_invalid_candidate_identity_fails_claims(self) -> None:
        """If selected_decision is 'candidate' and candidate_id does not match identity, fail."""
        cand_dict = {
            "candidate_id": "forged_candidate_id_1234567890abcdef",
            "parent_hash": "a" * 64,
            "transform": "create_navigation_catalog",
            "parameters": {"scope": "all"},
            "artifact_hash": "b" * 64,
        }
        report = build_valid_report(
            selected_decision="candidate",
            selected_candidate=cand_dict,
        )
        export_evidence_bundle(report, self.bundle_dir)

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_claim_validity"])
        self.assertTrue(any("Candidate identity mismatch" in e for e in result.errors))

    def test_valid_candidate_identity_passes_claims(self) -> None:
        """When candidate_id matches candidate_identity canonical hash, check_claim_validity passes."""
        parent_hash = "a" * 64
        transform = "create_navigation_catalog"
        params = {"scope": "all"}
        art_hash = "b" * 64
        cid = candidate_identity(parent_hash, transform, params, art_hash)
        cand_dict = {
            "candidate_id": cid,
            "parent_hash": parent_hash,
            "transform": transform,
            "parameters": params,
            "artifact_hash": art_hash,
        }
        report = build_valid_report(
            selected_decision="candidate",
            selected_candidate=cand_dict,
        )
        export_evidence_bundle(report, self.bundle_dir)

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertTrue(result.valid, f"Expected valid, got errors: {result.errors}")
        self.assertTrue(result.checks["check_claim_validity"])

    def test_missing_manifest_attempt_matrix_fails_closed(self) -> None:
        """Missing manifest.attempt_matrix triggers fail-closed completeness check."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        del m_data["attempt_matrix"]
        m_path.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_run_completeness"])
        self.assertTrue(any("Missing, empty, or malformed 'attempt_matrix'" in e for e in result.errors))

    def test_malformed_attempt_matrix_fails_closed(self) -> None:
        """Empty conditions, zero repetitions, or empty expected_attempts fails completeness."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["attempt_matrix"] = {
            "conditions": [],
            "expected_attempts": [],
            "repetitions": 0,
        }
        m_path.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_run_completeness"])
        self.assertTrue(any("Invalid or empty 'conditions'" in e for e in result.errors))

    def test_attempt_tuple_mismatch_fails_closed(self) -> None:
        """Attempt ID matches expected ID, but condition, task, repetition, or split differs."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        runs_path = self.bundle_dir / RUNS_FILENAME
        runs = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines()]
        # Tamper with recorded repetition (expected 1, recorded 2)
        runs[0]["repetition"] = 2
        runs_path.write_text("\n".join(json.dumps(r) for r in runs) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_run_completeness"])
        self.assertTrue(any("Attempt tuple mismatch" in e for e in result.errors))

    def test_uncommitted_preregistration_claim_fails(self) -> None:
        """Claiming preregistration without verifiable external commitment fails provenance check."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["preregistered"] = True
        m_path.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_provenance_metadata"])
        self.assertTrue(any("without verifiable external commitment" in e for e in result.errors))

    def test_selected_static_catalog_verification_passes(self) -> None:
        """A valid static selection bundle with static_catalog treatment passes recalculation."""
        report = build_valid_report(selected_decision="static")
        export_evidence_bundle(report, self.bundle_dir)

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertTrue(result.valid, f"Expected valid, got errors: {result.errors}")
        self.assertTrue(result.checks["check_economic_recalculation"])

    def test_forged_static_catalog_token_deltas_fails(self) -> None:
        """Forging input_tokens_diff for static_catalog fails economic recalculation."""
        report = build_valid_report(selected_decision="static")
        export_evidence_bundle(report, self.bundle_dir)

        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["tokenpilot_delta_vs_baseline"]["input_tokens_diff"] = -888
        sum_path.write_text(json.dumps(s_data, indent=2) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_economic_recalculation"])
        self.assertTrue(any("Input token delta mismatch vs baseline for 'static_catalog'" in e for e in result.errors))

    def test_forged_static_catalog_net_economic_savings_fails(self) -> None:
        """Forging net_economic_savings_usd for static_catalog fails economic recalculation."""
        report = build_valid_report(selected_decision="static")
        export_evidence_bundle(report, self.bundle_dir)

        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["tokenpilot_delta_vs_baseline"]["net_economic_savings_usd"] = "99.999999"
        sum_path.write_text(json.dumps(s_data, indent=2) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_economic_recalculation"])
        self.assertTrue(any("Net economic savings mismatch vs baseline for 'static_catalog'" in e for e in result.errors))

    def test_missing_treatment_arm_for_static_decision_fails(self) -> None:
        """If selected_decision is 'static' but static_catalog arm is omitted, recalculation fails closed."""
        report = build_valid_report(selected_decision="static")
        export_evidence_bundle(report, self.bundle_dir)

        # Remove static_catalog from runs.jsonl
        runs_path = self.bundle_dir / RUNS_FILENAME
        runs = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines()]
        runs = [r for r in runs if r["condition"] != "static_catalog"]
        runs_path.write_text("\n".join(json.dumps(r) for r in runs) + "\n", encoding="utf-8")

        # Also remove from summary conditions and attempt matrix to isolate the recalculation check
        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["conditions"].pop("static_catalog", None)
        sum_path.write_text(json.dumps(s_data, indent=2) + "\n", encoding="utf-8")

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["attempt_matrix"]["conditions"] = [c for c in m_data["attempt_matrix"]["conditions"] if c != "static_catalog"]
        m_data["attempt_matrix"]["expected_attempts"] = [a for a in m_data["attempt_matrix"]["expected_attempts"] if a["condition"] != "static_catalog"]
        m_path.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_economic_recalculation"])
        self.assertTrue(any("treatment arm 'static_catalog' is missing from holdout execution records" in e for e in result.errors))

    def test_externally_attested_data_origin_rejected_in_v1(self) -> None:
        """data_origin 'externally_attested' is explicitly rejected in evidence-v1."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["data_origin"] = "externally_attested"
        m_path.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

        sum_path = self.bundle_dir / SUMMARY_FILENAME
        s_data = json.loads(sum_path.read_text(encoding="utf-8"))
        s_data["data_origin"] = "externally_attested"
        sum_path.write_text(json.dumps(s_data, indent=2) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_provenance_metadata"])
        self.assertTrue(any("externally_attested' is rejected in tokenpilot-evidence-v1" in e for e in result.errors))

    def test_export_evidence_bundle_rejects_externally_attested(self) -> None:
        """Calling export_evidence_bundle with data_origin='externally_attested' raises ValueError."""
        report = build_valid_report()
        with self.assertRaises(ValueError) as ctx:
            export_evidence_bundle(report, self.bundle_dir, data_origin="externally_attested")
        self.assertIn("not supported in schema 'tokenpilot-evidence-v1'", str(ctx.exception))


class PrivacyAndRedactionAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.bundle_dir = Path(self.temp_dir.name) / "bundle"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _rehash_bundle(self) -> None:
        manifest_path = self.bundle_dir / MANIFEST_FILENAME
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_data["file_manifest"] = {
            METHODOLOGY_FILENAME: compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME),
            RUNS_FILENAME: compute_file_sha256(self.bundle_dir / RUNS_FILENAME),
            SUMMARY_FILENAME: compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME),
        }
        manifest_path.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        chk_lines = [
            f"{compute_file_sha256(manifest_path)}  {MANIFEST_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME)}  {METHODOLOGY_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / RUNS_FILENAME)}  {RUNS_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME)}  {SUMMARY_FILENAME}",
        ]
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    def test_privacy_leak_private_thinking_field_fails(self) -> None:
        """Leaked thinking field in runs.jsonl fails check_privacy_audit."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        runs_path = self.bundle_dir / RUNS_FILENAME
        runs_lines = runs_path.read_text(encoding="utf-8").strip().splitlines()
        first_run = json.loads(runs_lines[0])
        first_run["thinking"] = "Secret inner chain of thought"
        runs_path.write_text(json.dumps(first_run) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_privacy_audit"])
        self.assertTrue(any("private reasoning or thinking leaked" in e for e in result.errors))

    def test_privacy_leak_think_tag_fails(self) -> None:
        """Leaked <think> tag in runs.jsonl fails check_privacy_audit."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        runs_path = self.bundle_dir / RUNS_FILENAME
        runs_lines = runs_path.read_text(encoding="utf-8").strip().splitlines()
        first_run = json.loads(runs_lines[0])
        first_run["turn_diagnostics"] = [{"notes": "<think>private internal reasoning</think>"}]
        runs_path.write_text(json.dumps(first_run) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_privacy_audit"])
        self.assertTrue(any("raw <think> block" in e for e in result.errors))

    def test_privacy_leak_api_credential_in_manifest_fails(self) -> None:
        """Leaked API credential in manifest.json fails check_privacy_audit across text files."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        m_path = self.bundle_dir / MANIFEST_FILENAME
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["uncertainty_and_limitations"].append("Tested with sk-ant-api03-secretkey1234567890")
        m_path.write_text(json.dumps(m_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_privacy_audit"])
        self.assertTrue(any("Anthropic API credential in manifest.json" in e for e in result.errors))


class CLIVerificationCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.bundle_dir = Path(self.temp_dir.name) / "bundle"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_cli_verify_evidence_human_report(self) -> None:
        """CLI verify-evidence outputs human-readable report and exits 0 on valid bundle."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir, bundle_id="cli-test-bundle", data_origin=DATA_ORIGIN_SYNTHETIC)

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            main(["verify-evidence", str(self.bundle_dir)])

        output = stdout.getvalue()
        self.assertIn("TOKENPILOT EVIDENCE BUNDLE VERIFICATION REPORT", output)
        self.assertIn("Bundle ID:      cli-test-bundle", output)
        self.assertIn("Data Origin:    synthetic_fixture", output)
        self.assertIn("PASSED (VALID AUDIT TRAIL)", output)
        self.assertIn("[✓] check_checksums_sha256", output)
        self.assertIn("[✓] check_economic_recalculation", output)

    def test_cli_verify_evidence_json(self) -> None:
        """CLI verify-evidence --json outputs valid JSON structure and exits 0."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir, bundle_id="cli-json-bundle", data_origin=DATA_ORIGIN_SYNTHETIC)

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            main(["verify-evidence", str(self.bundle_dir), "--json"])

        output = stdout.getvalue()
        data = json.loads(output)
        self.assertEqual(data["bundle_id"], "cli-json-bundle")
        self.assertEqual(data["schema_version"], EVIDENCE_SCHEMA_VERSION)
        self.assertEqual(data["summary"]["data_origin"], DATA_ORIGIN_SYNTHETIC)
        self.assertTrue(data["valid"])
        self.assertEqual(data["errors"], [])
        self.assertTrue(data["checks"]["check_economic_recalculation"])

    def test_cli_verify_evidence_failure_exit_code(self) -> None:
        """CLI verify-evidence raises SystemExit(1) on invalid or tampered bundle."""
        report = build_valid_report()
        export_evidence_bundle(report, self.bundle_dir)

        # Corrupt summary file
        (self.bundle_dir / SUMMARY_FILENAME).write_text("corrupted", encoding="utf-8")

        stderr = io.StringIO()
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                main(["verify-evidence", str(self.bundle_dir)])
            self.assertEqual(ctx.exception.code, 1)

        output = stdout.getvalue()
        self.assertIn("FAILED (VERIFICATION REJECTED)", output)


class ConfigurationIntegrityAndProvenanceTests(unittest.TestCase):
    """Tests ensuring configuration integrity, execution binding, and contradiction detection."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.bundle_dir = Path(self.temp_dir.name) / "bundle"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _rehash_bundle(self) -> None:
        manifest_path = self.bundle_dir / MANIFEST_FILENAME
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        cfg = manifest_data.get("configuration", {})
        if "benchmark_config_sha256" in cfg:
            cfg["benchmark_config_sha256"] = compute_benchmark_config_sha256(cfg)
        manifest_data["file_manifest"] = {
            METHODOLOGY_FILENAME: compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME),
            RUNS_FILENAME: compute_file_sha256(self.bundle_dir / RUNS_FILENAME),
            SUMMARY_FILENAME: compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME),
        }
        manifest_path.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        chk_lines = [
            f"{compute_file_sha256(manifest_path)}  {MANIFEST_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / METHODOLOGY_FILENAME)}  {METHODOLOGY_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / RUNS_FILENAME)}  {RUNS_FILENAME}",
            f"{compute_file_sha256(self.bundle_dir / SUMMARY_FILENAME)}  {SUMMARY_FILENAME}",
        ]
        (self.bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    def test_export_evidence_bundle_uses_report_runtime_configuration_nondefault(self) -> None:
        """Export must bind to actual nondefault runtime configuration captured in BenchmarkReport."""
        report = build_valid_report(
            allow_local_inference=True,
            max_turns=5,
            timeout_seconds=42.0,
        )
        export_evidence_bundle(report, self.bundle_dir)

        manifest = json.loads((self.bundle_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        cfg = manifest["configuration"]
        self.assertEqual(cfg["max_turns"], 5)
        self.assertEqual(cfg["timeout_seconds"], 42.0)
        self.assertTrue(cfg["allow_local_inference"])
        self.assertEqual(manifest["configuration_provenance"], "authenticated_runtime")

        result = verify_evidence_bundle(self.bundle_dir)
        self.assertTrue(result.valid, f"Verification failed: {result.errors}")
        self.assertTrue(result.checks["check_provenance_metadata"])

    def test_export_evidence_bundle_rejects_configuration_mismatch(self) -> None:
        """Exporter must fail closed if independently supplied config contradicts BenchmarkReport."""
        report = build_valid_report(
            allow_local_inference=True,
            max_turns=6,
            timeout_seconds=120.0,
        )
        contradictory_config = OllamaAgentConfig(
            max_turns=8,
            timeout_seconds=180.0,
            allow_local_inference=False,
        )
        with self.assertRaises(ValueError) as ctx:
            export_evidence_bundle(report, self.bundle_dir, config=contradictory_config)

        err_msg = str(ctx.exception)
        self.assertIn("Configuration mismatch between BenchmarkReport and export config", err_msg)
        self.assertIn("max_turns", err_msg)
        self.assertIn("timeout_seconds", err_msg)
        self.assertIn("allow_local_inference", err_msg)

    def test_verifier_rejects_observed_local_with_forbidden_local_inference(self) -> None:
        """Offline verifier detects contradictory observed_local run with allow_local_inference=False."""
        report = build_valid_report(allow_local_inference=True)
        export_evidence_bundle(report, self.bundle_dir, data_origin=DATA_ORIGIN_OBSERVED)

        # Alter manifest to falsely claim local inference was disabled
        manifest_path = self.bundle_dir / MANIFEST_FILENAME
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["configuration"]["allow_local_inference"] = False
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_provenance_metadata"])
        self.assertTrue(any("Contradictory configuration: data_origin is 'observed_local'" in e for e in result.errors))

    def test_verifier_rejects_run_turns_exceeding_max_turns(self) -> None:
        """Offline verifier fails when run turns exceed configuration max_turns bound."""
        report = build_valid_report(allow_local_inference=True, max_turns=4)
        export_evidence_bundle(report, self.bundle_dir)

        # Modify runs.jsonl so run has 6 turns exceeding max_turns=4
        runs_path = self.bundle_dir / RUNS_FILENAME
        lines = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in lines:
            r["turns"] = 6
        runs_path.write_text("\n".join(json.dumps(l, sort_keys=True) for l in lines) + "\n", encoding="utf-8")

        self._rehash_bundle()
        result = verify_evidence_bundle(self.bundle_dir)
        self.assertFalse(result.valid)
        self.assertFalse(result.checks["check_provenance_metadata"])
        self.assertTrue(any("exceeding configuration max_turns=4" in e for e in result.errors))

    def test_get_ollama_metadata_retrieves_tags_digest(self) -> None:
        """get_ollama_metadata successfully queries /api/tags when /api/show omits top-level digest."""
        expected_digest = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"

        def mock_handler(request: httpx2.Request) -> httpx2.Response:
            path = request.url.path
            if path == "/api/version":
                return httpx2.Response(200, request=request, json={"version": "0.40.16"})
            if path == "/api/show":
                # Returns model info without top-level digest (as in Ollama 0.40.16)
                return httpx2.Response(200, request=request, json={"details": {"format": "gguf"}})
            if path == "/api/tags":
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "models": [
                            {"name": "qwen3:4b", "model": "qwen3:4b", "digest": expected_digest}
                        ]
                    },
                )
            return httpx2.Response(404, request=request)

        client = httpx2.Client(base_url="http://127.0.0.1:11434", transport=httpx2.MockTransport(mock_handler))
        meta = get_ollama_metadata(model="qwen3:4b", http_client=client)
        self.assertEqual(meta["model_digest"], expected_digest)
        self.assertEqual(meta["ollama_version"], "0.40.16")
        client.close()
