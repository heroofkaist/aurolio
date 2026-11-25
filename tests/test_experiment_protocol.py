"""Offline regression tests for Stage 7.1 frozen experiment protocols.

Tests verify:
- Deterministic protocol hashing and tamper resistance
- Frozen task specs, upstream commits, and ground-truth test hashes
- Pre-flight validation of runner configuration and disk test integrity
- Strict adherence to frozen execution order and attempt matrix
- Cumulative turn and wall-clock budget enforcement
- Independent test grading and artifact access verification
- Refusal of savings claims when artifacts are not accessed, tests fail, or tokens regress
- Export and independent offline verification of protocol evidence bundles
- Tamper detection for bundles with altered protocols or omitted runs
- Resolution of Issue #10 historical provenance limitations without fabricating evidence
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx2

from tokenpilot.benchmark.protocol import (
    ExperimentProtocol,
    FrozenTaskSpec,
    build_experiment_protocol,
    create_stage7_active_static_pilot_protocol,
    create_stage7_pilot_protocol,
)
from tokenpilot.benchmark.runner import BenchmarkRunner, prepare_benchmark_workspace
from tokenpilot.benchmark.tasks import (
    TASK_ASSERT_INT,
    TASK_INT2BYTES,
    TASK_TINYDB_STORAGE_READONLY_WRITE,
    CodingTask,
)
from tokenpilot.cli import main
from tokenpilot.evidence import (
    CHECKSUMS_FILENAME,
    MANIFEST_FILENAME,
    METHODOLOGY_FILENAME,
    RUNS_FILENAME,
    SUMMARY_FILENAME,
    compute_file_sha256,
    export_evidence_bundle,
    verify_evidence_bundle,
)
from tokenpilot.ollama_agent import OllamaAgentConfig, OllamaTargetAgent


def make_legacy_config(**kwargs: Any) -> OllamaAgentConfig:
    """Construct an OllamaAgentConfig locked to versioned legacy execution semantics (0 recoveries)."""
    opts: dict[str, Any] = {
        "model": "qwen3:4b",
        "max_turns": 6,
        "timeout_seconds": 120.0,
        "allow_local_inference": True,
        "recovery_policy_version": "legacy",
        "parser_policy_version": "legacy",
        "max_truncation_recoveries": 0,
        "max_no_tool_recoveries": 0,
        "max_invalid_arg_recoveries": 0,
    }
    opts.update(kwargs)
    return OllamaAgentConfig(**opts)


def rehash_bundle(bundle_dir: Path) -> None:
    """Helper to recompute checksums.sha256 for a test bundle after deliberate file edits."""
    m_hash = compute_file_sha256(bundle_dir / MANIFEST_FILENAME)
    meth_hash = compute_file_sha256(bundle_dir / METHODOLOGY_FILENAME)
    r_hash = compute_file_sha256(bundle_dir / RUNS_FILENAME)
    s_hash = compute_file_sha256(bundle_dir / SUMMARY_FILENAME)
    chk_lines = [
        f"{m_hash}  {MANIFEST_FILENAME}",
        f"{meth_hash}  {METHODOLOGY_FILENAME}",
        f"{r_hash}  {RUNS_FILENAME}",
        f"{s_hash}  {SUMMARY_FILENAME}",
    ]
    (bundle_dir / CHECKSUMS_FILENAME).write_text("\n".join(chk_lines) + "\n", encoding="utf-8")


class FrozenProtocolSpecificationTests(unittest.TestCase):
    def test_frozen_protocol_determinism_and_hashing(self) -> None:
        """Identical inputs produce identical protocol hashes; any alteration alters the hash."""
        p1 = create_stage7_pilot_protocol()
        p2 = create_stage7_pilot_protocol()
        self.assertEqual(p1.protocol_hash, p2.protocol_hash)
        self.assertEqual(len(p1.protocol_hash), 64)

        # Altering max_turns alters hash
        p_turns = create_stage7_pilot_protocol(max_turns=7)
        self.assertNotEqual(p1.protocol_hash, p_turns.protocol_hash)

        # Altering timeout alters hash
        p_timeout = create_stage7_pilot_protocol(timeout_seconds=90.0)
        self.assertNotEqual(p1.protocol_hash, p_timeout.protocol_hash)

        # Altering task alters hash
        p_tinydb = create_stage7_pilot_protocol(task=TASK_TINYDB_STORAGE_READONLY_WRITE)
        self.assertNotEqual(p1.protocol_hash, p_tinydb.protocol_hash)

        # Altering repetition count alters hash
        p_rep2 = create_stage7_pilot_protocol(repetitions=2)
        self.assertNotEqual(p1.protocol_hash, p_rep2.protocol_hash)

    def test_frozen_protocol_save_load_and_tamper_detection(self) -> None:
        """Protocol save and load round-trips cleanly and fails closed if tampered."""
        proto = create_stage7_pilot_protocol()
        with tempfile.TemporaryDirectory() as td:
            fpath = Path(td) / "protocol.json"
            proto.save(fpath)

            loaded = ExperimentProtocol.load(fpath)
            self.assertEqual(loaded.protocol_id, proto.protocol_id)
            self.assertEqual(loaded.protocol_hash, proto.protocol_hash)
            self.assertEqual(loaded.execution_order, proto.execution_order)
            self.assertEqual(len(loaded.attempt_matrix), len(proto.attempt_matrix))

            # Deliberate tampering with budget
            data = json.loads(fpath.read_text(encoding="utf-8"))
            data["budgets"]["max_total_turns"] = 999
            fpath.write_text(json.dumps(data, indent=2), encoding="utf-8")

            with self.assertRaises(ValueError) as ctx:
                ExperimentProtocol.load(fpath)
            self.assertIn("Protocol hash mismatch", str(ctx.exception))

    def test_validate_runtime_config(self) -> None:
        """Pre-flight configuration validation catches any mismatch with frozen parameters."""
        proto = create_stage7_pilot_protocol()
        matching_cfg = OllamaAgentConfig(
            model="qwen3:4b",
            endpoint="http://127.0.0.1:11434",
            max_turns=6,
            timeout_seconds=120.0,
            allow_local_inference=True,
            temperature=0.0,
            max_tokens=4096,
            think=False,
        )
        self.assertEqual(proto.validate_runtime_config(matching_cfg), [])

        # Mismatched model
        bad_model_cfg = OllamaAgentConfig(
            model="qwen3:8b",
            max_turns=6,
            timeout_seconds=120.0,
            allow_local_inference=True,
        )
        errs = proto.validate_runtime_config(bad_model_cfg)
        self.assertTrue(any("configuration.model" in e for e in errs))

        # Mismatched max_turns
        bad_turns_cfg = OllamaAgentConfig(
            model="qwen3:4b",
            max_turns=8,
            timeout_seconds=120.0,
            allow_local_inference=True,
        )
        errs = proto.validate_runtime_config(bad_turns_cfg)
        self.assertTrue(any("configuration.max_turns" in e for e in errs))

        # Mismatched allow_local_inference
        bad_inf_cfg = OllamaAgentConfig(
            model="qwen3:4b",
            max_turns=6,
            timeout_seconds=120.0,
            allow_local_inference=False,
        )
        errs = proto.validate_runtime_config(bad_inf_cfg)
        self.assertTrue(any("configuration.allow_local_inference" in e for e in errs))

    def test_validate_test_integrity_detects_hash_tampering(self) -> None:
        """Ground-truth test hashes on disk pass validation, while tampered hashes are rejected."""
        proto = create_stage7_pilot_protocol()
        # Pristine disk sources must pass with zero violations
        violations = proto.validate_test_integrity()
        self.assertEqual(violations, [])

        # Tampered task test spec hash
        tampered_task = FrozenTaskSpec(
            task_id="rsa-int2bytes-fill-size",
            repo_name="python-rsa",
            repo_commit="42b0e14ffbeeb9d99d1037e6440a2cc61780e4ea",
            target_file="rsa/transform.py",
            test_command=("python3", "-m", "unittest", "tests.test_transform"),
            failing_test_name="test_raises_ValueError_when_negative_fill_size",
            trusted_test_relpath="tests/test_transform.py",
            trusted_test_sha256="0000000000000000000000000000000000000000000000000000000000000000",
            allowed_source_prefixes=("rsa",),
        )
        proto_tampered = build_experiment_protocol(
            protocol_id="proto-tampered",
            tasks=[TASK_INT2BYTES],
        )
        object.__setattr__(proto_tampered, "tasks", (tampered_task,))
        violations = proto_tampered.validate_test_integrity()
        self.assertTrue(len(violations) > 0)
        self.assertIn("test file hash mismatch", violations[0])


class ProtocolRunnerAndBudgetTests(unittest.TestCase):
    def test_runner_executes_protocol_strictly_in_order(self) -> None:
        """Protocol execution strictly follows frozen execution_order across alternating repetitions."""
        executed_order: list[tuple[str, str, int]] = []

        def mock_agent_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "Done"},
                    "prompt_eval_count": 50,
                    "prompt_eval_cached_count": 10,
                    "eval_count": 15,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_agent_responder))
        config = make_legacy_config()
        runner = BenchmarkRunner(config, http_client=client)

        orig_run_arm = runner.run_arm

        def spied_run_arm(condition: str, tasks=None, repetition=1, split="holdout", **kwargs):
            for t in (tasks or ()):
                executed_order.append((t.task_id, condition, repetition))
            return orig_run_arm(condition, tasks=tasks, repetition=repetition, split=split, **kwargs)

        runner.run_arm = spied_run_arm  # type: ignore[method-assign]

        proto = create_stage7_pilot_protocol(repetitions=2)
        report = runner.run_protocol(proto)

        expected_order = [
            ("rsa-int2bytes-fill-size", "baseline", 1),
            ("rsa-int2bytes-fill-size", "static", 1),
            ("rsa-int2bytes-fill-size", "static", 2),
            ("rsa-int2bytes-fill-size", "baseline", 2),
        ]
        self.assertEqual(executed_order, expected_order)
        self.assertEqual(len(report.runs), 4)
        self.assertEqual(report.protocol_hash, proto.protocol_hash)
        client.close()

    def test_runner_enforces_turn_budget_ceiling(self) -> None:
        """Runner halts closed when cumulative turns reach protocol budget ceiling."""

        def multi_turn_responder(request: httpx2.Request) -> httpx2.Response:
            # Calls list_files each turn to consume turns
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {"name": "list_files", "arguments": {"directory": "."}},
                            }
                        ],
                    },
                    "prompt_eval_count": 20,
                    "eval_count": 5,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(multi_turn_responder))
        config = make_legacy_config()
        runner = BenchmarkRunner(config, http_client=client)

        proto = build_experiment_protocol(
            protocol_id="proto-low-turn-budget",
            tasks=[TASK_INT2BYTES],
            conditions=("baseline", "static"),
            repetitions=1,
            max_turns=6,
            timeout_seconds=120.0,
        )
        # Manually clamp total turn budget to 3 turns (each attempt runs up to 6)
        budgets_clamped = dict(proto.budgets)
        budgets_clamped["max_total_turns"] = 3
        object.__setattr__(proto, "budgets", budgets_clamped)

        report = runner.run_protocol(proto)
        self.assertEqual(len(report.runs), 2)
        # First attempt ran up to the clamped turn budget (3 turns)
        self.assertEqual(report.runs[0]["turns"], 3)
        # Second attempt was aborted due to turn budget exhaustion with full failure accounting
        self.assertEqual(report.runs[1]["turns"], 0)
        self.assertFalse(report.runs[1]["success"])
        self.assertEqual(report.runs[1]["failure_reason"], "turn_budget_exceeded")
        self.assertEqual(report.runs[1]["attempt_id"], "run-static-rsa-int2bytes-fill-size-1")
        client.close()

    def test_savings_refused_when_artifact_is_never_accessed(self) -> None:
        """When treatment passes tests but never reads CATALOG.md, savings claims are strictly refused."""

        def non_accessing_responder(request: httpx2.Request) -> httpx2.Response:
            # Directly applies fix without reading CATALOG.md or NAVIGATION.md
            body = json.loads(request.read().decode("utf-8"))
            msgs = body.get("messages", [])
            last_role = msgs[-1].get("role") if msgs else ""
            if last_role == "tool":
                # Summarize completion
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Fix applied successfully."},
                        "prompt_eval_count": 50,
                        "eval_count": 10,
                    },
                )
            # Turn 1: call apply_patch directly
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-patch",
                                "function": {
                                    "name": "apply_patch",
                                    "arguments": {
                                        "path": "rsa/transform.py",
                                        "target": "    if fill_size < 0:\n        return b''",
                                        "replacement": "    if fill_size < 0:\n        raise ValueError('Negative fill_size')",
                                    },
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 80,
                    "eval_count": 20,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(non_accessing_responder))
        config = make_legacy_config()
        runner = BenchmarkRunner(config, http_client=client)
        proto = create_stage7_pilot_protocol()
        report = runner.run_protocol(proto)

        delta = report.tokenpilot_delta_vs_baseline
        static_summary = report.conditions["static"]

        self.assertEqual(static_summary.navigation_artifacts_accessed, 0)
        self.assertFalse(delta["savings_eligible"])
        self.assertFalse(delta["positive_net_savings"])
        self.assertTrue(
            any("Optimization artifact was not accessed by the agent" in r for r in delta["savings_ineligible_reasons"])
        )
        client.close()

    def test_savings_refused_when_treatment_fails_tests(self) -> None:
        """When treatment fails tests (0 passes), savings are strictly ineligible."""

        def failing_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "Unable to fix bug."},
                    "prompt_eval_count": 30,
                    "eval_count": 8,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(failing_responder))
        config = make_legacy_config()
        runner = BenchmarkRunner(config, http_client=client)
        proto = create_stage7_pilot_protocol()
        report = runner.run_protocol(proto)

        delta = report.tokenpilot_delta_vs_baseline
        self.assertFalse(delta.get("savings_eligible", False))
        self.assertFalse(delta.get("positive_net_savings", False))
        self.assertTrue(
            any("Zero tasks passed" in r for r in delta.get("savings_ineligible_reasons", []))
        )
        client.close()

    def test_savings_refused_when_zero_token_reduction(self) -> None:
        """When treatment uses equal or more tokens than baseline, savings are strictly ineligible."""

        def high_token_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "Fix applied."},
                    "prompt_eval_count": 200,
                    "eval_count": 100,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(high_token_responder))
        config = make_legacy_config()
        runner = BenchmarkRunner(config, http_client=client)
        proto = create_stage7_pilot_protocol()
        report = runner.run_protocol(proto)

        delta = report.tokenpilot_delta_vs_baseline
        self.assertFalse(delta.get("savings_eligible", False))
        self.assertFalse(delta.get("positive_net_savings", False))
        client.close()


class ProtocolEvidenceBundleVerificationTests(unittest.TestCase):
    def test_protocol_evidence_bundle_export_and_offline_verification(self) -> None:
        """Protocol-governed benchmark exports a verifier-valid evidence bundle with commitment audit."""
        call_count = 0

        def faithful_agent_responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            call_count += 1
            body = json.loads(request.read().decode("utf-8"))
            msgs = body.get("messages", [])
            last_msg = msgs[-1] if msgs else {}

            if last_msg.get("role") == "tool":
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {"role": "assistant", "content": "Done."},
                        "prompt_eval_count": 60,
                        "prompt_eval_cached_count": 15,
                        "eval_count": 10,
                    },
                )

            # Turn 1: read CATALOG.md in static arm or read_file in baseline
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-read",
                                "function": {
                                    "name": "read_file",
                                    "arguments": {"path": "CATALOG.md"},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 70,
                    "prompt_eval_cached_count": 10,
                    "eval_count": 15,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(faithful_agent_responder))
        config = make_legacy_config()
        runner = BenchmarkRunner(config, http_client=client)
        proto = create_stage7_pilot_protocol()
        report = runner.run_protocol(proto)

        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "stage7_pilot_bundle"
            export_evidence_bundle(report, bundle_dir, config=config)

            # Check files created
            for req_file in (MANIFEST_FILENAME, SUMMARY_FILENAME, RUNS_FILENAME, METHODOLOGY_FILENAME, CHECKSUMS_FILENAME):
                self.assertTrue((bundle_dir / req_file).is_file())

            # Verify manifest contains protocol commitments
            manifest = json.loads((bundle_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertIn("protocol", manifest)
            self.assertIn("preregistration_commitment_sha256", manifest)
            self.assertEqual(manifest["protocol"]["protocol_hash"], proto.protocol_hash)
            self.assertEqual(manifest["preregistration_commitment_sha256"], proto.protocol_hash)

            # Independent offline verification
            result = verify_evidence_bundle(bundle_dir)
            self.assertTrue(result.valid, f"Verification failed with errors: {result.errors}")
            self.assertEqual(len(result.errors), 0)
            self.assertEqual(result.summary.get("protocol_id"), proto.protocol_id)
            self.assertEqual(result.summary.get("protocol_hash"), proto.protocol_hash)

        client.close()

    def test_verifier_catches_tampered_protocol_hash(self) -> None:
        """Offline verifier fails closed when manifest protocol definition does not match hash."""
        # Use existing valid bundle test setup
        proto = create_stage7_pilot_protocol()
        config = make_legacy_config()

        # Minimal mock report with protocol
        def dummy_resp(req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, request=req, json={"model": "qwen3:4b", "message": {"content": "ok"}})

        client = httpx2.Client(transport=httpx2.MockTransport(dummy_resp))
        runner = BenchmarkRunner(config, http_client=client)
        report = runner.run_protocol(proto)

        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir, config=config)

            # Tamper with protocol in manifest (change max_total_tokens budget)
            manifest = json.loads((bundle_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
            manifest["protocol"]["budgets"]["max_total_tokens"] = 999999
            (bundle_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            rehash_bundle(bundle_dir)
            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertTrue(any("Protocol hash mismatch" in e for e in result.errors))
        client.close()

    def test_verifier_catches_omitted_attempt_from_protocol_matrix(self) -> None:
        """Offline verifier fails closed if an attempt declared in the attempt matrix is missing."""
        proto = create_stage7_pilot_protocol()
        config = make_legacy_config()

        def dummy_resp(req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, request=req, json={"model": "qwen3:4b", "message": {"content": "ok"}})

        client = httpx2.Client(transport=httpx2.MockTransport(dummy_resp))
        runner = BenchmarkRunner(config, http_client=client)
        report = runner.run_protocol(proto)

        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir, config=config)

            # Delete the second run from runs.jsonl
            runs_path = bundle_dir / RUNS_FILENAME
            lines = runs_path.read_text(encoding="utf-8").splitlines()
            runs_path.write_text(lines[0] + "\n", encoding="utf-8")

            rehash_bundle(bundle_dir)
            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertTrue(any("Missing expected attempts from frozen attempt matrix" in e for e in result.errors))
        client.close()

    def test_verifier_catches_unauthorized_cloud_billing_for_local_inference(self) -> None:
        """Verifier strictly rejects non-zero external API billing claims on local inference runs."""
        proto = create_stage7_pilot_protocol()
        config = make_legacy_config()

        def dummy_resp(req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, request=req, json={"model": "qwen3:4b", "message": {"content": "ok"}})

        client = httpx2.Client(transport=httpx2.MockTransport(dummy_resp))
        runner = BenchmarkRunner(config, http_client=client)
        report = runner.run_protocol(proto)

        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir, config=config)

            # Manually inject cloud billing claim into summary.json
            summary = json.loads((bundle_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
            summary["conditions"]["static"]["external_api_billing_usd"] = "5.00"
            (bundle_dir / SUMMARY_FILENAME).write_text(json.dumps(summary, indent=2), encoding="utf-8")

            rehash_bundle(bundle_dir)
            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertTrue(
                any("forbid_cloud_billing_claims failed" in e or "False billing claim" in e for e in result.errors)
            )
        client.close()

    def test_verifier_catches_savings_claim_without_artifact_access(self) -> None:
        """Verifier strictly rejects bundles where savings are claimed without reading the optimization artifact."""
        proto = create_stage7_pilot_protocol()
        config = make_legacy_config()

        def dummy_resp(req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, request=req, json={"model": "qwen3:4b", "message": {"content": "ok"}})

        client = httpx2.Client(transport=httpx2.MockTransport(dummy_resp))
        runner = BenchmarkRunner(config, http_client=client)
        report = runner.run_protocol(proto)

        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir, config=config)

            # Manually inject savings_eligible = True when navigation_artifacts_accessed == 0
            summary = json.loads((bundle_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
            summary["tokenpilot_delta_vs_baseline"]["savings_eligible"] = True
            (bundle_dir / SUMMARY_FILENAME).write_text(json.dumps(summary, indent=2), encoding="utf-8")

            rehash_bundle(bundle_dir)
            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertTrue(
                any("require_artifact_access_for_advantage failed" in e for e in result.errors)
            )
        client.close()

    def test_historical_tinydb_bundle_passes_with_reconstructed_provenance_warning(self) -> None:
        """Issue #10 regression: tinydb_bounded_run passes verification and warns on reconstructed_posthoc."""
        bundle_path = Path("benchmarks/evidence/tinydb_bounded_run")
        self.assertTrue(bundle_path.is_dir(), f"Historical bundle directory missing at: {bundle_path}")

        result = verify_evidence_bundle(bundle_path)
        self.assertTrue(result.valid, f"Verification failed with errors: {result.errors}")
        self.assertEqual(len(result.errors), 0)

        # Check configuration provenance
        self.assertEqual(result.summary.get("configuration_provenance"), "reconstructed_posthoc")

        # Check explicit audit warning
        self.assertTrue(
            any("reconstructed post-hoc" in w for w in result.warnings),
            f"Expected warning for reconstructed post-hoc provenance not found in: {result.warnings}",
        )

        # Check methodology.md references TinyDB upstream
        methodology_text = (bundle_path / METHODOLOGY_FILENAME).read_text(encoding="utf-8")
        self.assertIn("tinydb upstream commit `429b27a513f0`", methodology_text)
        self.assertNotIn("Python-RSA upstream commit", methodology_text)


class CliAuthorizationAndOptInTests(unittest.TestCase):
    def test_cli_omitted_allow_local_inference_makes_zero_network_calls(self) -> None:
        """Benchmark invocation without explicit --allow-local-inference flag fails closed with PermissionError."""
        # 1. Preset path
        with patch("httpx2.Client", side_effect=AssertionError("Network call attempted")):
            with self.assertRaises(PermissionError) as ctx:
                main(["benchmark", "--protocol-preset", "stage7-pilot"])
            self.assertIn("allow-local-inference", str(ctx.exception))

        # 2. File path
        pilot_json = Path("benchmarks/protocols/stage7_pilot.json")
        with patch("httpx2.Client", side_effect=AssertionError("Network call attempted")):
            with self.assertRaises(PermissionError) as ctx:
                main(["benchmark", "--protocol", str(pilot_json)])
            self.assertIn("allow-local-inference", str(ctx.exception))

        # 3. Standard non-protocol path
        with patch("httpx2.Client", side_effect=AssertionError("Network call attempted")):
            with self.assertRaises(PermissionError) as ctx:
                main(["benchmark", "--task", "rsa-int2bytes-fill-size"])
            self.assertIn("allow-local-inference", str(ctx.exception))

    def test_cli_preset_rejects_conflicting_cli_parameters_without_network_calls(self) -> None:
        """Invoking --protocol-preset stage7-pilot with conflicting CLI overrides fails closed without network calls."""
        conflicting_invocations = [
            ["benchmark", "--protocol-preset", "stage7-pilot", "--repetitions", "2", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-pilot", "--max-turns", "4", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-pilot", "--timeout", "60", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-pilot", "--task", "tinydb-storage-readonly-write", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-pilot", "--condition", "baseline", "--allow-local-inference"],
        ]

        for args in conflicting_invocations:
            with patch("httpx2.Client", side_effect=AssertionError("Network call attempted")):
                with self.assertRaises(ValueError) as ctx:
                    main(args)
                self.assertIn("Conflicting options for --protocol-preset stage7-pilot", str(ctx.exception))


class IntraAttemptBudgetAndTaskIntegrityTests(unittest.TestCase):
    def test_token_reservation_caps_request_and_stops_before_next_turn(self) -> None:
        calls = []

        def respond(req: httpx2.Request) -> httpx2.Response:
            calls.append(json.loads(req.read()))
            return httpx2.Response(200, request=req, json={
                "message": {"content": "", "tool_calls": [{
                    "function": {"name": "read_file", "arguments": {"path": "rsa/transform.py"}},
                }]},
                "prompt_eval_count": 4000,
                "eval_count": 100,
            })

        config = OllamaAgentConfig(max_turns=5, allow_local_inference=True)
        with httpx2.Client(transport=httpx2.MockTransport(respond)) as client:
            agent = OllamaTargetAgent(config, http_client=client)
            with tempfile.TemporaryDirectory() as td:
                workspace = Path(td)
                shutil.copytree(TASK_INT2BYTES.repo_source, workspace, dirs_exist_ok=True)
                run = agent.run_task(
                    task_id=TASK_INT2BYTES.task_id,
                    issue_description=TASK_INT2BYTES.description,
                    test_command=TASK_INT2BYTES.test_command,
                    workspace=workspace,
                    max_tokens_budget=4200,
                    max_context_tokens_per_turn=4096,
                )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["options"]["num_ctx"], 4096)
        self.assertEqual(calls[0]["options"]["num_predict"], 104)
        self.assertEqual(run.input_tokens + run.output_tokens, 4100)
        self.assertEqual(run.failure_reason, "token_budget_exceeded")

    def test_context_reservation_refuses_malformed_provider_telemetry(self) -> None:
        for payload, count in (
            ([], 0),
            ({"prompt_eval_count": True, "eval_count": 2}, 2),
            ({"prompt_eval_count": 1000, "eval_count": 30, "message": []}, 1030),
            ({"prompt_eval_count": 4000, "eval_count": 200}, 4200),
        ):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as td:
                workspace = Path(td)
                shutil.copytree(TASK_INT2BYTES.repo_source, workspace, dirs_exist_ok=True)
                transport = httpx2.MockTransport(
                    lambda req, payload=payload: httpx2.Response(200, request=req, json=payload)
                )
                config = OllamaAgentConfig(max_turns=5, allow_local_inference=True)
                with httpx2.Client(transport=transport) as client:
                    agent = OllamaTargetAgent(config, http_client=client)
                    run = agent.run_task(
                        task_id=TASK_INT2BYTES.task_id,
                        issue_description=TASK_INT2BYTES.description,
                        test_command=TASK_INT2BYTES.test_command,
                        workspace=workspace,
                        max_tokens_budget=4200,
                        max_context_tokens_per_turn=4096,
                    )
                self.assertEqual(run.turns, 1)
                self.assertFalse(run.telemetry_complete)
                self.assertEqual(run.failure_reason, "token_budget_unverified")
                self.assertEqual(run.input_tokens + run.output_tokens, count)

    def test_intra_attempt_token_budget_crossing_halts_immediately(self) -> None:
        """When token consumption inside an attempt breaches the token budget, the agent halts before next tool/turn."""
        call_count = 0

        def token_overflow_responder(req: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            call_count += 1
            return httpx2.Response(
                200,
                request=req,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {"name": "read_file", "arguments": {"path": "rsa/transform.py"}},
                            }
                        ],
                    },
                    "prompt_eval_count": 500,
                    "eval_count": 100,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(token_overflow_responder))
        config = OllamaAgentConfig(max_turns=6, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            shutil.copytree(TASK_INT2BYTES.repo_source, ws, dirs_exist_ok=True)
            # Budget set to 400 tokens; responder returns 600 total tokens on turn 1
            run = agent.run_task(
                task_id=TASK_INT2BYTES.task_id,
                issue_description=TASK_INT2BYTES.description,
                test_command=TASK_INT2BYTES.test_command,
                workspace=ws,
                max_tokens_budget=400,
            )
            # Must halt immediately
            self.assertFalse(run.success)
            self.assertEqual(run.failure_reason, "token_budget_exceeded")
            self.assertEqual(run.turns, 1)
            # Proves it halted before tool execution
            self.assertEqual(run.tool_calls, 0)
            self.assertEqual(call_count, 1)
            self.assertEqual(run.turn_diagnostics[0].stop_reason, "token_budget_exceeded")
        client.close()

    def test_intra_attempt_deadline_and_per_request_timeout_enforcement(self) -> None:
        """When deadline expires or per-request timeout expires, attempt halts cleanly with explicit failure reason."""
        def slow_responder(req: httpx2.Request) -> httpx2.Response:
            raise httpx2.TimeoutException("HTTP socket timeout expired")

        client = httpx2.Client(transport=httpx2.MockTransport(slow_responder))
        config = OllamaAgentConfig(max_turns=6, timeout_seconds=120.0, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            shutil.copytree(TASK_INT2BYTES.repo_source, ws, dirs_exist_ok=True)
            run = agent.run_task(
                task_id=TASK_INT2BYTES.task_id,
                issue_description=TASK_INT2BYTES.description,
                test_command=TASK_INT2BYTES.test_command,
                workspace=ws,
                deadline=0.001,  # Expired deadline
            )
            self.assertFalse(run.success)
            self.assertEqual(run.failure_reason, "deadline_exceeded")
            self.assertEqual(run.turns, 0)
        client.close()

    def test_verifier_catches_token_budget_overflow_in_evidence_bundle(self) -> None:
        """Verifier strictly rejects bundles where cumulative tokens exceed max_total_tokens budget."""
        proto = create_stage7_pilot_protocol()
        config = make_legacy_config()

        def dummy_resp(req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, request=req, json={"model": "qwen3:4b", "message": {"content": "ok"}, "prompt_eval_count": 50, "eval_count": 20})

        client = httpx2.Client(transport=httpx2.MockTransport(dummy_resp))
        runner = BenchmarkRunner(config, http_client=client)
        report = runner.run_protocol(proto)

        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "bundle"
            export_evidence_bundle(report, bundle_dir, config=config)

            # Deliberately clamp max_total_tokens to less than actual tokens used
            manifest = json.loads((bundle_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
            manifest["protocol"]["budgets"]["max_total_tokens"] = 10
            tampered_proto = ExperimentProtocol.from_dict(manifest["protocol"])
            new_hash = tampered_proto.compute_protocol_hash()
            manifest["protocol"]["protocol_hash"] = new_hash
            manifest["preregistration_commitment_sha256"] = new_hash
            (bundle_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            rehash_bundle(bundle_dir)
            result = verify_evidence_bundle(bundle_dir)
            self.assertFalse(result.valid)
            self.assertTrue(
                any("Protocol budget exceeded: total tokens" in e for e in result.errors),
                f"Expected budget exceeded error in: {result.errors}",
            )
        client.close()

    def test_frozen_task_conditions_integrity_checks(self) -> None:
        """Runner strictly verifies executed task matches frozen spec (command, description, allowlist)."""
        proto = create_stage7_pilot_protocol()
        config = make_legacy_config()
        dummy_client = httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, request=r, json={"model": "qwen3:4b", "message": {"content": "ok"}})))

        # 1. Modified description / prompt hash
        altered_task = CodingTask(
            task_id=TASK_INT2BYTES.task_id,
            title=TASK_INT2BYTES.title,
            description="Altered description that changes the prompt content.",
            target_file=TASK_INT2BYTES.target_file,
            test_command=TASK_INT2BYTES.test_command,
            failing_test_name=TASK_INT2BYTES.failing_test_name,
            repo_name=TASK_INT2BYTES.repo_name,
            repo_commit=TASK_INT2BYTES.repo_commit,
            allowed_source_prefixes=TASK_INT2BYTES.allowed_source_prefixes,
            repo_source=TASK_INT2BYTES.repo_source,
        )
        violations = proto.validate_task_spec(altered_task)
        self.assertTrue(any("description SHA-256 hash mismatch" in v for v in violations))

        # 2. Modified test command
        altered_cmd_task = CodingTask(
            task_id=TASK_INT2BYTES.task_id,
            title=TASK_INT2BYTES.title,
            description=TASK_INT2BYTES.description,
            target_file=TASK_INT2BYTES.target_file,
            test_command=("pytest", "tests/"),
            failing_test_name=TASK_INT2BYTES.failing_test_name,
            repo_name=TASK_INT2BYTES.repo_name,
            repo_commit=TASK_INT2BYTES.repo_commit,
            allowed_source_prefixes=TASK_INT2BYTES.allowed_source_prefixes,
            repo_source=TASK_INT2BYTES.repo_source,
        )
        violations = proto.validate_task_spec(altered_cmd_task)
        self.assertTrue(any("test_command mismatch" in v for v in violations))

        # 3. Modified allowed_source_prefixes
        altered_pfx_task = CodingTask(
            task_id=TASK_INT2BYTES.task_id,
            title=TASK_INT2BYTES.title,
            description=TASK_INT2BYTES.description,
            target_file=TASK_INT2BYTES.target_file,
            test_command=TASK_INT2BYTES.test_command,
            failing_test_name=TASK_INT2BYTES.failing_test_name,
            repo_name=TASK_INT2BYTES.repo_name,
            repo_commit=TASK_INT2BYTES.repo_commit,
            allowed_source_prefixes=("rsa", "unauthorized_dir"),
            repo_source=TASK_INT2BYTES.repo_source,
        )
        violations = proto.validate_task_spec(altered_pfx_task)
        self.assertTrue(any("allowed_source_prefixes mismatch" in v for v in violations))

        # 4. Runner fails closed when run_protocol is called with mismatched task
        runner = BenchmarkRunner(config, http_client=dummy_client)
        with patch("tokenpilot.benchmark.runner.get_task_by_id", return_value=altered_task):
            with self.assertRaises(ValueError) as ctx:
                runner.run_protocol(proto)
            self.assertIn("Task specification integrity check failed", str(ctx.exception))
        dummy_client.close()

    def test_source_code_modification_fails_preflight(self) -> None:
        """Modifying source code under allowed_source_prefixes without modifying tests fails preflight verification."""
        proto = create_stage7_pilot_protocol()
        config = make_legacy_config()
        dummy_client = httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, request=r, json={"model": "qwen3:4b", "message": {"content": "ok"}})))

        with tempfile.TemporaryDirectory() as td:
            repo_copy = Path(td) / "python_rsa"
            shutil.copytree(TASK_INT2BYTES.repo_source, repo_copy)

            # Modify a source file under allowed_source_prefixes ('rsa/') without altering tests
            target_source_file = repo_copy / "rsa" / "transform.py"
            original_content = target_source_file.read_text(encoding="utf-8")
            target_source_file.write_text(original_content + "\n# Modified source code line\n", encoding="utf-8")

            # Tests are completely untouched:
            test_file = repo_copy / "tests" / "test_transform.py"
            self.assertTrue(test_file.is_file())

            modified_task = CodingTask(
                task_id=TASK_INT2BYTES.task_id,
                title=TASK_INT2BYTES.title,
                description=TASK_INT2BYTES.description,
                target_file=TASK_INT2BYTES.target_file,
                test_command=TASK_INT2BYTES.test_command,
                failing_test_name=TASK_INT2BYTES.failing_test_name,
                repo_name=TASK_INT2BYTES.repo_name,
                repo_commit=TASK_INT2BYTES.repo_commit,
                allowed_source_prefixes=TASK_INT2BYTES.allowed_source_prefixes,
                repo_source=repo_copy,
            )

            # 1. Direct task spec validation reports source tree hash mismatch
            violations = proto.validate_task_spec(modified_task)
            self.assertTrue(
                any("source tree hash mismatch" in v for v in violations),
                f"Expected source tree hash mismatch, got {violations}",
            )

            # 2. BenchmarkRunner.run_protocol fails closed during preflight
            runner = BenchmarkRunner(config, http_client=dummy_client, repo_source=repo_copy)
            with patch("tokenpilot.benchmark.runner.get_task_by_id", return_value=modified_task):
                with self.assertRaises(ValueError) as ctx:
                    runner.run_protocol(proto)
                self.assertIn("Task specification integrity check failed", str(ctx.exception))
                self.assertIn("source tree hash mismatch", str(ctx.exception))

        dummy_client.close()

    def test_single_task_pilot_classified_smoke_only_and_refuses_generalizable_savings(self) -> None:
        """Single-task pilot is scientifically classified as smoke_only and refuses generalizable savings."""
        proto = create_stage7_pilot_protocol()
        config = make_legacy_config()

        def passing_responder(req: httpx2.Request) -> httpx2.Response:
            body = json.loads(req.read().decode("utf-8"))
            msgs = body.get("messages", [])
            last_role = msgs[-1].get("role") if msgs else ""
            if last_role == "tool":
                return httpx2.Response(200, request=req, json={"model": "qwen3:4b", "message": {"content": "Tests pass."}, "prompt_eval_count": 20, "eval_count": 10})
            return httpx2.Response(
                200,
                request=req,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {"name": "read_file", "arguments": {"path": "CATALOG.md"}},
                            }
                        ],
                    },
                    "prompt_eval_count": 50,
                    "prompt_eval_cached_count": 10,
                    "eval_count": 15,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(passing_responder))
        runner = BenchmarkRunner(config, http_client=client)
        with self.assertRaisesRegex(ValueError, "single_task_run"):
            runner.run_comparison(protocol=proto, require_sealed_holdout=True)
        report = runner.run_protocol(proto)

        # 1. Scientific mode classification
        self.assertEqual(report.benchmark_mode, "smoke_only")
        self.assertEqual(report.splits["benchmark_mode"], "smoke_only")
        self.assertFalse(report.splits["holdout_sealed"])
        self.assertIn("single_task_run", report.splits["holdout_unsealed_reason"])

        # 2. Savings eligibility strictly false
        delta = report.tokenpilot_delta_vs_baseline
        self.assertFalse(delta["savings_eligible"])
        self.assertFalse(report.comparison_eligible)
        self.assertFalse(delta["positive_net_savings"])
        self.assertTrue(
            any("Smoke-only run or overlapping splits cannot be reported" in r for r in delta["savings_ineligible_reasons"])
        )

        # 3. Distinguish internal hash from external preregistration
        self.assertEqual(report.splits["preregistration_type"], "internal_canonical_protocol_hash")
        self.assertEqual(report.splits["preregistration_commitment_sha256"], proto.protocol_hash)

        client.close()

    def test_active_static_prompt_and_catalog_access_on_training_task(self) -> None:
        """On training task, active_static materializes CATALOG.md, injects prompt hint, and tracks catalog access."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            artifact_meta = prepare_benchmark_workspace(
                TASK_ASSERT_INT.repo_source,
                ws,
                condition="active_static",
            )
            self.assertIsNotNone(artifact_meta)
            self.assertEqual(artifact_meta["file_name"], "CATALOG.md")
            self.assertEqual(artifact_meta["source"], "deterministic_active_static_baseline")
            self.assertTrue((ws / "CATALOG.md").is_file())

            captured_user_prompt = ""

            def mock_responder(req: httpx2.Request) -> httpx2.Response:
                nonlocal captured_user_prompt
                body = json.loads(req.read().decode("utf-8"))
                for msg in body.get("messages", []):
                    if msg.get("role") == "user":
                        captured_user_prompt = msg.get("content", "")
                        break
                # Turn 1: call read_file on CATALOG.md
                msgs = body.get("messages", [])
                last_role = msgs[-1].get("role") if msgs else ""
                if last_role == "tool":
                    return httpx2.Response(
                        200,
                        request=req,
                        json={
                            "model": "qwen3:4b",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c2",
                                        "function": {"name": "run_tests", "arguments": {}},
                                    }
                                ],
                            },
                            "prompt_eval_count": 20,
                            "eval_count": 10,
                        },
                    )
                return httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {"name": "read_file", "arguments": {"path": "CATALOG.md"}},
                                }
                            ],
                        },
                        "prompt_eval_count": 50,
                        "eval_count": 15,
                    },
                )

            client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
            config = OllamaAgentConfig(max_turns=3, allow_local_inference=True)
            agent = OllamaTargetAgent(config, http_client=client)

            run = agent.run_task(
                task_id=TASK_ASSERT_INT.task_id,
                issue_description=TASK_ASSERT_INT.description,
                test_command=TASK_ASSERT_INT.test_command,
                workspace=ws,
                condition="active_static",
            )

            # 1. User prompt must include active navigation catalog notice
            self.assertIn("A repository navigation catalog is available at CATALOG.md", captured_user_prompt)
            self.assertIn("Please inspect CATALOG.md with read_file", captured_user_prompt)

            # 2. Agent catalog access is accurately recorded
            self.assertTrue(run.accessed_navigation_artifact)
            self.assertEqual(run.navigation_artifact_access_count, 1)
            self.assertEqual(run.navigation_artifact_paths, ("CATALOG.md",))
            client.close()

    def test_failed_catalog_read_does_not_count_as_access(self) -> None:
        """When read_file('CATALOG.md') returns an error, it does not count as navigation artifact access."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)  # No CATALOG.md in ws

            def fail_responder(req: httpx2.Request) -> httpx2.Response:
                msgs = json.loads(req.read().decode("utf-8")).get("messages", [])
                last_role = msgs[-1].get("role") if msgs else ""
                if last_role == "tool":
                    return httpx2.Response(200, request=req, json={"model": "qwen3:4b", "message": {"content": "done"}, "prompt_eval_count": 10, "eval_count": 5})
                return httpx2.Response(
                    200,
                    request=req,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": {"path": "CATALOG.md"}}}],
                        },
                        "prompt_eval_count": 50,
                        "eval_count": 10,
                    },
                )

            client = httpx2.Client(transport=httpx2.MockTransport(fail_responder))
            config = OllamaAgentConfig(max_turns=2, allow_local_inference=True)
            agent = OllamaTargetAgent(config, http_client=client)

            run = agent.run_task(
                task_id=TASK_ASSERT_INT.task_id,
                issue_description=TASK_ASSERT_INT.description,
                test_command=TASK_ASSERT_INT.test_command,
                workspace=ws,
                condition="baseline",
            )
            self.assertFalse(run.accessed_navigation_artifact)
            self.assertEqual(run.navigation_artifact_access_count, 0)
            self.assertEqual(run.failed_tool_calls, 1)
            client.close()

    def test_active_static_protocol_determinism_and_preflight(self) -> None:
        """Stage 7.2 active-static pilot protocol is immutable, deterministic, and passes preflight."""
        proto = create_stage7_active_static_pilot_protocol()
        self.assertEqual(proto.conditions, ("baseline", "active_static"))
        self.assertEqual(proto.target_model, "qwen3:4b")
        self.assertEqual(proto.repetitions, 1)
        self.assertEqual(proto.budgets["total_attempts"], 2)
        self.assertEqual(proto.budgets["max_total_turns"], 12)
        self.assertEqual(proto.budgets["max_total_tokens"], 50000)
        self.assertEqual(proto.budgets["max_total_wall_clock_seconds"], 240.0)

        # Preflight test integrity must pass
        violations = proto.validate_test_integrity()
        self.assertEqual(violations, [])

        # Protocol hash matches checked-in file
        active_preset = Path("benchmarks/protocols/stage7_active_static_pilot.json")
        self.assertTrue(active_preset.is_file())
        loaded_proto = ExperimentProtocol.load(active_preset)
        self.assertEqual(loaded_proto.protocol_hash, proto.protocol_hash)
        self.assertEqual(loaded_proto.protocol_hash, "dc21585cdecad6b3ec66f11e22951ed1a9eaba092313391e0a34cf2cf61a6433")

    def test_active_static_offline_evidence_verification_and_claim_enforcement(self) -> None:
        """When active_static executes, reads CATALOG.md, and exports evidence, bundle passes audit."""
        proto = create_stage7_active_static_pilot_protocol()
        config = make_legacy_config()

        def responder(req: httpx2.Request) -> httpx2.Response:
            body = json.loads(req.read().decode("utf-8"))
            msgs = body.get("messages", [])
            last_role = msgs[-1].get("role") if msgs else ""
            if last_role == "tool":
                return httpx2.Response(200, request=req, json={"model": "qwen3:4b", "message": {"content": "Tests pass."}, "prompt_eval_count": 20, "eval_count": 10})
            return httpx2.Response(
                200,
                request=req,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {"name": "read_file", "arguments": {"path": "CATALOG.md"}},
                            }
                        ],
                    },
                    "prompt_eval_count": 50,
                    "prompt_eval_cached_count": 10,
                    "eval_count": 15,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        runner = BenchmarkRunner(config, http_client=client)
        report = runner.run_protocol(proto)

        self.assertEqual(report.selected_decision, "active_static")
        self.assertIn("ACTIVE_STATIC", report.selection_rationale)
        self.assertEqual(report.benchmark_mode, "smoke_only")
        self.assertFalse(report.splits["holdout_sealed"])
        self.assertIn("exploratory_task_adaptation", report.splits["holdout_unsealed_reason"])
        self.assertFalse(report.tokenpilot_delta_vs_baseline["savings_eligible"])
        self.assertFalse(report.comparison_eligible)

        with tempfile.TemporaryDirectory() as td:
            b_dir = Path(td) / "active_static_bundle"
            export_evidence_bundle(report, b_dir, config=config)
            res = verify_evidence_bundle(b_dir)
            self.assertTrue(res.valid, f"Verification failed with: {res.errors}")
        client.close()

    def test_active_static_refuses_savings_if_catalog_not_read_even_if_tests_pass(self) -> None:
        """active_static arm is strictly ineligible for savings if it passes tests but never reads CATALOG.md."""
        proto = create_stage7_active_static_pilot_protocol()
        config = make_legacy_config()

        def responder_without_reading_catalog(req: httpx2.Request) -> httpx2.Response:
            body = json.loads(req.read().decode("utf-8"))
            msgs = body.get("messages", [])
            last_role = msgs[-1].get("role") if msgs else ""
            if last_role == "tool":
                return httpx2.Response(
                    200,
                    request=req,
                    json={"model": "qwen3:4b", "message": {"content": "Resolved."}, "prompt_eval_count": 20, "eval_count": 10},
                )
            # Directly execute run_tests without reading CATALOG.md
            return httpx2.Response(
                200,
                request=req,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "t1",
                                "function": {"name": "run_tests", "arguments": {}},
                            }
                        ],
                    },
                    "prompt_eval_count": 30,
                    "prompt_eval_cached_count": 5,
                    "eval_count": 10,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(responder_without_reading_catalog))
        runner = BenchmarkRunner(config, http_client=client)
        report = runner.run_protocol(proto)

        act_summary = report.conditions["active_static"]
        self.assertEqual(act_summary.navigation_artifacts_accessed, 0)
        self.assertEqual(act_summary.total_navigation_artifact_reads, 0)

        delta = report.tokenpilot_delta_vs_baseline
        self.assertFalse(delta["savings_eligible"])
        self.assertFalse(delta["positive_net_savings"])
        self.assertTrue(
            any("Optimization artifact was not accessed by the agent" in r for r in delta["savings_ineligible_reasons"])
        )

        # Verifier also rejects if savings_eligible is tampered
        with tempfile.TemporaryDirectory() as td:
            b_dir = Path(td) / "bundle"
            export_evidence_bundle(report, b_dir, config=config)
            s_file = b_dir / SUMMARY_FILENAME
            s_data = json.loads(s_file.read_text(encoding="utf-8"))
            s_data["tokenpilot_delta_vs_baseline"]["savings_eligible"] = True
            s_file.write_text(json.dumps(s_data, indent=2), encoding="utf-8")
            rehash_bundle(b_dir)
            res = verify_evidence_bundle(b_dir)
            self.assertFalse(res.valid)
            self.assertTrue(
                any("require_artifact_access_for_advantage failed" in e for e in res.errors)
            )
        client.close()

    def test_prompt_integrity_preflight_fails_on_rehashed_mismatch(self) -> None:
        """Preflight fails closed if user prompt template differs from canonical, even with valid protocol hash."""
        proto = create_stage7_active_static_pilot_protocol()
        # Mutate the active_static prompt template and rehash
        proto_dict = proto.to_dict()
        proto_dict["canonical_prompts"]["active_static_user_prompt_template"] = (
            "TAMPERED PROMPT: Solve task {task_id} with cheat hints."
        )
        proto_dict["protocol_hash"] = ""
        rehashed_proto = ExperimentProtocol.from_dict(proto_dict)
        self.assertEqual(rehashed_proto.protocol_hash, rehashed_proto.compute_protocol_hash())

        config = make_legacy_config()
        runner = BenchmarkRunner(config)
        with self.assertRaises(ValueError) as ctx:
            runner.run_protocol(rehashed_proto)
        self.assertIn("Prompt specification integrity check failed", str(ctx.exception))
        self.assertIn("active_static_user_prompt_template mismatch", str(ctx.exception))

    def test_catalog_materialization_overhead_measured_and_deducted_in_economics(self) -> None:
        """CATALOG.md materialization overhead is measured, included in accounting, and deducted from net savings."""
        proto = create_stage7_active_static_pilot_protocol()
        config = make_legacy_config()

        def mock_responder(req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=req,
                json={"model": "qwen3:4b", "message": {"content": "done"}, "prompt_eval_count": 25, "eval_count": 10},
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        runner = BenchmarkRunner(config, http_client=client)
        report = runner.run_protocol(proto)

        # 1. Materialized artifacts contain materialization_elapsed_ms
        self.assertIn("active_static:rsa-int2bytes-fill-size:1", report.materialized_artifacts)
        meta = report.materialized_artifacts["active_static:rsa-int2bytes-fill-size:1"]
        self.assertIn("materialization_elapsed_ms", meta)
        mat_ms = meta["materialization_elapsed_ms"]
        self.assertIsInstance(mat_ms, float)
        self.assertGreater(mat_ms, 0.0)

        # 2. Optimization overhead contains measured values
        overhead = report.optimization_overhead
        self.assertTrue(overhead["optimization_measured"])
        self.assertEqual(overhead["overhead_elapsed_ms"], round(mat_ms, 2))
        self.assertGreater(overhead["overhead_wall_clock_seconds"], 0.0)
        self.assertEqual(overhead["strategy"], "deterministic_active_static_catalog")

        # 3. Treatment economic accounting deducts overhead
        delta = report.tokenpilot_delta_vs_baseline
        overhead_compute_usd = Decimal(delta["overhead_compute_usd"])
        self.assertEqual(overhead_compute_usd, Decimal(overhead["total_overhead_compute_usd"]))

        base_compute = Decimal(delta["base_compute_usd"])
        treatment_compute = Decimal(delta["treatment_compute_usd"])
        net_compute = Decimal(delta["net_economic_savings_usd"])
        # net_economic_savings_usd == (base - treatment) - overhead
        expected_net = (base_compute - treatment_compute) - overhead_compute_usd
        self.assertEqual(net_compute, expected_net)

        # 4. Verify evidence export accepts bundle with measured materialization overhead
        with tempfile.TemporaryDirectory() as td:
            b_dir = Path(td) / "bundle"
            export_evidence_bundle(report, b_dir, config=config)
            res = verify_evidence_bundle(b_dir)
            self.assertTrue(res.valid, f"Verification failed with: {res.errors}")
        client.close()

    def test_legacy_protocol_replay_rejects_upgraded_recovery_semantics(self) -> None:
        """Prove that attempting to execute a legacy protocol with upgraded recovery semantics fails closed."""
        proto = create_stage7_pilot_protocol()
        # Default config has upgraded recovery (recovery_policy_version="stage7.3-recovery-v1", max_truncation_recoveries=1)
        upgraded_config = OllamaAgentConfig(
            model="qwen3:4b",
            max_turns=6,
            timeout_seconds=120.0,
            allow_local_inference=True,
        )
        dummy_client = httpx2.Client(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(200, request=r, json={"model": "qwen3:4b", "message": {"content": "ok"}}))
        )
        runner = BenchmarkRunner(upgraded_config, http_client=dummy_client)
        with self.assertRaises(ValueError) as ctx:
            runner.run_protocol(proto)
        self.assertIn("cannot silently adopt upgraded recovery semantics", str(ctx.exception))
        self.assertIn("recovery_policy_version='legacy'", str(ctx.exception))
        dummy_client.close()

    def test_cli_legacy_protocol_replay_requires_explicit_flag(self) -> None:
        """CLI benchmark fails closed when executing legacy protocol without --allow-legacy-replay."""
        with patch("sys.argv", ["tokenpilot", "benchmark", "--protocol-preset", "stage7-pilot", "--allow-local-inference"]):
            with self.assertRaises(RuntimeError) as ctx:
                main()
            self.assertIn("lacks explicit recovery policy versions", str(ctx.exception))
            self.assertIn("--allow-legacy-replay", str(ctx.exception))

    def test_cli_legacy_protocol_replay_with_flag_succeeds_dry_run(self) -> None:
        """CLI benchmark with --allow-legacy-replay executes under legacy mode."""
        with patch("sys.argv", ["tokenpilot", "benchmark", "--protocol-preset", "stage7-pilot", "--allow-local-inference", "--allow-legacy-replay", "--dry-run"]):
            main()

    def test_cli_preset_stage7_active_static_pilot_conflicts_fail_closed(self) -> None:
        """Conflicting CLI options with --protocol-preset stage7-active-static-pilot fail closed without network calls."""
        conflicts = [
            ["benchmark", "--protocol-preset", "stage7-active-static-pilot", "--repetitions", "2", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-active-static-pilot", "--condition", "baseline", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-active-static-pilot", "--max-turns", "4", "--allow-local-inference"],
        ]
        for args in conflicts:
            with patch("httpx2.Client", side_effect=AssertionError("Network call attempted")):
                with self.assertRaises(ValueError) as ctx:
                    main(args)
                self.assertIn("Conflicting options for --protocol-preset stage7-active-static-pilot", str(ctx.exception))

    def test_cli_preset_stage7_reliable_pilot_conflicts_fail_closed(self) -> None:
        """Conflicting CLI options with --protocol-preset stage7-reliable-pilot fail closed without network calls."""
        conflicts = [
            ["benchmark", "--protocol-preset", "stage7-reliable-pilot", "--repetitions", "2", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-reliable-pilot", "--condition", "baseline", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-reliable-pilot", "--max-turns", "4", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-reliable-pilot", "--timeout", "60", "--allow-local-inference"],
            ["benchmark", "--protocol-preset", "stage7-reliable-pilot", "--task", "tinydb-storage-readonly-write", "--allow-local-inference"],
        ]
        for args in conflicts:
            with patch("httpx2.Client", side_effect=AssertionError("Network call attempted")):
                with self.assertRaises(ValueError) as ctx:
                    main(args)
                self.assertIn("Conflicting options for --protocol-preset stage7-reliable-pilot", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
