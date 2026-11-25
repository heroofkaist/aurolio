"""Adversarial regression tests for fail-closed preflight and execution gates.

Verifies that any failure or omission in repository status, model accessibility,
pinned digests, protocol hashes, task splits, or operator authorization fails closed.
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from tokenpilot.cli import main
from tokenpilot.evidence import get_git_metadata


class TestGitMetadataFailClosed(unittest.TestCase):
    """Verify that get_git_metadata never returns is_dirty=False on failures."""

    def test_git_status_failure_fails_closed(self) -> None:
        mock_commit = MagicMock(returncode=0, stdout="a" * 40 + "\n")
        mock_status = MagicMock(returncode=128, stdout="fatal: not a git repository\n")

        with patch("subprocess.run", side_effect=[mock_commit, mock_status]):
            meta = get_git_metadata()
            self.assertTrue(meta["is_dirty"])

    def test_git_rev_parse_failure_fails_closed(self) -> None:
        mock_commit = MagicMock(returncode=128, stdout="fatal: ambiguous argument 'HEAD'\n")
        mock_status = MagicMock(returncode=0, stdout="")

        with patch("subprocess.run", side_effect=[mock_commit, mock_status]):
            meta = get_git_metadata()
            self.assertTrue(meta["is_dirty"])
            self.assertEqual(meta["git_commit"], "unknown")

    def test_git_subprocess_exception_fails_closed(self) -> None:
        with patch("subprocess.run", side_effect=OSError("git command not found")):
            meta = get_git_metadata()
            self.assertTrue(meta["is_dirty"])
            self.assertEqual(meta["git_commit"], "unknown")

    def test_git_untracked_source_file_is_dirty(self) -> None:
        mock_commit = MagicMock(returncode=0, stdout="a" * 40 + "\n")
        mock_status = MagicMock(returncode=0, stdout="?? src/tokenpilot/untracked.py\n")

        with patch("subprocess.run", side_effect=[mock_commit, mock_status]):
            meta = get_git_metadata()
            self.assertTrue(meta["is_dirty"])

    def test_git_ignored_cache_file_is_clean(self) -> None:
        mock_commit = MagicMock(returncode=0, stdout="a" * 40 + "\n")
        mock_status = MagicMock(returncode=0, stdout="?? .ruff_cache/content\n")

        with patch("subprocess.run", side_effect=[mock_commit, mock_status]):
            meta = get_git_metadata()
            self.assertFalse(meta["is_dirty"])


class TestPreflightFailurePaths(unittest.TestCase):
    """Verify adversarial preflight paths and execution gates fail closed."""

    def _mock_model_response(self, model_name: str, digest: str) -> MagicMock:
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({
            "models": [{
                "name": model_name,
                "model": model_name,
                "digest": digest,
            }]
        }).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = None
        return mock_resp

    def test_live_frozen_cli_rejects_a_missing_resource_budget(self) -> None:
        from tokenpilot.benchmark.protocol import create_stage10d_prospective_benchmark_protocol

        protocol = create_stage10d_prospective_benchmark_protocol()
        budgets = dict(protocol.budgets)
        del budgets["max_total_tokens"]
        protocol = replace(protocol, budgets=budgets)
        protocol = replace(protocol, protocol_hash=protocol.compute_protocol_hash())
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}
        mock_resp = self._mock_model_response(
            "qwen2.5-coder:7b",
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )
        with tempfile.TemporaryDirectory() as directory:
            protocol_path = Path(directory) / "protocol.json"
            protocol_path.write_text(json.dumps(protocol.to_dict()), encoding="utf-8")
            with (
                patch("urllib.request.urlopen", return_value=mock_resp),
                patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git),
                patch(
                    "tokenpilot.benchmark.runner.BenchmarkRunner.run_protocol",
                    side_effect=AssertionError("entered benchmark execution"),
                ),
                self.assertRaisesRegex(ValueError, "positive finite resource budgets"),
            ):
                main(["benchmark", "--protocol", str(protocol_path), "--allow-local-inference"])

    def test_dirty_tree_with_require_clean_tree_fails_preflight(self) -> None:
        dirty_git = {"git_commit": "a" * 40, "is_dirty": True}
        mock_resp = self._mock_model_response("qwen2.5-coder:7b", "any-digest")

        with patch("urllib.request.urlopen", return_value=mock_resp), \
             patch("tokenpilot.evidence.get_git_metadata", return_value=dirty_git):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                main([
                    "benchmark",
                    "--preset",
                    "stage10b-development-pilot",
                    "--allow-local-inference",
                    "--require-clean-tree",
                    "--preflight-only",
                ])
            self.assertEqual(cm.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_FAILED")
            self.assertFalse(out["working_tree_clean"])

    def test_dirty_tree_on_holdout_fails_preflight(self) -> None:
        dirty_git = {"git_commit": "a" * 40, "is_dirty": True}
        mock_resp = self._mock_model_response(
            "qwen2.5-coder:7b",
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )

        with patch("urllib.request.urlopen", return_value=mock_resp), \
             patch("tokenpilot.evidence.get_git_metadata", return_value=dirty_git):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                main([
                    "benchmark",
                    "--preset",
                    "stage10b-holdout-evaluation",
                    "--allow-local-inference",
                    "--authorize-holdout-evaluation",
                    "--preflight-only",
                ])
            self.assertEqual(cm.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_FAILED")
            self.assertTrue(out["is_holdout_protocol"])
            self.assertFalse(out["tree_valid"])

    def test_unknown_head_on_holdout_fails_preflight(self) -> None:
        unknown_git = {"git_commit": "unknown", "is_dirty": False}
        mock_resp = self._mock_model_response(
            "qwen2.5-coder:7b",
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )

        with patch("urllib.request.urlopen", return_value=mock_resp), \
             patch("tokenpilot.evidence.get_git_metadata", return_value=unknown_git):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                main([
                    "benchmark",
                    "--preset",
                    "stage10b-holdout-evaluation",
                    "--allow-local-inference",
                    "--authorize-holdout-evaluation",
                    "--preflight-only",
                ])
            self.assertEqual(cm.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_FAILED")
            self.assertFalse(out["git_head_valid"])

    def test_model_inaccessible_fails_preflight_by_default(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}

        with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")), \
             patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                main([
                    "benchmark",
                    "--preset",
                    "stage10b-development-pilot",
                    "--allow-local-inference",
                    "--preflight-only",
                ])
            self.assertEqual(cm.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_FAILED")
            self.assertFalse(out["model_accessible"])

    def test_model_inaccessible_allowed_with_allow_offline_on_development(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}

        with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")), \
             patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git):
            buf = io.StringIO()
            with redirect_stdout(buf):
                main([
                    "benchmark",
                    "--preset",
                    "stage10b-development-pilot",
                    "--allow-local-inference",
                    "--allow-offline",
                    "--preflight-only",
                ])
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_PASSED")
            self.assertFalse(out["model_accessible"])
            self.assertTrue(out["allow_offline"])

    def test_allow_offline_forbidden_on_holdout(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}

        with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")), \
             patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                main([
                    "benchmark",
                    "--preset",
                    "stage10b-holdout-evaluation",
                    "--allow-local-inference",
                    "--authorize-holdout-evaluation",
                    "--allow-offline",
                    "--preflight-only",
                ])
            self.assertEqual(cm.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_FAILED")
            self.assertFalse(out["allow_offline"])
            self.assertFalse(out["model_accessible"])

    def test_model_digest_mismatch_fails_preflight(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}
        mock_resp = self._mock_model_response("qwen2.5-coder:7b", "wrong-digest-" + "0" * 51)

        with patch("urllib.request.urlopen", return_value=mock_resp), \
             patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                main([
                    "benchmark",
                    "--preset",
                    "stage10b-holdout-evaluation",
                    "--allow-local-inference",
                    "--authorize-holdout-evaluation",
                    "--preflight-only",
                ])
            self.assertEqual(cm.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_FAILED")
            self.assertTrue(out["model_accessible"])
            self.assertFalse(out["model_digest_matches"])

    def test_missing_authorization_on_holdout_fails_preflight(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}
        mock_resp = self._mock_model_response(
            "qwen2.5-coder:7b",
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )

        with patch("urllib.request.urlopen", return_value=mock_resp), \
             patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                main([
                    "benchmark",
                    "--preset",
                    "stage10b-holdout-evaluation",
                    "--allow-local-inference",
                    "--preflight-only",
                ])
            self.assertEqual(cm.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_FAILED")
            self.assertFalse(out["operator_authorized"])
            self.assertFalse(out["auth_valid"])

    def test_live_inference_fails_without_operator_authorization(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}
        mock_resp = self._mock_model_response(
            "qwen2.5-coder:7b",
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )

        with (
            patch("urllib.request.urlopen", return_value=mock_resp),
            patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git),
            self.assertRaises(PermissionError),
        ):
            main([
                "benchmark",
                "--preset",
                "stage10b-holdout-evaluation",
                "--allow-local-inference",
            ])

    def test_live_inference_fails_with_dirty_tree(self) -> None:
        dirty_git = {"git_commit": "a" * 40, "is_dirty": True}
        mock_resp = self._mock_model_response("qwen2.5-coder:7b", "any-digest")

        with (
            patch("urllib.request.urlopen", return_value=mock_resp),
            patch("tokenpilot.evidence.get_git_metadata", return_value=dirty_git),
            self.assertRaises(RuntimeError),
        ):
            main([
                "benchmark",
                "--preset",
                "stage10b-development-pilot",
                "--allow-local-inference",
                "--require-clean-tree",
            ])

    def test_live_inference_fails_when_model_down(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}

        with (
            patch("urllib.request.urlopen", side_effect=OSError("Connection refused")),
            patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git),
            self.assertRaises(RuntimeError),
        ):
            main([
                "benchmark",
                "--preset",
                "stage10b-development-pilot",
                "--allow-local-inference",
            ])


class TestSplitIsolation(unittest.TestCase):
    """Verify split isolation and contamination detection."""

    def test_split_isolation_and_contamination_detection(self) -> None:
        from tokenpilot.benchmark.tasks import (
            TASK_ASSERT_INT,
            TASK_BYTE_SIZE,
            TASK_INT2BYTES,
            TASK_TINYDB_STORAGE_READONLY_WRITE,
            validate_split_isolation,
        )

        # 1. Clean tasks with distinct splits and no holdout exposure pass
        violations = validate_split_isolation([TASK_BYTE_SIZE, TASK_TINYDB_STORAGE_READONLY_WRITE])
        self.assertEqual(violations, [])

        # 2. Duplicate task across splits is rejected
        dup_violations = validate_split_isolation([TASK_BYTE_SIZE, TASK_BYTE_SIZE])
        self.assertTrue(any("Duplicate" in v for v in dup_violations))

        # 3. TASK_INT2BYTES was historically exposed ("stage7_pilot_run", etc.); if marked holdout, must be detected as contaminated
        contaminated_violations = validate_split_isolation([TASK_INT2BYTES])
        self.assertTrue(any("contaminated" in v for v in contaminated_violations))

        # 4. TASK_ASSERT_INT is in training split; passes cleanly
        train_violations = validate_split_isolation([TASK_ASSERT_INT])
        self.assertEqual(train_violations, [])

    def test_barred_tasks_cannot_be_holdout(self) -> None:
        from tokenpilot.benchmark.tasks import validate_split_isolation

        # Any task marked holdout that is in the permanently barred list must be rejected
        spec_barred = {"task_id": "rsa-int2bytes-fill-size", "split": "holdout"}
        violations = validate_split_isolation([spec_barred])
        self.assertTrue(any("permanently barred" in v for v in violations))

    def _mock_model_response(self, model_name: str, digest: str) -> MagicMock:
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({
            "models": [{
                "name": model_name,
                "model": model_name,
                "digest": digest,
            }]
        }).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = None
        return mock_resp

    def test_cli_preflight_reports_split_violations_and_fails_closed(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}
        mock_resp = self._mock_model_response(
            "qwen2.5-coder:7b",
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )

        # Mock validate_split_isolation to return a synthetic violation
        with (
            patch("urllib.request.urlopen", return_value=mock_resp),
            patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git),
            patch("tokenpilot.cli.validate_split_isolation", return_value=["Simulated split contamination violation"]),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                main([
                    "benchmark",
                    "--preset",
                    "stage10d-prospective-benchmark",
                    "--allow-local-inference",
                    "--preflight-only",
                ])
            self.assertEqual(cm.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "PREFLIGHT_FAILED")
            self.assertFalse(out["splits_valid"])
            self.assertIn("Simulated split contamination violation", out["violations"]["split_violations"])

    def test_cli_execution_fails_on_split_isolation_violation(self) -> None:
        clean_git = {"git_commit": "a" * 40, "is_dirty": False}
        mock_resp = self._mock_model_response(
            "qwen2.5-coder:7b",
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )

        with (
            patch("urllib.request.urlopen", return_value=mock_resp),
            patch("tokenpilot.evidence.get_git_metadata", return_value=clean_git),
            patch("tokenpilot.cli.validate_split_isolation", return_value=["Simulated split contamination violation"]),
            self.assertRaises(ValueError) as cm,
        ):
            main([
                "benchmark",
                "--preset",
                "stage10d-prospective-benchmark",
                "--allow-local-inference",
            ])
        self.assertIn("Benchmark split isolation violation", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
