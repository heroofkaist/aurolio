import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenpilot.cli import main

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "optimization" / "offline.json"
LLM_CONFIG = ROOT / "config" / "optimization" / "llm-mock.json"


class OptimizationCliTests(unittest.TestCase):
    def test_optimize_writes_offline_report_without_constructing_provider_client(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "optimization.json"
            stdout = io.StringIO()
            with (
                patch(
                    "tokenpilot.cli.create_live_client",
                    side_effect=AssertionError("offline optimize must not construct a client"),
                ),
                contextlib.redirect_stdout(stdout),
            ):
                main(
                    [
                        "optimize",
                        "--config",
                        str(CONFIG),
                        "--output",
                        str(output),
                    ]
                )

            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["measurement_type"], "offline_proxy")
            self.assertFalse(report["paid_api_requests_executed"])
            self.assertIn("accepted_candidates", report)
            self.assertIn("rejected_candidates", report)
            self.assertIn("rollback_count", report)
            self.assertIn("optimization_overhead_ms", report)
            self.assertIn("Report written to:", stdout.getvalue())

    def test_mock_optimize_cli_never_constructs_or_calls_a_provider(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "mock-optimization.json"
            with (
                patch(
                    "tokenpilot.cli.create_live_client",
                    side_effect=AssertionError("mock optimization must stay offline"),
                ),
                patch(
                    "tokenpilot.optimization.researcher.AnthropicMessagesProposalProvider.generate",
                    side_effect=AssertionError("mock optimization must not call Anthropic"),
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main(
                    [
                        "optimize",
                        "--config",
                        str(LLM_CONFIG),
                        "--output",
                        str(output),
                    ]
                )

            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["researcher"]["mode"], "mock_llm")
            self.assertEqual(report["researcher"]["paid_provider_requests_executed"], 0)
            self.assertFalse(report["paid_api_requests_executed"])

    def test_optimize_dry_run_prints_separated_limits(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            main(
                [
                    "optimize",
                    "--config",
                    str(LLM_CONFIG),
                    "--dry-run",
                ]
            )

        dry_run = json.loads(stdout.getvalue())
        self.assertEqual(dry_run["max_researcher_context_bytes"], 16384)
        self.assertEqual(dry_run["max_researcher_input_tokens"], 4096)
        self.assertEqual(dry_run["max_researcher_output_tokens"], 256)
        self.assertEqual(dry_run["max_researcher_response_bytes"], 16384)
        self.assertFalse(dry_run["paid_api_requests_executed"])


if __name__ == "__main__":
    unittest.main()
