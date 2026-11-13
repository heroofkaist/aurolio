import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenpilot.core import Environment
from tokenpilot.tools import (
    EnvironmentToolExecutor,
    ToolExecutionError,
    summarize_tool_events,
)


class ToolTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.corpus = Path(self.temp_dir.name)
        (self.corpus / "alpha.md").write_text(
            "topic: alpha\nanswer: confidential-value\n", encoding="utf-8"
        )
        (self.corpus / "beta.md").write_text(
            "topic: beta\nanswer: other-value\n", encoding="utf-8"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_opt_in_events_are_sanitized_and_derive_actual_tool_statistics(self):
        events = []
        executor = EnvironmentToolExecutor(
            Environment(self.corpus),
            telemetry=events,
            environment_id="snapshot-hash",
        )
        executor.set_context("task-42", 1)

        first_search = executor.execute("search_files", {"query": "alpha"})
        executor.execute("search_files", {"query": "alpha"})
        first_read = executor.execute("read_file", {"filename": "alpha.md"})
        executor.execute("read_file", {"filename": "alpha.md"})

        self.assertEqual(first_search["files"], ["alpha.md", "beta.md"])
        self.assertIn("confidential-value", first_read["content"])
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0].task_id, "task-42")
        self.assertEqual(events[0].turn_index, 1)
        self.assertEqual(events[0].environment_id, "snapshot-hash")
        self.assertEqual(len(events[0].arguments_sha256), 64)
        self.assertTrue(events[0].success)
        self.assertEqual(
            events[0].result_bytes,
            len(json.dumps(first_search, sort_keys=True).encode("utf-8")),
        )
        self.assertGreater(events[0].result_proxy_tokens, 0)
        serialized_events = repr(events)
        self.assertNotIn("confidential-value", serialized_events)
        self.assertNotIn("alpha.md", serialized_events)
        self.assertNotIn("alpha", serialized_events)

        summary = summarize_tool_events(events)
        self.assertEqual(summary["tool_events"], 4)
        self.assertEqual(summary["repeated_searches"], 1)
        self.assertEqual(summary["unique_file_reads"], 1)
        self.assertEqual(summary["repeated_file_reads"], 1)
        self.assertEqual(summary["files_considered"], 4)
        self.assertEqual(summary["files_read"], 2)
        self.assertGreater(summary["tool_output_bytes"], 0)
        self.assertGreater(summary["tool_output_proxy_tokens"], 0)

    def test_failed_calls_record_error_type_without_argument_values(self):
        events = []
        executor = EnvironmentToolExecutor(
            Environment(self.corpus),
            telemetry=events,
            environment_id="snapshot-hash",
        )
        executor.set_context("task-42", 2)

        with self.assertRaises(ToolExecutionError):
            executor.execute("read_file", {"filename": "secret-name.md"})

        self.assertEqual(len(events), 1)
        self.assertFalse(events[0].success)
        self.assertEqual(events[0].error_type, "ToolExecutionError")
        self.assertNotIn("secret-name.md", repr(events[0]))

    def test_unknown_tool_names_are_not_copied_into_telemetry(self):
        events = []
        executor = EnvironmentToolExecutor(
            Environment(self.corpus),
            telemetry=events,
            environment_id="snapshot-hash",
        )

        with self.assertRaises(ToolExecutionError):
            executor.execute("secret-shaped-tool-name", {})

        self.assertEqual(events[0].tool_name, "unknown_tool")
        self.assertNotIn("secret-shaped-tool-name", repr(events[0]))

    def test_empty_searches_are_counted_from_event_results(self):
        events = []
        environment = Environment(self.corpus)
        executor = EnvironmentToolExecutor(
            environment,
            telemetry=events,
            environment_id="snapshot-hash",
        )
        with patch.object(environment, "select", return_value=([], "")):
            self.assertEqual(
                executor.execute("search_files", {"query": "no match"})["files"],
                [],
            )

        summary = summarize_tool_events(events)

        self.assertEqual(summary["empty_searches"], 1)
        self.assertEqual(summary["files_considered"], 0)

    def test_telemetry_is_disabled_by_default(self):
        executor = EnvironmentToolExecutor(Environment(self.corpus))

        result = executor.execute("list_files", {})

        self.assertEqual(result["files"], ["alpha.md", "beta.md"])
        self.assertFalse(hasattr(executor, "events"))


if __name__ == "__main__":
    unittest.main()
