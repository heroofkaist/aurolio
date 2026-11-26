import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from aurolio import ContextBlock, compact_context
from tokenpilot.cli import main


class ContextCompactionTests(unittest.TestCase):
    def test_sdk_preserves_pinned_blocks_order_and_exact_text(self):
        pinned = ContextBlock("policy", pinned=True)
        duplicate = ContextBlock("policy")
        different = ContextBlock("policy ")
        blocks = iter((pinned, duplicate, ContextBlock("fact"), duplicate, different, pinned))
        self.assertEqual(
            compact_context(blocks),
            (pinned, duplicate, ContextBlock("fact"), different, pinned),
        )

    def test_cli_reads_stdin_and_keeps_stats_out_of_output(self):
        text = "кот"
        rows = [text, text, {"text": text, "pinned": True}, {"text": "rule"}]
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(rows))),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            main(["compact-context", "--stats"])
        self.assertEqual(json.loads(stdout.getvalue()), [rows[0], *rows[2:]])
        self.assertEqual(json.loads(stderr.getvalue()), {
            "input_blocks": 4, "output_blocks": 3, "removed_blocks": 1,
            "removed_text_utf8_bytes": 6,
        })

    def test_cli_file_works_and_does_not_modify_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "context.json"
            snapshot = '["repeat", {"text":"repeat"}, "different"]'
            path.write_text(snapshot, encoding="utf-8")
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                main(["compact-context", str(path)])
            self.assertEqual(json.loads(stdout.getvalue()), ["repeat", "different"])
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(path.read_text(encoding="utf-8"), snapshot)

    def test_cli_stdin_is_utf8_under_a_non_utf8_process_locale(self):
        result = subprocess.run(
            [sys.executable, "-m", "tokenpilot.cli", "compact-context", "--stats"],
            input='["кот","кот"]'.encode(),
            capture_output=True,
            env=os.environ | {"PYTHONIOENCODING": "cp1252"},
            check=True,
        )
        self.assertEqual(json.loads(result.stdout), ["кот"])
        self.assertEqual(json.loads(result.stderr)["removed_text_utf8_bytes"], 6)

    def test_cli_rejects_malformed_blocks_without_partial_output(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        data = '["private prompt", {"text":"x", "pinned": "false"}]'
        with (
            patch("sys.stdin", io.StringIO(data)),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            main(["compact-context"])
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("block 2", stderr.getvalue())
        self.assertNotIn("private prompt", stderr.getvalue())

    def test_cli_rejects_conflicting_pinned_fields(self):
        data = '[{"text":"keep me","pinned":true,"pinned":false}]'
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(data)),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            main(["compact-context"])
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("Duplicate JSON object key", stderr.getvalue())

    def test_cli_rejects_lone_surrogate_with_or_without_stats(self):
        for options in ([], ["--stats"]):
            stdout, stderr = io.StringIO(), io.StringIO()
            with self.subTest(options=options):
                with (
                    patch("sys.stdin", io.StringIO(r'["ok", "\ud800"]')),
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit),
                ):
                    main(["compact-context", *options])
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn("block 2", stderr.getvalue())
