import json
import tempfile
import unittest
from pathlib import Path

from tokenpilot.optimization.navigation import (
    build_metadata_catalog,
    build_navigation_map,
    search_metadata,
)
from tokenpilot.optimization.transforms import compact_json_tool_output
from tokenpilot.optimization.workspace import WorkspaceSnapshot


class WorkspaceSnapshotTests(unittest.TestCase):
    def test_snapshot_filters_sensitive_inputs_and_builds_deterministic_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "src").mkdir()
            (root / "tests").mkdir()
            (root / "docs" / "guide.md").write_text(
                "# Billing guide\n\nanswer: confidential answer\n", encoding="utf-8"
            )
            (root / "src" / "service.py").write_text(
                "class BillingService:\n    def retry_payment(self):\n        pass\n",
                encoding="utf-8",
            )
            (root / "src" / "settings.py").write_text(
                'API_KEY = "example-placeholder-value-not-a-secret"\n',
                encoding="utf-8",
            )
            (root / ".env").write_text("API_KEY=secret-value\n", encoding="utf-8")
            (root / "answers.md").write_text("expected answer: private\n", encoding="utf-8")
            (root / "tests" / "test_grader.py").write_text(
                "def grade(answer):\n    return answer == 'private'\n", encoding="utf-8"
            )
            (root / "image.bin").write_bytes(b"\x00\x01\x02")
            before = {
                path.relative_to(root).as_posix(): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            }

            snapshot = WorkspaceSnapshot.capture(root)
            catalog = build_metadata_catalog(snapshot)
            navigation = build_navigation_map(snapshot)
            catalog_again = build_metadata_catalog(snapshot)

            self.assertEqual(
                [item.path for item in snapshot.files],
                ["docs/guide.md", "src/service.py"],
            )
            self.assertEqual(catalog.parent_hash, snapshot.content_hash)
            self.assertEqual(catalog.artifact_hash, catalog_again.artifact_hash)
            self.assertNotEqual(catalog.artifact_hash, navigation.artifact_hash)
            self.assertEqual(navigation.parent_hash, snapshot.content_hash)
            self.assertEqual(
                search_metadata(catalog, "payment"),
                ("src/service.py",),
            )
            metadata_json = json.dumps(catalog.payload, sort_keys=True)
            self.assertIn("BillingService", metadata_json)
            self.assertIn("retry_payment", metadata_json)
            for private_value in (
                "secret-value",
                "confidential answer",
                "private",
                "API_KEY",
                "settings.py",
            ):
                self.assertNotIn(private_value, metadata_json)
            after = {
                path.relative_to(root).as_posix(): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            }
            self.assertEqual(before, after)

    def test_snapshot_rejects_symlink_without_reading_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "workspace"
            outside = Path(temporary) / "outside.md"
            root.mkdir()
            outside.write_text("topic: external\n", encoding="utf-8")
            (root / "external.md").symlink_to(outside)

            with self.assertRaises(ValueError):
                WorkspaceSnapshot.capture(root)

    def test_snapshot_enforces_file_size_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "large.md").write_text("too large", encoding="utf-8")

            with self.assertRaises(ValueError):
                WorkspaceSnapshot.capture(root, max_file_bytes=4)

    def test_snapshot_enforces_directory_scan_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "one.md").write_text("one", encoding="utf-8")
            (root / "two.md").write_text("two", encoding="utf-8")

            with self.assertRaises(ValueError):
                WorkspaceSnapshot.capture(root, max_scan_entries=1)


class ToolOutputCompactionTests(unittest.TestCase):
    def test_compaction_reduces_json_whitespace_without_changing_value(self):
        raw = '{\n  "files": [ "alpha.md", "beta.md" ],\n  "notice": ""\n}'

        compacted = compact_json_tool_output(raw)

        self.assertLess(len(compacted.encode("utf-8")), len(raw.encode("utf-8")))
        self.assertEqual(json.loads(compacted), json.loads(raw))

    def test_compaction_rejects_invalid_json(self):
        with self.assertRaises(ValueError):
            compact_json_tool_output("{invalid json")


if __name__ == "__main__":
    unittest.main()
