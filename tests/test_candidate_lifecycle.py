import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tokenpilot.optimization.candidates import CandidateRegistry
from tokenpilot.optimization.proposals import generate_candidates
from tokenpilot.optimization.trace_analysis import diagnose_traces
from tokenpilot.optimization.workspace import WorkspaceSnapshot
from tokenpilot.tools import ToolEvent


class CandidateLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        (self.root / "docs").mkdir()
        (self.root / "docs" / "guide.md").write_text(
            "# Guide\n\nUse the local interface.\n", encoding="utf-8"
        )
        self.snapshot = WorkspaceSnapshot.capture(self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_events(self):
        return [
            self.event("search-1", "search_files", "a" * 64, item_count=5),
            self.event("search-2", "search_files", "a" * 64, item_count=5),
            self.event("read-1", "read_file", "b" * 64),
            self.event("read-2", "read_file", "b" * 64),
            self.event("failed-read", "read_file", "c" * 64, success=False),
            self.event("large-read", "read_file", "d" * 64, result_bytes=6000),
            self.event("empty-search", "search_files", "g" * 64),
            self.event(
                "loop-search-1",
                "search_files",
                "e" * 64,
                item_count=1,
                task_id="task-loop",
            ),
            self.event("loop-read-1", "read_file", "f" * 64, task_id="task-loop"),
            self.event(
                "loop-search-2",
                "search_files",
                "e" * 64,
                item_count=1,
                task_id="task-loop",
            ),
            self.event("loop-read-2", "read_file", "f" * 64, task_id="task-loop"),
        ]

    @staticmethod
    def event(
        event_id,
        tool_name,
        arguments_sha256,
        *,
        item_count=0,
        result_bytes=100,
        success=True,
        task_id="task-1",
    ):
        return ToolEvent(
            event_id=event_id,
            task_id=task_id,
            turn_index=1,
            environment_id="environment-1",
            tool_name=tool_name,
            arguments_sha256=arguments_sha256,
            result_bytes=result_bytes,
            result_proxy_tokens=10,
            result_item_count=item_count,
            duration_ms=1.0,
            success=success,
            error_type=None if success else "ToolExecutionError",
        )

    def test_trace_diagnoses_are_observable_and_link_to_supporting_events(self):
        diagnoses = diagnose_traces(self.make_events())

        by_kind = {item.kind: item for item in diagnoses}
        self.assertEqual(
            set(by_kind),
            {
                "repeated_search",
                "repeated_file_read",
                "broad_search",
                "tool_failure",
                "large_tool_output",
                "navigation_loop",
                "empty_search",
            },
        )
        self.assertEqual(
            by_kind["repeated_search"].supporting_event_ids,
            ("search-1", "search-2", "loop-search-1", "loop-search-2"),
        )
        self.assertEqual(
            by_kind["repeated_file_read"].supporting_event_ids,
            ("read-1", "read-2", "loop-read-1", "loop-read-2"),
        )
        self.assertEqual(by_kind["broad_search"].supporting_event_ids, ("search-1", "search-2"))
        self.assertEqual(by_kind["tool_failure"].supporting_event_ids, ("failed-read",))
        self.assertEqual(by_kind["empty_search"].supporting_event_ids, ("empty-search",))
        self.assertEqual(
            by_kind["navigation_loop"].supporting_event_ids,
            ("loop-search-1", "loop-read-1", "loop-search-2", "loop-read-2"),
        )

    def test_deterministic_proposals_match_diagnoses_and_deduplicate_rejections(self):
        diagnoses = diagnose_traces(self.make_events())
        first = generate_candidates(self.snapshot, diagnoses)
        second = generate_candidates(self.snapshot, diagnoses)

        self.assertEqual(
            [(candidate.transform, candidate.candidate_id) for candidate in first],
            [(candidate.transform, candidate.candidate_id) for candidate in second],
        )
        self.assertEqual(
            {candidate.transform for candidate in first},
            {"metadata_catalog", "navigation_map", "json_tool_output_compaction"},
        )
        self.assertTrue(all(candidate.parent_hash == self.snapshot.content_hash for candidate in first))
        self.assertEqual(len({candidate.artifact_hash for candidate in first}), 3)

        registry = CandidateRegistry(self.snapshot.content_hash)
        candidate, created = registry.register(first[0])
        self.assertTrue(created)
        rejected = registry.update_status(candidate.candidate_id, "rejected", "no improvement")
        duplicate, created_again = registry.register(
            replace(
                second[0],
                evidence_event_ids=(*second[0].evidence_event_ids, "new-evidence"),
            )
        )
        self.assertFalse(created_again)
        self.assertEqual(duplicate.candidate_id, rejected.candidate_id)
        self.assertEqual(duplicate.status, "rejected")
        self.assertIn("new-evidence", duplicate.evidence_event_ids)
        self.assertEqual(registry.to_dict()["history"][-1]["event"], "evidence_added")

    def test_manifest_records_terminal_decisions_without_raw_telemetry(self):
        candidates = generate_candidates(
            self.snapshot,
            diagnose_traces(self.make_events()),
        )
        registry = CandidateRegistry(self.snapshot.content_hash)
        for candidate in candidates:
            registry.register(candidate)
        registry.update_status(candidates[0].candidate_id, "accepted", "quality preserved")
        registry.update_status(candidates[1].candidate_id, "invalid", "artifact rejected")
        registry.update_status(
            candidates[2].candidate_id,
            "budget_stopped",
            "local evaluation limit",
        )

        manifest_path = self.root / "manifest.json"
        registry.write_manifest(manifest_path)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(
            {candidate["status"] for candidate in payload["candidates"]},
            {"accepted", "invalid", "budget_stopped"},
        )
        serialized = json.dumps(payload)
        self.assertNotIn("confidential", serialized)
        self.assertIn("quality preserved", serialized)


if __name__ == "__main__":
    unittest.main()
