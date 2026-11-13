import json
import tempfile
import unittest
from pathlib import Path

from tokenpilot.core import Environment, build_index, demo, load_tasks, run_task

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "fixtures" / "corpus"
TASKS = ROOT / "fixtures" / "tasks.json"

class ExperimentTests(unittest.TestCase):
    def test_baseline_answers_all_tasks(self):
        env = Environment(CORPUS)
        self.assertTrue(all(run_task(t, env, 'baseline').success for t in load_tasks(TASKS)))

    def test_index_answers_all_tasks_and_reads_fewer_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / 'index.json'
            build_index(CORPUS, index_path)
            before = Environment(CORPUS)
            after = Environment(CORPUS, index_path)
            for t in load_tasks(TASKS):
                baseline = run_task(t, before, 'baseline')
                candidate = run_task(t, after, 'topic_index')
                self.assertEqual(candidate.response, baseline.response)
                self.assertLess(len(candidate.files_read), len(baseline.files_read))
                self.assertLess(candidate.input_token_proxy, baseline.input_token_proxy)

    def test_index_contains_no_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'idx.json'
            data = build_index(CORPUS, p)
            self.assertTrue(all(set(e) == {'filename', 'keywords'} for e in data['entries']))
            self.assertNotIn('10 MiB', json.dumps(data))

    def test_index_building_does_not_require_or_read_expected_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            corpus.mkdir()
            (corpus / "guide.md").write_text("topic: guide\n", encoding="utf-8")

            data = build_index(corpus, Path(tmp) / "index.json")

        self.assertEqual(data["entries"], [{"filename": "guide.md", "keywords": ["guide"]}])

    def test_metadata_scoring_and_term_postings_have_distinct_selection_behavior(self):
        with tempfile.TemporaryDirectory() as temporary:
            corpus = Path(temporary) / "corpus"
            corpus.mkdir()
            (corpus / "alpha.md").write_text(
                "topic: alpha\nanswer: alpha\n",
                encoding="utf-8",
            )
            (corpus / "beta.md").write_text(
                "topic: beta\nanswer: beta\n",
                encoding="utf-8",
            )
            metadata_index = Path(temporary) / "metadata.json"
            metadata_index.write_text(
                json.dumps(
                    {
                        "entries": [
                            {"filename": "alpha.md", "keywords": ["alpha"]},
                            {"filename": "beta.md", "keywords": ["alpha", "beta"]},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            postings_index = Path(temporary) / "postings.json"
            postings_index.write_text(
                json.dumps(
                    {
                        "strategy": "term_postings",
                        "entries": [
                            {"term": "alpha", "paths": ["alpha.md", "beta.md"]},
                            {"term": "beta", "paths": ["beta.md"]},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            metadata_selected, _ = Environment(corpus, metadata_index).select("alpha beta")
            postings_selected, _ = Environment(corpus, postings_index).select("alpha beta")

        self.assertEqual([path.name for path in metadata_selected], ["beta.md"])
        self.assertEqual([path.name for path in postings_selected], ["alpha.md", "beta.md"])

    def test_run_task_records_real_tool_events_without_changing_its_result(self):
        task = load_tasks(TASKS)[0]
        environment = Environment(CORPUS)
        telemetry = []

        baseline = run_task(task, environment, "baseline")
        traced = run_task(
            task,
            environment,
            "baseline",
            telemetry=telemetry,
            environment_id="offline-snapshot",
        )

        self.assertEqual(traced.response, baseline.response)
        self.assertEqual(traced.success, baseline.success)
        self.assertEqual(traced.files_read, baseline.files_read)
        self.assertEqual(traced.input_token_proxy, baseline.input_token_proxy)
        self.assertEqual(len(telemetry), len(traced.files_read) + 1)
        self.assertEqual(telemetry[0].tool_name, "search_files")
        self.assertTrue(all(event.tool_name == "read_file" for event in telemetry[1:]))
        self.assertTrue(all(event.task_id == task.id for event in telemetry))
        self.assertTrue(all(event.environment_id == "offline-snapshot" for event in telemetry))
        training_trace = run_task(task, environment, "training", grade=False)
        self.assertIsNone(training_trace.success)

    def test_report_does_not_fake_billed_savings(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = demo(ROOT, Path(tmp))
            self.assertTrue(report['all_tasks_pass_both'])
            self.assertIsNone(report['net_cost_savings'])
            self.assertIsNone(report['index_cost_usd'])
            self.assertEqual(report['measurement_type'], 'offline_mock_not_real_api')
            self.assertTrue((Path(tmp) / 'comparison.md').exists())

if __name__ == '__main__':
    unittest.main()
