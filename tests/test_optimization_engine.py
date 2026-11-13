import json
import unittest
from pathlib import Path

from tokenpilot.optimization.engine import load_optimization_config, run_optimization

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "optimization" / "offline.json"


class OptimizationEngineTests(unittest.TestCase):
    def test_offline_run_selects_only_quality_preserving_validation_improvements(self):
        config = load_optimization_config(CONFIG, project_root=ROOT)
        report = run_optimization(config)

        self.assertEqual(report["measurement_type"], "offline_proxy")
        self.assertTrue(report["simulated"])
        self.assertFalse(report["paid_api_requests_executed"])
        self.assertIsNone(report["actual_provider_billing_usd"])
        self.assertIsNone(report["estimated_api_cost_usd"])
        self.assertEqual(
            set(report["training_task_ids"])
            & set(report["validation_task_ids"]),
            set(),
        )
        self.assertEqual(
            set(report["training_task_ids"])
            & set(report["holdout_task_ids"]),
            set(),
        )
        self.assertEqual(
            set(report["validation_task_ids"])
            & set(report["holdout_task_ids"]),
            set(),
        )
        self.assertGreaterEqual(len(report["candidates"]), 2)
        self.assertEqual(len(report["accepted_candidates"]), 1)
        self.assertGreaterEqual(len(report["rejected_candidates"]), 1)
        self.assertEqual(report["rollback_count"], len(report["rejected_candidates"]))
        self.assertTrue(report["validation"]["selected"]["quality_constraint_met"])
        self.assertEqual(
            report["holdout"]["evaluations"],
            1,
        )
        self.assertEqual(
            report["holdout"]["result"]["tasks"],
            len(report["holdout_task_ids"]),
        )
        self.assertGreaterEqual(report["optimization_overhead_ms"], 0)
        evidence = json.dumps(report["candidates"])
        for task_id in report["validation_task_ids"] + report["holdout_task_ids"]:
            self.assertNotIn(task_id, evidence)


if __name__ == "__main__":
    unittest.main()
