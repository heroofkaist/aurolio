import unittest
from decimal import Decimal
from pathlib import Path

from aurolio.dashboard import dashboard_data


class DashboardTests(unittest.TestCase):
    def test_verified_frozen_benchmark_keeps_undefined_baseline(self):
        repo = Path(__file__).resolve().parents[1]
        data = dashboard_data(
            [repo / "benchmarks/evidence/stage10g_sealed_readiness"], database=None,
        )
        bundle, = data["bundles"]
        self.assertEqual(bundle["origin"], "observed_local")
        self.assertFalse(bundle["comparison_eligible"])
        self.assertEqual(sum(arm["attempts"] for arm in bundle["arms"]), 42)
        baseline = next(arm for arm in bundle["arms"] if arm["id"] == "baseline")
        self.assertIsNone(baseline["cost_per_success_usd"])

    def test_invalid_bundle_is_excluded(self):
        data = dashboard_data([Path("/missing/aurolio-bundle")], database=None)
        self.assertEqual(data["bundles"], [])
        self.assertEqual(data["invalid_bundles"], 1)
        self.assertEqual(len(data["engines"]), 7)

    def test_loopback_api_reads_activity_and_rejects_external_hostname(self):
        import http.client
        import json
        import tempfile
        import threading

        from aurolio import AgentRequest, Aurolio, Measurement, Outcome
        from aurolio.dashboard import create_server

        with tempfile.TemporaryDirectory() as directory:
            runtime = Aurolio(Path(directory) / "runtime.sqlite")
            request = AgentRequest("query", "workspace", "research", "v1", "local")
            runtime.run(request, lambda req: Outcome("answer", Measurement(True, Decimal(1))))
            with create_server(0, [], runtime.path) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                client = http.client.HTTPConnection("127.0.0.1", server.server_port)
                try:
                    client.request("GET", "/api/dashboard", headers={"Host": "external.example"})
                    rejected = client.getresponse()
                    self.assertEqual(rejected.status, 403)
                    rejected.read()
                    client.request("GET", "/")
                    document = client.getresponse()
                    self.assertEqual(document.status, 200)
                    self.assertIn("frame-ancestors", document.getheader("Content-Security-Policy"))
                    self.assertIn(b"Strategy engines", document.read())
                    client.request("GET", "/api/dashboard")
                    result = client.getresponse()
                    self.assertEqual(result.status, 200)
                    run, = json.loads(result.read())["activity"]
                    self.assertEqual((run["workload"], run["cost_complete"]), ("research", 1))
                finally:
                    client.close()
                    server.shutdown()
                    thread.join()
