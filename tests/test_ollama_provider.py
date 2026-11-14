"""Unit and integration tests for local Ollama researcher provider."""
from __future__ import annotations

import json
import unittest
from decimal import Decimal
from pathlib import Path

import httpx2

from tokenpilot.optimization.engine import (
    load_optimization_config,
    run_optimization,
)
from tokenpilot.optimization.ollama_provider import (
    create_ollama_researcher_provider,
    is_loopback_endpoint,
    validate_local_endpoint,
)
from tokenpilot.optimization.researcher import ResearcherLimits
from tokenpilot.researcher_smoke import (
    load_researcher_smoke_config,
    run_researcher_smoke,
)

ROOT = Path(__file__).resolve().parents[1]
OLLAMA_OPT_CONFIG = ROOT / "config" / "optimization" / "ollama-qwen3-4b.json"
SMOKE_CONFIG = ROOT / "config" / "experiments" / "researcher-smoke.json"


def _sample_proposal_payload() -> dict:
    return {
        "proposals": [
            {
                "transformation": "metadata_catalog",
                "parameters": {"ranking": "filename_overlap"},
                "rationale": "Filename overlap reduces unnecessary reads.",
                "evidence_event_ids": ["E0001"],
            }
        ]
    }


class OllamaProviderTests(unittest.TestCase):
    def test_loopback_endpoint_validation(self):
        # Valid loopback endpoints
        self.assertTrue(is_loopback_endpoint("http://127.0.0.1:11434"))
        self.assertTrue(is_loopback_endpoint("http://localhost:11434"))
        self.assertTrue(is_loopback_endpoint("http://127.0.0.2:11434"))
        self.assertTrue(is_loopback_endpoint("http://[::1]:11434"))

        # Invalid schemes or hosts
        self.assertFalse(is_loopback_endpoint("https://127.0.0.1:11434"))
        self.assertFalse(is_loopback_endpoint("http://192.168.1.5:11434"))
        self.assertFalse(is_loopback_endpoint("http://10.0.0.1:11434"))
        self.assertFalse(is_loopback_endpoint("http://remote.host.internal:11434"))
        self.assertFalse(is_loopback_endpoint("ftp://localhost:11434"))
        self.assertFalse(is_loopback_endpoint("not-a-url"))

        validate_local_endpoint("http://127.0.0.1:11434")
        with self.assertRaises(ValueError):
            validate_local_endpoint("http://remote.example.com:11434")

    def test_local_inference_permission_enforcement(self):
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )
        with self.assertRaisesRegex(PermissionError, "allow_local_inference"):
            create_ollama_researcher_provider(
                limits=limits,
                allow_local_inference=False,
            )

    def test_oversized_context_rejected(self):
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=100,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
        )
        resp = provider.generate("x" * 200, max_tokens=256, max_response_bytes=16384)
        self.assertEqual(resp.failure_reason, "context_too_large")
        self.assertIsNone(resp.raw_content)

    def test_oversized_output_tokens_rejected(self):
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=256,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
        )
        with self.assertRaisesRegex(ValueError, "exceeds researcher output-token limit"):
            provider.generate("context", max_tokens=512, max_response_bytes=16384)

    def test_mock_transport_success_telemetry_and_accounting(self):
        recorded_requests: list[httpx2.Request] = []
        proposal_content = json.dumps(_sample_proposal_payload())

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            recorded_requests.append(request)
            self.assertEqual(request.method, "POST")
            self.assertTrue(str(request.url).endswith("/api/chat"))
            body = json.loads(request.content)
            self.assertEqual(body["model"], "qwen3:4b")
            self.assertFalse(body["stream"])
            self.assertFalse(body["think"])
            self.assertIn("format", body)
            self.assertEqual(body["options"]["temperature"], 0.0)
            self.assertEqual(body["options"]["num_predict"], 256)

            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": proposal_content,
                    },
                    "done": True,
                    "prompt_eval_count": 140,
                    "prompt_eval_cached_count": 40,
                    "eval_count": 65,
                    "total_duration": 1_250_000_000,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
            http_client=client,
            local_compute_usd_per_hour=Decimal("0.60"),
        )

        resp = provider.generate("test sanitized context", max_tokens=256, max_response_bytes=16384)
        self.assertIsNone(resp.failure_reason)
        self.assertEqual(resp.raw_content, proposal_content)
        self.assertEqual(resp.estimated_list_price_usd, Decimal("0.00"))
        self.assertEqual(resp.messages_requests, 1)
        self.assertEqual(resp.token_count_requests, 0)
        self.assertEqual(resp.usage_source, "provider_reported")
        self.assertIsNotNone(resp.provider_usage)
        self.assertEqual(resp.provider_usage.uncached_input_tokens, 100)
        self.assertEqual(resp.provider_usage.cache_read_tokens, 40)
        self.assertEqual(resp.provider_usage.output_tokens, 65)

        # Cost ledger has local compute recorded
        ledger = resp.cost_ledger
        opt_cat = ledger["categories"]["optimization_agent"]
        self.assertEqual(opt_cat["status"], "measured")
        self.assertAlmostEqual(opt_cat["duration_ms"], 1250.0, places=1)
        self.assertGreater(Decimal(opt_cat["estimated_usd"]), Decimal(0))
        self.assertEqual(len(recorded_requests), 1)
        client.close()

    def test_mock_transport_connection_error(self):
        def mock_error_responder(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("Connection refused")

        client = httpx2.Client(transport=httpx2.MockTransport(mock_error_responder))
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
            http_client=client,
        )

        resp = provider.generate("test context", max_tokens=256, max_response_bytes=16384)
        self.assertEqual(resp.failure_reason, "Ollama is not running at http://127.0.0.1:11434")
        self.assertIsNone(resp.raw_content)
        client.close()

    def test_mock_transport_404_model_not_found(self):
        def mock_404_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(404, request=request, json={"error": "model 'qwen3:4b' not found"})

        client = httpx2.Client(transport=httpx2.MockTransport(mock_404_responder))
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
            http_client=client,
        )

        resp = provider.generate("test context", max_tokens=256, max_response_bytes=16384)
        self.assertEqual(resp.failure_reason, "qwen3:4b is not installed. Run: ollama pull qwen3:4b")
        client.close()

    def test_mock_transport_timeout(self):
        def mock_timeout_responder(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.TimeoutException("Read timeout")

        client = httpx2.Client(transport=httpx2.MockTransport(mock_timeout_responder))
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
            http_client=client,
        )

        resp = provider.generate("test context", max_tokens=256, max_response_bytes=16384)
        self.assertEqual(resp.failure_reason, "timeout")
        client.close()

    def test_researcher_smoke_with_ollama_mock_transport(self):
        proposal_content = json.dumps(_sample_proposal_payload())

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": proposal_content,
                    },
                    "done": True,
                    "prompt_eval_count": 180,
                    "prompt_eval_cached_count": 0,
                    "eval_count": 45,
                    "total_duration": 1_100_000_000,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        smoke_config = load_researcher_smoke_config(
            SMOKE_CONFIG,
            project_root=ROOT,
            provider="ollama",
            model="qwen3:4b",
        )
        self.assertEqual(smoke_config.provider, "ollama")
        self.assertEqual(smoke_config.model, "qwen3:4b")
        self.assertEqual(smoke_config.price_card.pricing_version, "local_ollama_v1")

        # Without allow_local_inference, must raise PermissionError
        with self.assertRaisesRegex(PermissionError, "allow-local-inference"):
            run_researcher_smoke(
                smoke_config,
                allow_local_inference=False,
                http_client=client,
            )

        # With allow_local_inference=True, succeeds without confirm_paid
        report = run_researcher_smoke(
            smoke_config,
            allow_local_inference=True,
            http_client=client,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["provider"], "ollama")
        self.assertEqual(report["model"], "qwen3:4b")
        self.assertFalse(report["paid_api_requests_executed"])
        self.assertFalse(report["candidate_evaluation_launched"])
        self.assertEqual(report["candidate_count"], 1)
        self.assertEqual(report["estimated_list_price_usd"], "0.00")
        self.assertEqual(report["provider_tokens"]["uncached_input_tokens"], 180)
        self.assertEqual(report["provider_tokens"]["output_tokens"], 45)
        client.close()

    def test_run_optimization_with_ollama_mock_transport(self):
        proposal_content = json.dumps(_sample_proposal_payload())

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": proposal_content,
                    },
                    "done": True,
                    "prompt_eval_count": 200,
                    "prompt_eval_cached_count": 50,
                    "eval_count": 40,
                    "total_duration": 900_000_000,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        opt_config = load_optimization_config(OLLAMA_OPT_CONFIG, project_root=ROOT)
        self.assertEqual(opt_config.researcher_mode, "ollama")
        self.assertEqual(opt_config.researcher_model, "qwen3:4b")

        # Must fail without allow_local_inference
        with self.assertRaisesRegex(PermissionError, "allow_local_inference"):
            run_optimization(opt_config, allow_local_inference=False)

        # Injection of mock client via monkey-patch of create_ollama_researcher_provider
        import tokenpilot.optimization.ollama_provider as ollama_mod

        orig_create = ollama_mod.create_ollama_researcher_provider

        def patched_create(*args, **kwargs):
            kwargs["http_client"] = client
            return orig_create(*args, **kwargs)

        ollama_mod.create_ollama_researcher_provider = patched_create
        try:
            report = run_optimization(opt_config, allow_local_inference=True)
            self.assertIn("researcher", report)
            researcher_rep = report["researcher"]
            self.assertEqual(researcher_rep["mode"], "ollama")
            self.assertEqual(researcher_rep["paid_provider_requests_executed"], 0)
            self.assertFalse(report["paid_api_requests_executed"])
            self.assertGreater(researcher_rep["calls"], 0)
            self.assertEqual(researcher_rep["usage"]["measurement_type"], "provider_reported")
            self.assertTrue(researcher_rep["usage"]["provider_reported"])
        finally:
            ollama_mod.create_ollama_researcher_provider = orig_create
            client.close()

    def test_missing_or_malformed_telemetry_marked_unknown(self):
        proposal_content = json.dumps(_sample_proposal_payload())
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )

        test_cases = [
            # 1. Missing prompt_eval_count
            {"eval_count": 50, "prompt_eval_cached_count": 0},
            # 2. Missing eval_count
            {"prompt_eval_count": 100, "prompt_eval_cached_count": 0},
            # 3. Negative prompt_eval_count
            {"prompt_eval_count": -5, "eval_count": 50},
            # 4. Negative eval_count
            {"prompt_eval_count": 100, "eval_count": -1},
            # 5. Non-integer prompt_eval_count (string)
            {"prompt_eval_count": "100", "eval_count": 50},
            # 6. Inconsistent: cached exceeds total prompt tokens
            {"prompt_eval_count": 50, "prompt_eval_cached_count": 80, "eval_count": 30},
        ]

        for case_data in test_cases:
            def mock_responder(request: httpx2.Request, payload_data=case_data) -> httpx2.Response:
                resp_payload = {
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": proposal_content},
                    "done": True,
                    **payload_data,
                }
                return httpx2.Response(200, request=request, json=resp_payload)

            client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
            provider = create_ollama_researcher_provider(
                limits=limits,
                allow_local_inference=True,
                http_client=client,
            )
            resp = provider.generate("context", max_tokens=256, max_response_bytes=16384)
            self.assertEqual(resp.usage_source, "unknown")
            self.assertIsNone(resp.provider_usage)
            self.assertIsNotNone(resp.raw_content)
            client.close()

    def test_input_token_limit_overrun_detected(self):
        proposal_content = json.dumps(_sample_proposal_payload())
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=1000,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": proposal_content},
                    "done": True,
                    "prompt_eval_count": 1500,  # exceeds max_input_tokens 1000
                    "eval_count": 50,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
            http_client=client,
        )
        resp = provider.generate("context", max_tokens=256, max_response_bytes=16384)
        self.assertEqual(resp.failure_reason, "input_token_limit_exceeded")
        self.assertIsNone(resp.raw_content)
        client.close()

    def test_context_window_truncation_detected(self):
        proposal_content = json.dumps(_sample_proposal_payload())
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": proposal_content},
                    "done": True,
                    "done_reason": "context_length",
                    "prompt_eval_count": 2048,
                    "eval_count": 50,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
            http_client=client,
        )
        resp = provider.generate("context", max_tokens=256, max_response_bytes=16384)
        self.assertEqual(resp.failure_reason, "input_token_limit_exceeded")
        self.assertIsNone(resp.raw_content)
        client.close()

    def test_bounded_deadline_enforcement(self):
        recorded_requests: list[httpx2.Request] = []
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            recorded_requests.append(request)
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": json.dumps(_sample_proposal_payload())},
                    "done": True,
                    "prompt_eval_count": 100,
                    "eval_count": 50,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
            http_client=client,
        )

        # 1. Past deadline fails immediately with timeout before sending HTTP request
        import time
        past_deadline = time.perf_counter() - 1.0
        resp_expired = provider.generate("context", max_tokens=256, max_response_bytes=16384, deadline=past_deadline)
        self.assertEqual(resp_expired.failure_reason, "timeout")
        self.assertEqual(len(recorded_requests), 0)

        # 2. Future deadline sends request
        future_deadline = time.perf_counter() + 10.0
        resp_future = provider.generate("context", max_tokens=256, max_response_bytes=16384, deadline=future_deadline)
        self.assertIsNone(resp_future.failure_reason)
        self.assertEqual(len(recorded_requests), 1)
        client.close()

    def test_empty_proposals_array_is_valid_measurable_outcome(self):
        limits = ResearcherLimits(
            max_proposals_per_response=3,
            max_calls_per_optimization=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.00"),
            max_duration_seconds=60.0,
        )

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": json.dumps({"proposals": []})},
                    "done": True,
                    "prompt_eval_count": 150,
                    "eval_count": 10,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        provider = create_ollama_researcher_provider(
            limits=limits,
            allow_local_inference=True,
            http_client=client,
        )
        resp = provider.generate("context", max_tokens=256, max_response_bytes=16384)
        self.assertIsNone(resp.failure_reason)
        self.assertEqual(resp.raw_content, json.dumps({"proposals": []}))
        client.close()


if __name__ == "__main__":
    unittest.main()
