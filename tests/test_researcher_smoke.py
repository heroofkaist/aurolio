"""Tests for Stage 5B researcher smoke workflow and end-to-end mocked execution."""
import json
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

import httpx2

from tokenpilot.budget import ExperimentLimits
from tokenpilot.researcher_smoke import (
    ResearcherSmokeConfig,
    load_researcher_smoke_config,
    run_researcher_smoke,
)
from tokenpilot.usage import PriceCard

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CONFIG_PATH = ROOT / "config" / "experiments" / "researcher-smoke.json"


class ResearcherSmokeTests(unittest.TestCase):
    def setUp(self):
        self.config = load_researcher_smoke_config(SMOKE_CONFIG_PATH, project_root=ROOT)

    def test_researcher_smoke_requires_confirm_paid(self):
        with self.assertRaisesRegex(PermissionError, "confirm-paid"):
            run_researcher_smoke(self.config, confirm_paid=False)

    def test_researcher_smoke_missing_api_key_fails_before_request(self):
        with (
            self.assertRaisesRegex(RuntimeError, "ANTHROPIC_API_KEY is required"),
            patch.dict("os.environ", {}, clear=True),
        ):
            run_researcher_smoke(self.config, confirm_paid=True)

    def test_researcher_smoke_unsupported_model_fails_closed(self):
        bad_config = ResearcherSmokeConfig(
            corpus_path=self.config.corpus_path,
            tasks_path=self.config.tasks_path,
            price_card_path=self.config.price_card_path,
            price_card=self.config.price_card,
            training_task_ids=self.config.training_task_ids,
            provider="anthropic",
            model="unsupported-model-v99",
            max_proposals_per_response=3,
            max_calls=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.50"),
            safety_limits=self.config.safety_limits,
            config_sha256="abc",
        )
        with (
            self.assertRaisesRegex(ValueError, "unsupported researcher model"),
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            run_researcher_smoke(bad_config, confirm_paid=True)

    def test_researcher_smoke_model_price_card_mismatch_fails_closed(self):
        mismatched_card = PriceCard(
            provider="anthropic",
            model="different-model",
            service_variant="standard",
            effective_date="2026-11-13",
            source_url="https://example.invalid",
            uncached_input_usd_per_million=Decimal("1.00"),
            cache_write_5m_usd_per_million=Decimal("1.25"),
            cache_write_1h_usd_per_million=Decimal("2.00"),
            cache_read_usd_per_million=Decimal("0.10"),
            output_usd_per_million=Decimal("5.00"),
            pricing_version="v1",
        )
        bad_config = ResearcherSmokeConfig(
            corpus_path=self.config.corpus_path,
            tasks_path=self.config.tasks_path,
            price_card_path=self.config.price_card_path,
            price_card=mismatched_card,
            training_task_ids=self.config.training_task_ids,
            provider="anthropic",
            model="claude-haiku-4-5",
            max_proposals_per_response=3,
            max_calls=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.50"),
            safety_limits=self.config.safety_limits,
            config_sha256="abc",
        )
        with (
            self.assertRaisesRegex(ValueError, "does not match researcher model"),
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            run_researcher_smoke(bad_config, confirm_paid=True)

    def test_researcher_smoke_zero_budget_fails_closed(self):
        zero_limits = ExperimentLimits(
            budget_usd=Decimal("0.00"),
            max_requests=4,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_retries=0,
            max_duration_seconds=120,
        )
        bad_config = ResearcherSmokeConfig(
            corpus_path=self.config.corpus_path,
            tasks_path=self.config.tasks_path,
            price_card_path=self.config.price_card_path,
            price_card=self.config.price_card,
            training_task_ids=self.config.training_task_ids,
            provider="anthropic",
            model="claude-haiku-4-5",
            max_proposals_per_response=3,
            max_calls=1,
            max_context_bytes=16384,
            max_response_bytes=16384,
            max_input_tokens=4096,
            max_output_tokens=512,
            max_reserved_exposure_usd=Decimal("0.50"),
            safety_limits=zero_limits,
            config_sha256="abc",
        )
        with (
            self.assertRaisesRegex(ValueError, "budget_usd must be positive"),
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            run_researcher_smoke(bad_config, confirm_paid=True)

    def test_researcher_smoke_end_to_end_mock_transport(self):
        recorded_requests: list[httpx2.Request] = []
        valid_proposals = [
            {
                "transformation": "metadata_catalog",
                "parameters": {"ranking": "filename_overlap"},
                "rationale": "Filename overlap reduces exploratory file reads.",
                "evidence_event_ids": ["E0001"],
            }
        ]

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            recorded_requests.append(request)
            url_str = str(request.url)
            if url_str.endswith("/v1/messages/count_tokens"):
                req_json = json.loads(request.content)
                self.assertEqual(req_json["model"], "claude-haiku-4-5")
                self.assertEqual(
                    req_json["tool_choice"],
                    {"type": "tool", "name": "submit_proposals"},
                )
                return httpx2.Response(200, request=request, json={"input_tokens": 1200})

            if url_str.endswith("/v1/messages"):
                req_json = json.loads(request.content)
                self.assertEqual(req_json["model"], "claude-haiku-4-5")
                self.assertEqual(
                    req_json["tool_choice"],
                    {"type": "tool", "name": "submit_proposals"},
                )
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "id": "msg_smoke_123",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-haiku-4-5",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_smoke_1",
                                "name": "submit_proposals",
                                "input": {"proposals": valid_proposals},
                            }
                        ],
                        "stop_reason": "tool_use",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 1200, "output_tokens": 85},
                    },
                )
            return httpx2.Response(404, request=request)

        mock_http_client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key-mock"}):
            report = run_researcher_smoke(
                self.config,
                confirm_paid=True,
                http_client=mock_http_client,
            )

        # Verify execution results
        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["provider"], "anthropic")
        self.assertEqual(report["model"], "claude-haiku-4-5")
        self.assertEqual(report["http_requests"], 2)
        self.assertEqual(report["token_count_requests"], 1)
        self.assertEqual(report["messages_requests"], 1)
        self.assertEqual(report["provider_tokens"]["uncached_input_tokens"], 1200)
        self.assertEqual(report["provider_tokens"]["output_tokens"], 85)
        # 1200 * $1.00/M = 0.0012, 85 * $5.00/M = 0.000425 -> $0.001625
        self.assertEqual(report["estimated_list_price_usd"], "0.001625")
        self.assertIsNone(report["actual_provider_billing_usd"])
        self.assertEqual(len(report["proposals_returned"]), 1)
        self.assertEqual(report["candidate_count"], 1)
        self.assertFalse(report["candidate_evaluation_launched"])
        self.assertFalse(report["context_verification"]["answer_leakage_detected"])
        self.assertGreater(report["context_verification"]["context_bytes"], 0)

        # Verify candidate artifact was locally constructed
        artifact = report["candidate_artifacts"][0]
        self.assertEqual(artifact["transform"], "metadata_catalog")
        self.assertEqual(artifact["parameters"], {"ranking": "filename_overlap"})
        self.assertIn("artifact_hash", artifact)
        self.assertIn("artifact_payload", artifact)

        # Verify exactly 2 HTTP requests were sent (1 count_tokens, 1 messages)
        self.assertEqual(len(recorded_requests), 2)
        mock_http_client.close()

    def test_researcher_smoke_timeout_stops_and_retains_exposure(self):
        def mock_timeout_responder(request: httpx2.Request) -> httpx2.Response:
            url_str = str(request.url)
            if url_str.endswith("/v1/messages/count_tokens"):
                return httpx2.Response(200, request=request, json={"input_tokens": 500})
            raise httpx2.TimeoutException("mock read timeout")

        mock_http_client = httpx2.Client(transport=httpx2.MockTransport(mock_timeout_responder))
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key-mock"}):
            report = run_researcher_smoke(
                self.config,
                confirm_paid=True,
                http_client=mock_http_client,
            )

        self.assertFalse(report["passed"])
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["failure_reason"], "timeout")
        self.assertEqual(report["candidate_count"], 0)
        self.assertFalse(report["candidate_evaluation_launched"])
        self.assertEqual(report["budget_guard"]["unknown_billing_requests"], 1)
        mock_http_client.close()

    def test_researcher_smoke_never_evaluates_target_agent_candidates(self):
        # Verify that run_researcher_smoke does not call evaluate or create target agent
        with (
            patch(
                "tokenpilot.optimization.engine._evaluate",
                side_effect=AssertionError("researcher smoke must never evaluate target agent"),
            ),
            patch(
                "tokenpilot.anthropic_agent.AnthropicMessagesAgent.run",
                side_effect=AssertionError("researcher smoke must never invoke target agent"),
            ),
        ):
            mock_provider = Mock()
            mock_provider.generate.return_value = Mock(
                failure_reason=None,
                raw_content=json.dumps({
                    "proposals": [
                        {
                            "transformation": "metadata_catalog",
                            "parameters": {"ranking": "filename_overlap"},
                            "rationale": "Narrow search results.",
                            "evidence_event_ids": ["E0001"],
                        }
                    ]
                }),
                token_count_requests=1,
                messages_requests=1,
                provider_usage=Mock(
                    uncached_input_tokens=100,
                    cache_write_5m_tokens=0,
                    cache_write_1h_tokens=0,
                    cache_read_tokens=0,
                    output_tokens=10,
                ),
                estimated_list_price_usd=Decimal("0.00015"),
            )
            mock_provider.cost_ledger = Mock(to_dict=Mock(return_value={}))
            report = run_researcher_smoke(
                self.config,
                confirm_paid=True,
                provider=mock_provider,
            )
            self.assertTrue(report["passed"])
            self.assertFalse(report["candidate_evaluation_launched"])


if __name__ == "__main__":
    unittest.main()
