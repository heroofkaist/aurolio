import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import anthropic
import httpx2

from tokenpilot.anthropic_agent import (
    AnthropicAgentConfig,
    AnthropicMessagesAgent,
    create_live_client,
)
from tokenpilot.budget import ExperimentBudgetGuard, ExperimentLimits
from tokenpilot.core import Environment
from tokenpilot.pricing import load_price_card
from tokenpilot.tools import EnvironmentToolExecutor

ROOT = Path(__file__).resolve().parents[1]
PRICES = load_price_card(ROOT / "config" / "pricing" / "anthropic-direct-2026-11-13.json")


def message(content, *, usage=None, model="claude-haiku-4-5", stop_reason="end_turn"):
    return SimpleNamespace(
        id="msg_test",
        model=model,
        content=content,
        stop_reason=stop_reason,
        usage=usage or {"input_tokens": 10, "output_tokens": 3},
    )


class FakeMessages:
    def __init__(self, results, token_counts=None):
        self.results = list(results)
        self.token_counts = list(token_counts or [])
        self.requests = []
        self.count_requests = []

    def create(self, **request):
        self.requests.append(request)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    def count_tokens(self, **request):
        self.count_requests.append(request)
        result = self.token_counts.pop(0) if self.token_counts else SimpleNamespace(input_tokens=10)
        if isinstance(result, BaseException):
            raise result
        return result


class FakeClient:
    def __init__(self, results, token_counts=None):
        self.messages = FakeMessages(results, token_counts)


def make_guard(**overrides):
    values = {
        "budget_usd": Decimal("0.50"),
        "max_requests": 4,
        "max_input_tokens": 4096,
        "max_output_tokens": 512,
        "max_retries": 0,
        "max_duration_seconds": 120,
    }
    values.update(overrides)
    return ExperimentBudgetGuard(
        ExperimentLimits(**values),
        PRICES,
        clock=lambda: 10.0,
    )


class AnthropicAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.corpus = Path(self.temp_dir.name) / "corpus"
        self.corpus.mkdir()
        (self.corpus / "guide.md").write_text("topic: guide\nanswer: safe\n", encoding="utf-8")
        self.executor = EnvironmentToolExecutor(Environment(self.corpus))
        self.config = AnthropicAgentConfig(
            model="claude-haiku-4-5",
            max_tokens=128,
            system_prompt="Use the provided tools to answer.",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_text_response_records_usage_and_price(self):
        client = FakeClient([message([{"type": "text", "text": "hello"}])])
        run = AnthropicMessagesAgent(self.config, PRICES, self.executor, client=client).run(
            "task-1", "Say hello."
        )

        self.assertEqual(run.answer, "hello")
        self.assertEqual(run.error_code, None)
        self.assertEqual(len(run.attempts), 1)
        self.assertEqual(run.attempts[0].usage.uncached_input_tokens, 10)
        self.assertEqual(run.total_estimated_cost_usd, Decimal("0.000025"))
        self.assertEqual(client.messages.requests[0]["max_tokens"], 128)
        self.assertNotIn("temperature", client.messages.requests[0])

    def test_guarded_agent_preflights_every_full_messages_request(self):
        client = FakeClient(
            [
                message(
                    [{"type": "tool_use", "id": "tool-1", "name": "list_files", "input": {}}],
                    stop_reason="tool_use",
                ),
                message([{"type": "text", "text": "The guide is safe."}]),
            ],
            token_counts=[
                SimpleNamespace(input_tokens=10),
                SimpleNamespace(input_tokens=20),
            ],
        )
        guard = make_guard()
        run = AnthropicMessagesAgent(
            replace(self.config, max_retries=0),
            PRICES,
            self.executor,
            client=client,
            budget_guard=guard,
        ).run("task-preflight", "Read the guide.")

        self.assertEqual(run.answer, "The guide is safe.")
        self.assertEqual(len(client.messages.count_requests), 2)
        self.assertEqual(len(client.messages.requests), 2)
        self.assertEqual(guard.to_dict()["requests_used"], 4)
        for count_request, message_request in zip(
            client.messages.count_requests,
            client.messages.requests,
            strict=True,
        ):
            for key in ("model", "system", "tools", "messages"):
                self.assertEqual(count_request[key], message_request[key])
            self.assertNotIn("max_tokens", count_request)
            self.assertGreater(count_request["timeout"], 0)

    def test_estimated_input_over_limit_prevents_messages_request(self):
        client = FakeClient(
            [message([{"type": "text", "text": "must not be used"}])],
            token_counts=[SimpleNamespace(input_tokens=4097)],
        )
        guard = make_guard()
        run = AnthropicMessagesAgent(
            replace(self.config, max_retries=0),
            PRICES,
            self.executor,
            client=client,
            budget_guard=guard,
        ).run("task-input-limit", "Use a long prompt.")

        self.assertEqual(run.error_code, "input_token_limit")
        self.assertEqual(len(client.messages.count_requests), 1)
        self.assertEqual(client.messages.requests, [])
        self.assertEqual(guard.to_dict()["requests_used"], 1)

    def test_malformed_token_count_stops_with_unknown_reservation(self):
        client = FakeClient(
            [message([{"type": "text", "text": "must not be used"}])],
            token_counts=[SimpleNamespace(input_tokens=True)],
        )
        guard = make_guard()
        run = AnthropicMessagesAgent(
            replace(self.config, max_retries=0),
            PRICES,
            self.executor,
            client=client,
            budget_guard=guard,
        ).run("task-bad-count", "Say hello.")

        self.assertEqual(run.error_code, "invalid_token_count")
        self.assertEqual(client.messages.requests, [])
        self.assertTrue(guard.stopped)
        self.assertEqual(guard.to_dict()["unknown_billing_requests"], 1)

    def test_missing_token_count_capability_stops_without_counting_unsent_request(self):
        class MessagesWithoutCount:
            create_calls = 0

            def create(self, **_request):
                self.create_calls += 1
                raise AssertionError("Messages request must not be sent")

        messages = MessagesWithoutCount()
        guard = make_guard()
        run = AnthropicMessagesAgent(
            replace(self.config, max_retries=0),
            PRICES,
            self.executor,
            client=SimpleNamespace(messages=messages),
            budget_guard=guard,
        ).run("task-no-counter", "Say hello.")

        self.assertEqual(run.error_code, "token_count_unavailable")
        self.assertEqual(messages.create_calls, 0)
        self.assertEqual(guard.to_dict()["requests_used"], 0)
        self.assertEqual(guard.to_dict()["unknown_billing_requests"], 0)
        self.assertEqual(guard.to_dict()["stop_reason"], "token_count_unavailable")

    def test_deadline_before_token_count_http_call_is_reported_without_request(self):
        readings = iter([10.0, 10.0, 131.0])
        guard = ExperimentBudgetGuard(
            ExperimentLimits(
                Decimal("0.50"),
                max_requests=4,
                max_input_tokens=4096,
                max_output_tokens=512,
                max_retries=0,
                max_duration_seconds=120,
            ),
            PRICES,
            clock=lambda: next(readings),
        )
        client = FakeClient([message([{"type": "text", "text": "unused"}])])
        run = AnthropicMessagesAgent(
            replace(self.config, max_retries=0),
            PRICES,
            self.executor,
            client=client,
            budget_guard=guard,
        ).run("task-deadline", "Say hello.")

        self.assertEqual(run.error_code, "duration_limit")
        self.assertEqual(client.messages.count_requests, [])
        self.assertEqual(client.messages.requests, [])
        self.assertEqual(guard.to_dict()["requests_used"], 0)
        self.assertEqual(guard.to_dict()["unknown_billing_requests"], 0)
        self.assertEqual(guard.to_dict()["stop_reason"], "duration_limit")

    def test_guarded_messages_rate_limit_retains_reservation_and_stops(self):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx2.Response(429, request=request)
        error = anthropic.RateLimitError(
            "rate limited",
            response=response,
            body={"error": {"message": "rate limited"}},
        )
        client = FakeClient([error], token_counts=[SimpleNamespace(input_tokens=10)])
        guard = make_guard()
        run = AnthropicMessagesAgent(
            replace(self.config, max_retries=0),
            PRICES,
            self.executor,
            client=client,
            budget_guard=guard,
        ).run("task-message-error", "Say hello.")

        self.assertEqual(run.error_code, "rate_limit")
        self.assertEqual(len(client.messages.count_requests), 1)
        self.assertEqual(len(client.messages.requests), 1)
        self.assertTrue(guard.stopped)
        self.assertEqual(guard.to_dict()["requests_used"], 2)
        self.assertEqual(guard.to_dict()["unknown_billing_requests"], 1)
        self.assertIsNone(run.attempts[0].estimated_cost_usd)

    def test_token_count_rate_limit_retains_reservation_and_stops(self):
        request = httpx2.Request(
            "POST",
            "https://api.anthropic.com/v1/messages/count_tokens",
        )
        response = httpx2.Response(429, request=request)
        error = anthropic.RateLimitError(
            "rate limited",
            response=response,
            body={"error": {"message": "rate limited"}},
        )
        client = FakeClient([message([{"type": "text", "text": "must not be used"}])], [error])
        guard = make_guard()
        run = AnthropicMessagesAgent(
            replace(self.config, max_retries=0),
            PRICES,
            self.executor,
            client=client,
            budget_guard=guard,
        ).run("task-count-error", "Say hello.")

        self.assertEqual(run.error_code, "token_count_error")
        self.assertEqual(client.messages.requests, [])
        self.assertEqual(guard.to_dict()["requests_used"], 1)
        self.assertEqual(guard.to_dict()["unknown_billing_requests"], 1)

    def test_guard_rejects_agent_settings_above_configured_caps(self):
        with self.assertRaises(ValueError):
            AnthropicMessagesAgent(
                self.config,
                PRICES,
                self.executor,
                client=FakeClient([]),
                budget_guard=make_guard(max_retries=0),
            )

    def test_tool_use_executes_multiple_local_tools(self):
        client = FakeClient(
            [
                message(
                    [
                        {"type": "tool_use", "id": "tool-1", "name": "list_files", "input": {}},
                        {
                            "type": "tool_use",
                            "id": "tool-2",
                            "name": "read_file",
                            "input": {"filename": "guide.md"},
                        },
                    ],
                    stop_reason="tool_use",
                ),
                message([{"type": "text", "text": "The guide is safe."}]),
            ]
        )
        run = AnthropicMessagesAgent(self.config, PRICES, self.executor, client=client).run(
            "task-2", "Read the guide."
        )

        self.assertEqual(run.tool_calls, 2)
        self.assertEqual(run.answer, "The guide is safe.")
        self.assertGreater(run.tool_time_ms, 0)
        tool_results = client.messages.requests[1]["messages"][-1]["content"]
        self.assertEqual([result["type"] for result in tool_results], ["tool_result", "tool_result"])

    def test_agent_sets_task_and_turn_context_for_tool_telemetry(self):
        events = []
        tools = EnvironmentToolExecutor(
            Environment(self.corpus),
            telemetry=events,
            environment_id="environment-hash",
        )
        client = FakeClient(
            [
                message(
                    [{"type": "tool_use", "id": "tool-1", "name": "list_files", "input": {}}],
                    stop_reason="tool_use",
                ),
                message([{"type": "text", "text": "The guide is safe."}]),
            ]
        )

        AnthropicMessagesAgent(self.config, PRICES, tools, client=client).run(
            "task-telemetry", "Read the guide."
        )

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].task_id, "task-telemetry")
        self.assertEqual(events[0].turn_index, 1)
        self.assertEqual(events[0].environment_id, "environment-hash")

    def test_tool_output_compaction_preserves_json_and_reports_proxy_sizes(self):
        config = replace(self.config, compact_tool_outputs=True)
        client = FakeClient(
            [
                message(
                    [{"type": "tool_use", "id": "tool-1", "name": "list_files", "input": {}}],
                    stop_reason="tool_use",
                ),
                message([{"type": "text", "text": "The guide is safe."}]),
            ]
        )

        run = AnthropicMessagesAgent(config, PRICES, self.executor, client=client).run(
            "task-compact", "List files."
        )

        tool_result = client.messages.requests[1]["messages"][-1]["content"][0]["content"]
        self.assertEqual(json.loads(tool_result), {"files": ["guide.md"]})
        measurement = run.tool_output_measurements[0]
        self.assertGreater(measurement.original_bytes, measurement.sent_bytes)
        self.assertEqual(
            measurement.original_proxy_tokens,
            measurement.sent_proxy_tokens,
        )
        self.assertEqual(measurement.measurement_type, "offline_token_proxy")
        self.assertGreaterEqual(measurement.compaction_duration_ms, 0)

    def test_compaction_flag_requires_boolean(self):
        with self.assertRaises(ValueError):
            replace(self.config, compact_tool_outputs=1)

    def test_tool_requests_are_counted_even_when_turn_budget_is_exhausted(self):
        response = message(
            [{"type": "tool_use", "id": "tool-1", "name": "list_files", "input": {}}],
            stop_reason="tool_use",
        )
        client = FakeClient([response])
        config = AnthropicAgentConfig(
            model="claude-haiku-4-5",
            max_tokens=128,
            system_prompt="Use the provided tools to answer.",
            max_turns=1,
        )
        run = AnthropicMessagesAgent(config, PRICES, self.executor, client=client).run(
            "task-2b", "List files."
        )

        self.assertEqual(run.error_code, "max_turns")
        self.assertEqual(run.tool_calls, 1)

    def test_rate_limit_retry_is_counted_and_unknown_attempt_cost_is_not_zero(self):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx2.Response(429, request=request, headers={"retry-after": "0"})
        error = anthropic.RateLimitError(
            "private response text",
            response=response,
            body={"error": {"message": "private response text"}},
        )
        sleeps = []
        client = FakeClient([error, message([{"type": "text", "text": "ok"}])])
        run = AnthropicMessagesAgent(
            self.config, PRICES, self.executor, client=client, sleeper=sleeps.append
        ).run("task-3", "Continue.")

        self.assertEqual(len(run.attempts), 2)
        self.assertEqual(run.retry_count, 1)
        self.assertFalse(run.attempts[0].is_retry)
        self.assertTrue(run.attempts[1].is_retry)
        self.assertEqual(run.attempts[0].status_code, 429)
        self.assertIsNone(run.attempts[0].estimated_cost_usd)
        self.assertIsNone(run.total_estimated_cost_usd)
        self.assertEqual(sleeps, [0])
        self.assertNotIn("private response text", repr(run))

    def test_timeout_retry_records_timeout(self):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        client = FakeClient(
            [
                anthropic.APITimeoutError(request=request),
                message([{"type": "text", "text": "ok"}]),
            ]
        )
        run = AnthropicMessagesAgent(
            self.config, PRICES, self.executor, client=client, sleeper=lambda _delay: None
        ).run("task-4", "Continue.")

        self.assertTrue(run.attempts[0].timed_out)
        self.assertEqual(run.retry_count, 1)
        self.assertIsNone(run.total_estimated_cost_usd)

    def test_retry_count_excludes_the_final_failed_attempt(self):
        errors = []
        for _ in range(3):
            request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            response = httpx2.Response(429, request=request)
            errors.append(
                anthropic.RateLimitError(
                    "rate limited",
                    response=response,
                    body={"error": {"message": "rate limited"}},
                )
            )
        config = AnthropicAgentConfig(
            model="claude-haiku-4-5",
            max_tokens=128,
            system_prompt="Use the provided tools to answer.",
            max_retries=2,
        )
        run = AnthropicMessagesAgent(
            config, PRICES, self.executor, client=FakeClient(errors), sleeper=lambda _delay: None
        ).run("task-4b", "Continue.")

        self.assertEqual(len(run.attempts), 3)
        self.assertEqual(run.retry_count, 2)
        self.assertEqual(run.error_code, "rate_limit")

    def test_non_retryable_api_error_is_returned_after_one_attempt(self):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx2.Response(400, request=request)
        error = anthropic.APIStatusError(
            "bad request",
            response=response,
            body={"error": {"message": "bad request"}},
        )
        client = FakeClient([error])
        run = AnthropicMessagesAgent(self.config, PRICES, self.executor, client=client).run(
            "task-5", "Continue."
        )

        self.assertEqual(len(run.attempts), 1)
        self.assertEqual(run.error_code, "api_error")
        self.assertEqual(run.attempts[0].status_code, 400)
        self.assertIsNone(run.total_estimated_cost_usd)

    def test_server_error_is_retried_and_counted(self):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx2.Response(503, request=request, headers={"retry-after": "0"})
        error = anthropic.InternalServerError(
            "temporarily unavailable",
            response=response,
            body={"error": {"message": "temporarily unavailable"}},
        )
        client = FakeClient([error, message([{"type": "text", "text": "recovered"}])])
        run = AnthropicMessagesAgent(
            self.config, PRICES, self.executor, client=client, sleeper=lambda _delay: None
        ).run("task-5b", "Continue.")

        self.assertEqual(run.retry_count, 1)
        self.assertEqual(run.attempts[0].status_code, 503)
        self.assertEqual(run.answer, "recovered")

    def test_malformed_success_response_is_recorded_with_unknown_cost(self):
        client = FakeClient(
            [
                message(
                    [{"type": "text", "text": "not trustworthy"}],
                    usage={"output_tokens": 3},
                )
            ]
        )
        run = AnthropicMessagesAgent(self.config, PRICES, self.executor, client=client).run(
            "task-6", "Continue."
        )

        self.assertEqual(run.error_code, "invalid_response")
        self.assertEqual(len(run.attempts), 1)
        self.assertIsNone(run.attempts[0].estimated_cost_usd)

    def test_response_without_request_id_is_invalid(self):
        response = message([{"type": "text", "text": "answer"}])
        del response.id
        run = AnthropicMessagesAgent(
            self.config, PRICES, self.executor, client=FakeClient([response])
        ).run("task-6b", "Continue.")

        self.assertEqual(run.error_code, "invalid_response")
        self.assertIsNone(run.attempts[0].request_id)

    def test_live_client_requires_explicit_confirmation_without_logging_credentials(self):
        secret = "test-anthropic-key-that-must-not-be-printed"
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": secret}),
            redirect_stdout(output),
            redirect_stderr(output),
            self.assertRaises(PermissionError),
        ):
            create_live_client(self.config, confirm_paid=False)

        self.assertNotIn(secret, output.getvalue())

    def test_sdk_client_uses_httpx2_mock_transport_and_disables_sdk_retries(self):
        calls = []

        def responder(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx2.Response(
                    429,
                    request=request,
                    headers={"retry-after": "0"},
                    json={"error": {"type": "rate_limit_error", "message": "retry"}},
                )
            return httpx2.Response(
                200,
                request=request,
                headers={"request-id": "req_test"},
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [{"type": "text", "text": "offline"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 3},
                },
            )

        transport = httpx2.MockTransport(responder)
        http_client = httpx2.Client(transport=transport)
        cached_config = AnthropicAgentConfig(
            model="claude-haiku-4-5",
            max_tokens=128,
            system_prompt="Use the provided tools to answer.",
            cache_enabled=True,
            cache_ttl="1h",
        )
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "offline-test-key"}):
            sdk_client = create_live_client(
                cached_config,
                confirm_paid=True,
                http_client=http_client,
            )
        try:
            run = AnthropicMessagesAgent(
                cached_config,
                PRICES,
                self.executor,
                client=sdk_client,
                sleeper=lambda _delay: None,
            ).run("task-7", "Say offline.")
        finally:
            sdk_client.close()

        self.assertEqual(run.answer, "offline")
        self.assertEqual(run.retry_count, 1)
        self.assertEqual(len(calls), 2)
        request_body = json.loads(calls[1].content)
        self.assertEqual(
            request_body["system"][0]["cache_control"],
            {"type": "ephemeral", "ttl": "1h"},
        )


if __name__ == "__main__":
    unittest.main()
