import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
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
    def __init__(self, results):
        self.results = list(results)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class FakeClient:
    def __init__(self, results):
        self.messages = FakeMessages(results)


class AnthropicAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        corpus = Path(self.temp_dir.name) / "corpus"
        corpus.mkdir()
        (corpus / "guide.md").write_text("topic: guide\nanswer: safe\n", encoding="utf-8")
        self.executor = EnvironmentToolExecutor(Environment(corpus))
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
