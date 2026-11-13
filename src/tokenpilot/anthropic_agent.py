"""A separately scoped agent using Anthropic's Messages API."""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from typing import Any

import anthropic
import httpx2

from .tools import TOOL_SCHEMAS, EnvironmentToolExecutor, ToolExecutionError
from .usage import (
    AnthropicUsageObservation,
    PriceCard,
    TokenUsage,
    estimate_cost_usd,
    parse_anthropic_usage,
)

_MISSING = object()


@dataclass(frozen=True)
class AnthropicAgentConfig:
    model: str
    max_tokens: int
    system_prompt: str
    cache_enabled: bool = False
    cache_ttl: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 2
    retry_base_delay_seconds: float = 0.5
    retry_max_delay_seconds: float = 8.0
    max_turns: int = 8

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.system_prompt.strip():
            raise ValueError("model and system_prompt must be non-empty")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if self.cache_enabled:
            if self.cache_ttl not in {"5m", "1h"}:
                raise ValueError("cache_ttl must be '5m' or '1h' when caching is enabled")
        elif self.cache_ttl is not None:
            raise ValueError("cache_ttl must be None when caching is disabled")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if type(self.max_turns) is not int or self.max_turns < 1:
            raise ValueError("max_turns must be a positive integer")
        for name in ("retry_base_delay_seconds", "retry_max_delay_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.retry_max_delay_seconds < self.retry_base_delay_seconds:
            raise ValueError("retry_max_delay_seconds must be >= retry_base_delay_seconds")


@dataclass(frozen=True)
class AgentAttempt:
    attempt_number: int
    outcome: str
    duration_ms: float
    error_type: str | None
    status_code: int | None
    timed_out: bool
    request_id: str | None
    model: str | None
    stop_reason: str | None
    usage: TokenUsage | None
    usage_observation: AnthropicUsageObservation | None
    estimated_cost_usd: Decimal | None
    is_retry: bool = False


@dataclass(frozen=True)
class AgentRun:
    task_id: str
    answer: str
    attempts: tuple[AgentAttempt, ...]
    tool_calls: int
    elapsed_ms: float
    error_code: str | None
    tool_time_ms: float = 0.0

    @property
    def retry_count(self) -> int:
        return sum(attempt.outcome == "retryable_failure" for attempt in self.attempts)

    @property
    def total_estimated_cost_usd(self) -> Decimal | None:
        if not self.attempts or any(
            attempt.estimated_cost_usd is None for attempt in self.attempts
        ):
            return None
        return sum(
            (attempt.estimated_cost_usd for attempt in self.attempts if attempt.estimated_cost_usd is not None),
            Decimal(0),
        )

    @property
    def total_usage(self) -> TokenUsage | None:
        if not self.attempts or any(attempt.usage is None for attempt in self.attempts):
            return None
        usages = [attempt.usage for attempt in self.attempts if attempt.usage is not None]
        return TokenUsage(
            uncached_input_tokens=sum(usage.uncached_input_tokens for usage in usages),
            cache_write_5m_tokens=sum(usage.cache_write_5m_tokens for usage in usages),
            cache_write_1h_tokens=sum(usage.cache_write_1h_tokens for usage in usages),
            cache_read_tokens=sum(usage.cache_read_tokens for usage in usages),
            output_tokens=sum(usage.output_tokens for usage in usages),
        )


class AnthropicMessagesAgent:
    def __init__(
        self,
        config: AnthropicAgentConfig,
        prices: PriceCard,
        tools: EnvironmentToolExecutor,
        *,
        client: Any,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        if prices.provider != "anthropic" or prices.model != config.model:
            raise ValueError("price card provider/model must match the Anthropic agent config")
        self.config = config
        self.prices = prices
        self.tools = tools
        self.client = client
        self._sleep = sleeper

    def run(self, task_id: str, prompt: str) -> AgentRun:
        if not task_id.strip() or not prompt.strip():
            raise ValueError("task_id and prompt must be non-empty")
        started = time.perf_counter()
        attempts: list[AgentAttempt] = []
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tool_calls = 0
        tool_time_ms = 0.0

        for _turn in range(self.config.max_turns):
            response, error_code = self._request(messages, attempts)
            if response is None:
                return self._result(
                    task_id, "", attempts, tool_calls, started, error_code, tool_time_ms
                )

            content = _field(response, "content")
            if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
                return self._result(
                    task_id, "", attempts, tool_calls, started, "invalid_response", tool_time_ms
                )

            blocks: list[dict[str, Any]] = []
            tool_blocks: list[dict[str, Any]] = []
            text_blocks: list[str] = []
            try:
                for block in content:
                    payload = _block_payload(block)
                    blocks.append(payload)
                    if payload.get("type") == "tool_use":
                        tool_blocks.append(payload)
                    elif payload.get("type") == "text":
                        text = payload.get("text")
                        if not isinstance(text, str):
                            raise ValueError("text block has no string text")
                        text_blocks.append(text)
            except (TypeError, ValueError):
                return self._result(
                    task_id, "", attempts, tool_calls, started, "invalid_response", tool_time_ms
                )

            if not tool_blocks:
                return self._result(
                    task_id,
                    "\n".join(text_blocks),
                    attempts,
                    tool_calls,
                    started,
                    None,
                    tool_time_ms,
                )
            tool_calls += len(tool_blocks)
            if len(attempts) >= self.config.max_turns:
                return self._result(
                    task_id, "", attempts, tool_calls, started, "max_turns", tool_time_ms
                )

            results: list[dict[str, Any]] = []
            for block in tool_blocks:
                tool_id = block.get("id")
                name = block.get("name")
                arguments = block.get("input")
                if not isinstance(tool_id, str) or not tool_id or not isinstance(name, str):
                    return self._result(
                        task_id,
                        "",
                        attempts,
                        tool_calls,
                        started,
                        "invalid_tool_call",
                        tool_time_ms,
                    )
                tool_started = time.perf_counter()
                try:
                    output = self.tools.execute(name, arguments)
                except ToolExecutionError:
                    tool_time_ms += _elapsed_ms(tool_started)
                    return self._result(
                        task_id, "", attempts, tool_calls, started, "tool_error", tool_time_ms
                    )
                tool_time_ms += _elapsed_ms(tool_started)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": json.dumps(output, sort_keys=True),
                    }
                )
            messages.append({"role": "assistant", "content": blocks})
            messages.append({"role": "user", "content": results})

        return self._result(
            task_id, "", attempts, tool_calls, started, "max_turns", tool_time_ms
        )

    def _request(
        self,
        messages: list[dict[str, Any]],
        attempts: list[AgentAttempt],
    ) -> tuple[Any | None, str | None]:
        system: str | list[dict[str, Any]] = self.config.system_prompt
        if self.config.cache_enabled:
            system = [
                {
                    "type": "text",
                    "text": self.config.system_prompt,
                    "cache_control": {
                        "type": "ephemeral",
                        "ttl": self.config.cache_ttl,
                    },
                }
            ]
        request = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": system,
            "tools": list(TOOL_SCHEMAS),
            "messages": messages,
        }

        for retry_index in range(self.config.max_retries + 1):
            start = time.perf_counter()
            attempt_number = len(attempts) + 1
            try:
                response = self.client.messages.create(**request)
            except anthropic.APITimeoutError as error:
                retry = retry_index < self.config.max_retries
                attempts.append(
                    _failed_attempt(
                        attempt_number,
                        "retryable_failure" if retry else "failure",
                        start,
                        type(error).__name__,
                        None,
                        timed_out=True,
                        is_retry=retry_index > 0,
                    )
                )
                if retry:
                    self._sleep(self._retry_delay(error, retry_index))
                    continue
                return None, "timeout"
            except anthropic.APIConnectionError as error:
                retry = retry_index < self.config.max_retries
                attempts.append(
                    _failed_attempt(
                        attempt_number,
                        "retryable_failure" if retry else "failure",
                        start,
                        type(error).__name__,
                        None,
                        timed_out=False,
                        is_retry=retry_index > 0,
                    )
                )
                if retry:
                    self._sleep(self._retry_delay(error, retry_index))
                    continue
                return None, "connection_error"
            except anthropic.APIStatusError as error:
                status_code = error.response.status_code
                retryable = status_code == 429 or 500 <= status_code < 600
                retry = retryable and retry_index < self.config.max_retries
                attempts.append(
                    _failed_attempt(
                        attempt_number,
                        "retryable_failure" if retry else "failure",
                        start,
                        type(error).__name__,
                        status_code,
                        timed_out=False,
                        is_retry=retry_index > 0,
                    )
                )
                if retry:
                    self._sleep(self._retry_delay(error, retry_index))
                    continue
                return None, "rate_limit" if status_code == 429 else "api_error"

            duration_ms = _elapsed_ms(start)
            observation: AnthropicUsageObservation | None = None
            usage: TokenUsage | None = None
            estimated_cost: Decimal | None = None
            try:
                usage_data = _field(response, "usage")
                if usage_data is _MISSING:
                    raise ValueError("response omitted usage")
                observation = parse_anthropic_usage(
                    usage_data,
                    cache_enabled=self.config.cache_enabled,
                    cache_ttl=self.config.cache_ttl,
                )
                usage = observation.to_token_usage()
            except ValueError:
                attempts.append(
                    AgentAttempt(
                        attempt_number,
                        "invalid_response",
                        duration_ms,
                        "InvalidUsage",
                        None,
                        False,
                        _string_or_none(_field(response, "id")),
                        _string_or_none(_field(response, "model")),
                        _string_or_none(_field(response, "stop_reason")),
                        None,
                        observation,
                        None,
                        retry_index > 0,
                    )
                )
                return None, "invalid_response"

            request_id = _string_or_none(_field(response, "id"))
            response_model = _string_or_none(_field(response, "model"))
            stop_reason = _string_or_none(_field(response, "stop_reason"))
            if response_model != self.config.model:
                attempts.append(
                    AgentAttempt(
                        attempt_number,
                        "invalid_response",
                        duration_ms,
                        "ModelMismatch",
                        None,
                        False,
                        request_id,
                        response_model,
                        stop_reason,
                        usage,
                        observation,
                        None,
                        retry_index > 0,
                    )
                )
                return None, "model_mismatch"
            if usage is not None:
                estimated_cost = estimate_cost_usd(usage, self.prices)
            content = _field(response, "content")
            if (
                not request_id
                or not stop_reason
                or not isinstance(content, Sequence)
                or isinstance(content, (str, bytes))
            ):
                attempts.append(
                    AgentAttempt(
                        attempt_number,
                        "invalid_response",
                        duration_ms,
                        "InvalidResponse",
                        None,
                        False,
                        request_id,
                        response_model,
                        stop_reason,
                        usage,
                        observation,
                        estimated_cost,
                        retry_index > 0,
                    )
                )
                return None, "invalid_response"
            attempts.append(
                AgentAttempt(
                    attempt_number,
                    "success",
                    duration_ms,
                    None,
                    None,
                    False,
                    request_id,
                    response_model,
                    stop_reason,
                    usage,
                    observation,
                    estimated_cost,
                    retry_index > 0,
                )
            )
            return response, None
        return None, "api_error"

    def _retry_delay(self, error: BaseException, retry_index: int) -> float:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None)
        retry_after = headers.get("retry-after") if headers is not None else None
        if retry_after is not None:
            try:
                seconds = float(retry_after)
                if math.isfinite(seconds) and seconds >= 0:
                    return min(seconds, self.config.retry_max_delay_seconds)
            except ValueError:
                try:
                    when = parsedate_to_datetime(retry_after)
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=UTC)
                    seconds = max(0.0, (when - datetime.now(UTC)).total_seconds())
                    return min(seconds, self.config.retry_max_delay_seconds)
                except (TypeError, ValueError, OverflowError):
                    pass
        return min(
            self.config.retry_base_delay_seconds * (2**retry_index),
            self.config.retry_max_delay_seconds,
        )

    @staticmethod
    def _result(
        task_id: str,
        answer: str,
        attempts: list[AgentAttempt],
        tool_calls: int,
        started: float,
        error_code: str | None,
        tool_time_ms: float = 0.0,
    ) -> AgentRun:
        return AgentRun(
            task_id,
            answer,
            tuple(attempts),
            tool_calls,
            _elapsed_ms(started),
            error_code,
            tool_time_ms,
        )


def create_live_client(
    config: AnthropicAgentConfig,
    *,
    confirm_paid: bool,
    http_client: httpx2.Client | None = None,
) -> anthropic.Anthropic:
    if not confirm_paid:
        raise PermissionError("live API calls require explicit --confirm-paid authorization")
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required for a live API request")
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "max_retries": 0,
        "timeout": config.timeout_seconds,
    }
    if http_client is not None:
        kwargs["http_client"] = http_client
    return anthropic.Anthropic(**kwargs)


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, _MISSING)
    return getattr(value, name, _MISSING)


def _block_payload(block: Any) -> dict[str, Any]:
    if isinstance(block, Mapping):
        return dict(block)
    model_dump = getattr(block, "model_dump", None)
    if callable(model_dump):
        payload = model_dump(exclude_none=True)
        if isinstance(payload, dict):
            return payload
    raise ValueError("response content block is not a mapping")


def _string_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 4)


def _failed_attempt(
    attempt_number: int,
    outcome: str,
    start: float,
    error_type: str,
    status_code: int | None,
    *,
    timed_out: bool,
    is_retry: bool,
) -> AgentAttempt:
    return AgentAttempt(
        attempt_number,
        outcome,
        _elapsed_ms(start),
        error_type,
        status_code,
        timed_out,
        None,
        None,
        None,
        None,
        None,
        None,
        is_retry,
    )
