"""Conservative request and list-price exposure limits for one experiment."""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

from .usage import PriceCard, TokenUsage, estimate_cost_usd

_MILLION = Decimal(1_000_000)
_INPUT_RESERVATION_MULTIPLIER = 2


class BudgetLimitExceeded(RuntimeError):
    """Raised when an experiment must not send another provider request."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"experiment request stopped: {reason}")


@dataclass(frozen=True)
class ExperimentLimits:
    budget_usd: Decimal
    max_requests: int
    max_input_tokens: int
    max_output_tokens: int
    max_retries: int
    max_duration_seconds: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.budget_usd, Decimal)
            or not self.budget_usd.is_finite()
            or self.budget_usd < 0
        ):
            raise ValueError("budget_usd must be a finite non-negative Decimal")
        for name in (
            "max_requests",
            "max_input_tokens",
            "max_output_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if (
            isinstance(self.max_duration_seconds, bool)
            or not isinstance(self.max_duration_seconds, (int, float))
            or not math.isfinite(self.max_duration_seconds)
            or self.max_duration_seconds <= 0
        ):
            raise ValueError("max_duration_seconds must be finite and positive")


@dataclass(frozen=True)
class RequestReservation:
    reservation_id: int
    kind: str
    reserved_usd: Decimal
    input_tokens: int
    output_tokens: int
    component: str = "agent"
    prices: PriceCard | None = None


class ExperimentBudgetGuard:
    """Track requests and conservatively reserve provider list-price exposure."""

    def __init__(
        self,
        limits: ExperimentLimits,
        prices: PriceCard,
        *,
        clock: Callable[[], float] = time.monotonic,
        component_prices: dict[str, PriceCard] | None = None,
    ) -> None:
        self.limits = limits
        prices.validate_for_model(prices.model) if hasattr(prices, "validate_for_model") else None
        self.prices = prices
        self.component_prices = dict(component_prices or {})
        if "agent" not in self.component_prices:
            self.component_prices["agent"] = prices
        self._clock = clock
        self._started_at = self._read_clock()
        self._deadline = self._started_at + limits.max_duration_seconds
        self._requests_used = 0
        self._requests_by_component: dict[str, int] = {"agent": 0, "researcher": 0}
        self._estimated_cost_by_component: dict[str, Decimal] = {
            "agent": Decimal(0),
            "researcher": Decimal(0),
        }
        self._next_reservation_id = 1
        self._active: dict[int, RequestReservation] = {}
        self._retained: dict[int, RequestReservation] = {}
        self._unknown_billing_ids: set[int] = set()
        self._estimated_list_price_usd = Decimal(0)
        self._stop_reason: str | None = None

    @property
    def stopped(self) -> bool:
        return self._stop_reason is not None

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def requests_by_component(self) -> dict[str, int]:
        return dict(self._requests_by_component)

    @property
    def estimated_list_price_by_component(self) -> dict[str, Decimal]:
        return dict(self._estimated_cost_by_component)

    @property
    def remaining_budget_usd(self) -> Decimal:
        return max(Decimal(0), self.limits.budget_usd - self._exposure_usd())

    def remaining_seconds(self) -> float:
        if self.stopped:
            return 0.0
        return max(0.0, self._deadline - self._read_clock())

    def check_deadline(self) -> None:
        self._ensure_running()

    def reserve_token_count(
        self,
        *,
        component: str = "agent",
        prices: PriceCard | None = None,
    ) -> RequestReservation:
        card = prices or self.component_prices.get(component, self.prices)
        reserved_usd = self._input_cost(
            _INPUT_RESERVATION_MULTIPLIER * self.limits.max_input_tokens,
            prices=card,
        )
        return self._reserve(
            "token_count",
            reserved_usd,
            _INPUT_RESERVATION_MULTIPLIER * self.limits.max_input_tokens,
            0,
            component=component,
            prices=card,
        )

    def complete_token_count(self, reservation: RequestReservation) -> None:
        self._retain(
            reservation,
            unknown_billing=False,
            expected_kind="token_count",
        )

    def reserve_message(
        self,
        estimated_input_tokens: int,
        *,
        component: str = "agent",
        prices: PriceCard | None = None,
    ) -> RequestReservation:
        if type(estimated_input_tokens) is not int or estimated_input_tokens < 0:
            self._stop("invalid_input_estimate")
            raise BudgetLimitExceeded("invalid_input_estimate")
        if estimated_input_tokens > self.limits.max_input_tokens:
            self._stop("input_token_limit")
            raise BudgetLimitExceeded("input_token_limit")
        card = prices or self.component_prices.get(component, self.prices)
        input_reservation_tokens = _INPUT_RESERVATION_MULTIPLIER * estimated_input_tokens
        reserved_usd = self._input_cost(
            input_reservation_tokens,
            prices=card,
        ) + self._output_cost(
            self.limits.max_output_tokens,
            prices=card,
        )
        return self._reserve(
            "message",
            reserved_usd,
            input_reservation_tokens,
            self.limits.max_output_tokens,
            component=component,
            prices=card,
        )

    def settle_message(
        self,
        reservation: RequestReservation,
        usage: TokenUsage,
        *,
        prices: PriceCard | None = None,
    ) -> None:
        active = self._take_active(reservation, expected_kind="message")
        card = prices or active.prices or self.prices
        actual_input_tokens = (
            usage.uncached_input_tokens
            + usage.cache_write_5m_tokens
            + usage.cache_write_1h_tokens
            + usage.cache_read_tokens
        )
        actual_cost = estimate_cost_usd(usage, card)
        self._estimated_list_price_usd += actual_cost
        self._estimated_cost_by_component[active.component] = (
            self._estimated_cost_by_component.get(active.component, Decimal(0)) + actual_cost
        )

        if (
            actual_input_tokens > self.limits.max_input_tokens
            or usage.output_tokens > self.limits.max_output_tokens
        ):
            self._stop("token_limit_exceeded")
        elif actual_cost > active.reserved_usd:
            self._stop("reservation_exceeded")
        elif self._exposure_usd() > self.limits.budget_usd:
            self._stop("budget_overrun")

    def stop_unknown(self, reservation: RequestReservation, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        self._retain(reservation, unknown_billing=True)
        self._stop(f"unknown_billing:{reason}")

    def stop_unsent(self, reservation: RequestReservation, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        active = self._take_active(reservation)
        self._requests_used -= 1
        comp = active.component
        if comp in self._requests_by_component and self._requests_by_component[comp] > 0:
            self._requests_by_component[comp] -= 1
        self._stop(reason)

    def to_dict(self) -> dict[str, object]:
        retained = sum(
            (item.reserved_usd for item in self._retained.values()),
            Decimal(0),
        )
        active = sum(
            (item.reserved_usd for item in self._active.values()),
            Decimal(0),
        )
        exposure = self._estimated_list_price_usd + retained + active
        remaining = max(Decimal(0), self.limits.budget_usd - exposure)
        return {
            "budget_usd": str(self.limits.budget_usd),
            "max_requests": self.limits.max_requests,
            "requests_used": self._requests_used,
            "requests_by_component": dict(self._requests_by_component),
            "estimated_list_price_by_component": {
                k: str(v) for k, v in self._estimated_cost_by_component.items()
            },
            "max_input_tokens": self.limits.max_input_tokens,
            "max_output_tokens": self.limits.max_output_tokens,
            "max_retries": self.limits.max_retries,
            "max_duration_seconds": self.limits.max_duration_seconds,
            "estimated_list_price_usd": str(self._estimated_list_price_usd),
            "reserved_list_price_usd": str(retained + active),
            "remaining_budget_usd": str(remaining),
            "unknown_billing_requests": len(self._unknown_billing_ids),
            "stop_reason": self._stop_reason,
            "invoice_guaranteed": False,
        }

    def _reserve(
        self,
        kind: str,
        reserved_usd: Decimal,
        input_tokens: int,
        output_tokens: int,
        *,
        component: str = "agent",
        prices: PriceCard | None = None,
    ) -> RequestReservation:
        self._ensure_running()
        if self._requests_used >= self.limits.max_requests:
            self._stop("request_limit")
            raise BudgetLimitExceeded("request_limit")
        if self._exposure_usd() + reserved_usd > self.limits.budget_usd:
            self._stop("budget_limit")
            raise BudgetLimitExceeded("budget_limit")

        reservation = RequestReservation(
            self._next_reservation_id,
            kind,
            reserved_usd,
            input_tokens,
            output_tokens,
            component=component,
            prices=prices,
        )
        self._next_reservation_id += 1
        self._requests_used += 1
        self._requests_by_component[component] = (
            self._requests_by_component.get(component, 0) + 1
        )
        self._active[reservation.reservation_id] = reservation
        return reservation

    def _retain(
        self,
        reservation: RequestReservation,
        *,
        unknown_billing: bool,
        expected_kind: str | None = None,
    ) -> None:
        active = self._take_active(reservation, expected_kind=expected_kind)
        self._retained[active.reservation_id] = active
        if unknown_billing:
            self._unknown_billing_ids.add(active.reservation_id)

    def _take_active(
        self,
        reservation: RequestReservation,
        *,
        expected_kind: str | None = None,
    ) -> RequestReservation:
        active = self._active.get(reservation.reservation_id)
        if active != reservation:
            raise ValueError("reservation is not active")
        if expected_kind is not None and active.kind != expected_kind:
            raise ValueError(f"reservation kind must be {expected_kind}")
        del self._active[active.reservation_id]
        return active

    def _ensure_running(self) -> None:
        if self.stopped:
            raise BudgetLimitExceeded(self._stop_reason or "stopped")
        if self._deadline - self._read_clock() <= 0:
            self._stop("duration_limit")
            raise BudgetLimitExceeded("duration_limit")

    def _read_clock(self) -> float:
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("clock must return a finite number")
        return float(value)

    def _input_cost(self, tokens: int, prices: PriceCard | None = None) -> Decimal:
        card = prices or self.prices
        return Decimal(tokens) * card.uncached_input_usd_per_million / _MILLION

    def _output_cost(self, tokens: int, prices: PriceCard | None = None) -> Decimal:
        card = prices or self.prices
        return Decimal(tokens) * card.output_usd_per_million / _MILLION

    def _exposure_usd(self) -> Decimal:
        return (
            self._estimated_list_price_usd
            + sum(
                (item.reserved_usd for item in self._retained.values()),
                Decimal(0),
            )
            + sum(
                (item.reserved_usd for item in self._active.values()),
                Decimal(0),
            )
        )

    def _stop(self, reason: str) -> None:
        if self._stop_reason is None:
            self._stop_reason = reason
