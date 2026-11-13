"""Explicit accounting for optimization lifecycle costs and unknowns."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal

from .usage import PriceCard, TokenUsage, estimate_cost_usd

_CATEGORIES = ("environment_initialization", "indexing", "optimization_agent", "validation", "ongoing")


@dataclass
class _CategoryLedger:
    status: str
    reason: str | None = None
    durations_ms: float = 0.0
    costs_usd: list[Decimal | None] = field(default_factory=list)
    attempts: int = 0
    failures: int = 0
    timeouts: int = 0


class OptimizationCostLedger:
    """Track measured lifecycle items; missing prices and usage remain unknown."""

    def __init__(self) -> None:
        self._categories = {
            category: _CategoryLedger("unknown") for category in _CATEGORIES
        }

    def record_local(
        self,
        category: str,
        duration_ms: float,
        usd_per_hour: Decimal | None,
        *,
        outcome: str = "success",
    ) -> None:
        self._check_category(category)
        _validate_duration(duration_ms)
        if not outcome.strip():
            raise ValueError("outcome must be non-empty")
        if usd_per_hour is not None and (
            not isinstance(usd_per_hour, Decimal)
            or not usd_per_hour.is_finite()
            or usd_per_hour < 0
        ):
            raise ValueError("usd_per_hour must be a finite non-negative Decimal or None")
        cost = (
            Decimal(str(duration_ms)) * usd_per_hour / Decimal(3_600_000)
            if usd_per_hour is not None
            else None
        )
        entry = self._categories[category]
        if entry.status == "not_applicable":
            raise ValueError(f"{category} was already marked not applicable")
        entry.status = "measured"
        entry.reason = None
        entry.durations_ms += duration_ms
        entry.costs_usd.append(cost)
        if outcome != "success":
            entry.failures += 1

    def record_api_attempt(
        self,
        category: str,
        *,
        usage: TokenUsage | None,
        prices: PriceCard,
        outcome: str,
        duration_ms: float,
        timed_out: bool,
    ) -> None:
        self._check_category(category)
        _validate_duration(duration_ms)
        if not outcome.strip():
            raise ValueError("outcome must be non-empty")
        if type(timed_out) is not bool:
            raise TypeError("timed_out must be a boolean")
        entry = self._categories[category]
        if entry.status == "not_applicable":
            raise ValueError(f"{category} was already marked not applicable")
        entry.status = "measured"
        entry.reason = None
        entry.durations_ms += duration_ms
        entry.attempts += 1
        if outcome != "success":
            entry.failures += 1
        if timed_out:
            entry.timeouts += 1
        entry.costs_usd.append(estimate_cost_usd(usage, prices) if usage is not None else None)

    def mark_not_applicable(self, category: str, reason: str) -> None:
        self._check_category(category)
        if not reason.strip():
            raise ValueError("not-applicable reason must be non-empty")
        entry = self._categories[category]
        if entry.status == "measured":
            raise ValueError(f"{category} already has measured entries")
        entry.status = "not_applicable"
        entry.reason = reason

    @property
    def complete(self) -> bool:
        return all(
            entry.status == "not_applicable"
            or (
                entry.status == "measured"
                and bool(entry.costs_usd)
                and all(cost is not None for cost in entry.costs_usd)
            )
            for entry in self._categories.values()
        )

    @property
    def total_usd(self) -> Decimal | None:
        if not self.complete:
            return None
        return sum(
            (
                cost
                for entry in self._categories.values()
                for cost in entry.costs_usd
                if cost is not None
            ),
            Decimal(0),
        )

    @property
    def attempts(self) -> int:
        return sum(entry.attempts for entry in self._categories.values())

    @property
    def failures(self) -> int:
        return sum(entry.failures for entry in self._categories.values())

    @property
    def timeouts(self) -> int:
        return sum(entry.timeouts for entry in self._categories.values())

    def to_dict(self) -> dict[str, object]:
        categories: dict[str, object] = {}
        for category, entry in self._categories.items():
            category_cost = (
                sum(
                    (cost for cost in entry.costs_usd if cost is not None),
                    Decimal(0),
                )
                if entry.costs_usd and all(cost is not None for cost in entry.costs_usd)
                else None
            )
            categories[category] = {
                "status": entry.status,
                "reason": entry.reason,
                "duration_ms": entry.durations_ms if entry.status == "measured" else None,
                "attempts": entry.attempts,
                "failures": entry.failures,
                "timeouts": entry.timeouts,
                "usage_complete": (
                    all(cost is not None for cost in entry.costs_usd)
                    if entry.status == "measured"
                    else entry.status == "not_applicable"
                ),
                "estimated_usd": str(category_cost) if category_cost is not None else None,
            }
        return {
            "complete": self.complete,
            "total_usd": str(self.total_usd) if self.total_usd is not None else None,
            "categories": categories,
        }

    def _check_category(self, category: str) -> None:
        if category not in _CATEGORIES:
            raise ValueError(f"unsupported optimization cost category: {category}")


def _validate_duration(duration_ms: float) -> None:
    if (
        isinstance(duration_ms, bool)
        or not isinstance(duration_ms, (int, float))
        or not math.isfinite(duration_ms)
        or duration_ms < 0
    ):
        raise ValueError("duration_ms must be finite and non-negative")
