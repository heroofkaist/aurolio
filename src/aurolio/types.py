"""The provider-independent contract for Aurolio's execution adapter."""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from math import isfinite
from typing import Generic, TypeVar

Value = TypeVar("Value")


class Strategy(StrEnum):
    CONTEXT = "context"
    CACHE = "cache"
    TOOLS = "tools"
    NAVIGATION = "navigation"
    EXPERIENCE = "experience"
    ENVIRONMENT = "environment"
    MODEL = "model"


@dataclass(frozen=True)
class ContextBlock:
    text: str
    pinned: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    schema_json: str


@dataclass(frozen=True)
class AgentRequest:
    task: str
    workspace: str
    workload: str
    revision: str
    model: str
    context: tuple[ContextBlock, ...] = ()
    tools: tuple[Tool, ...] = ()
    allowed_models: tuple[str, ...] = ()
    navigation_hint: str = ""
    environment_hint: str = ""
    cache_namespace: str = ""
    cache_key: str | None = None

    def __post_init__(self) -> None:
        if not all(
            value.strip() and len(value) <= 200
            for value in (self.workspace, self.workload, self.revision, self.model)
        ):
            raise ValueError("Workspace, workload, revision and model require short stable IDs")

    @property
    def scope(self) -> tuple[str, str, str, str]:
        return self.workspace, self.workload, self.revision, self.model


@dataclass(frozen=True)
class Measurement:
    """Measured fully loaded cost, including the portion attributed to optimization."""

    success: bool
    cost_usd: Decimal
    overhead_usd: Decimal = Decimal(0)
    tokens: int = 0
    elapsed_ms: float = 0

    def __post_init__(self) -> None:
        if type(self.success) is not bool:
            raise ValueError("Success must come from a boolean grader result")
        for cost in (self.cost_usd, self.overhead_usd):
            if not isinstance(cost, Decimal) or not cost.is_finite() or cost < 0:
                raise ValueError("Costs must be finite non-negative Decimals")
        if self.overhead_usd > self.cost_usd:
            raise ValueError("Optimization overhead is part of the total cost")
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("Tokens must be a non-negative integer")
        if not isfinite(self.elapsed_ms) or self.elapsed_ms < 0:
            raise ValueError("Elapsed time must be finite and non-negative")


@dataclass(frozen=True)
class Outcome(Generic[Value]):
    value: Value
    measurement: Measurement


@dataclass(frozen=True)
class Pair:
    """Baseline and treatment for the same held-out task, graded identically."""

    task_id: str
    baseline: Measurement
    treatment: Measurement

    def __post_init__(self) -> None:
        if not self.task_id.strip() or len(self.task_id) > 200:
            raise ValueError("Paired tasks need a short stable identifier")


@dataclass(frozen=True)
class RunResult(Generic[Value]):
    outcome: Outcome[Value]
    strategy: Strategy | None
    rolled_back: bool
    total_cost_usd: Decimal
    total_tokens: int
    elapsed_ms: float
    gate_ms: float
