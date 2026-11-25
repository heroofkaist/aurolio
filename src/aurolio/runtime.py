"""Apply individually qualified interventions to an existing agent adapter."""

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .storage import SCHEMA, connect, evaluation_lock, read_activity
from .types import (
    AgentRequest,
    ContextBlock,
    Measurement,
    Outcome,
    Pair,
    RunResult,
    Strategy,
    Value,
)

_SCOPE = "workspace = ? AND workload = ? AND revision = ? AND model = ?"
_EVIDENCE_WINDOW = 100
_MINIMUM_PAIRS = 5
_MINIMUM_SAVINGS = Decimal("0.05")
_MAXIMUM_OVERHEAD = Decimal("0.03")
_MAXIMUM_HINT_CHARS = 600


def _deduplicate_context(blocks: tuple[ContextBlock, ...]) -> tuple[ContextBlock, ...]:
    seen = set()
    kept = []
    for block in blocks:
        if block.pinned or block.text not in seen:
            kept.append(block)
        # A pinned occurrence cannot make a later unpinned occurrence redundant.
        if not block.pinned:
            seen.add(block.text)
    return tuple(kept)


def _cache_key(request: AgentRequest) -> str | None:
    if not request.cache_namespace or request.cache_key:
        return request.cache_key
    prefix = []
    for block in request.context:
        if not block.pinned:
            break
        prefix.append(block.text)
    if not prefix:
        return None
    identity = json.dumps([request.scope, prefix], ensure_ascii=True)
    return request.cache_namespace + ":" + sha256(identity.encode()).hexdigest()


def _candidate(
    request: AgentRequest, strategy: Strategy, target: str, experience: str,
) -> AgentRequest:
    match strategy:
        case Strategy.CONTEXT:
            return replace(request, context=_deduplicate_context(request.context))
        case Strategy.TOOLS:
            return replace(request, tools=tuple(dict.fromkeys(request.tools)))
        case Strategy.CACHE:
            return replace(request, cache_key=_cache_key(request))
        case Strategy.MODEL:
            return replace(request, model=target)
        case Strategy.NAVIGATION | Strategy.ENVIRONMENT | Strategy.EXPERIENCE:
            hint = {
                Strategy.NAVIGATION: request.navigation_hint,
                Strategy.ENVIRONMENT: request.environment_hint,
                Strategy.EXPERIENCE: experience,
            }[strategy].strip()
            if 0 < len(hint) <= _MAXIMUM_HINT_CHARS:
                return replace(request, context=(*request.context, ContextBlock(hint)))
    return request


def _targets(request: AgentRequest, strategy: Strategy, experience: str) -> tuple[str, ...]:
    if strategy is Strategy.MODEL:
        return tuple(dict.fromkeys(
            model for model in request.allowed_models
            if model.strip() and model != request.model and len(model) <= 200
        ))
    if strategy is Strategy.EXPERIENCE:
        return (sha256(experience.encode()).hexdigest(),) if experience else ()
    return ("",)


def _saving(rows: list, gate_cost: Decimal = Decimal(0)) -> Decimal:
    if len(rows) < _MINIMUM_PAIRS or any(row["base_ok"] > row["new_ok"] for row in rows):
        return Decimal(0)
    base_passes = sum(row["base_ok"] for row in rows)
    if not base_passes:
        return Decimal(0)
    new_passes = sum(row["new_ok"] for row in rows)
    base_cost = sum(Decimal(row["base_cost"]) for row in rows)
    gate_total = len(rows) * gate_cost
    new_cost = sum(Decimal(row["new_cost"]) for row in rows) + gate_total
    overhead = sum(Decimal(row["overhead"]) for row in rows) + gate_total
    if not base_cost or overhead > new_cost * _MAXIMUM_OVERHEAD:
        return Decimal(0)
    return 1 - (new_cost * base_passes) / (base_cost * new_passes)


class Aurolio:
    """Use a local evidence store to optimize any agent implementing the adapter contract."""

    def __init__(self, path: Path | str, *, gate_cost_per_second_usd: Decimal = Decimal(0)):
        if (
            not isinstance(gate_cost_per_second_usd, Decimal)
            or not gate_cost_per_second_usd.is_finite()
            or gate_cost_per_second_usd < 0
        ):
            raise ValueError("Gate cost per second must be a finite non-negative Decimal")
        self._gate_cost_per_second_usd = gate_cost_per_second_usd
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self.path) as connection:
            connection.executescript(SCHEMA)

    def record_pair(
        self, request: AgentRequest, strategy: Strategy, pair: Pair, *, target_model: str | None = None,
    ) -> None:
        """Import one pair from an explicitly run controlled evaluation."""
        with evaluation_lock(self.path):
            with connect(self.path, read_only=True) as connection:
                note = self._experience(connection, request)
            target = self._target(request, strategy, target_model, note)
            if _candidate(request, strategy, target, note) == request:
                raise ValueError("This strategy does not change the adapter input")
            self._record_pair(request, strategy, pair, target)

    def evaluate_pair(
        self,
        request: AgentRequest,
        strategy: Strategy,
        task_id: str,
        adapter: Callable[[AgentRequest], Outcome[Value]],
        *,
        target_model: str | None = None,
        treatment_first: bool = False,
    ) -> Pair:
        """Execute both arms on an isolated evaluation task using the caller's grader."""
        if not task_id.strip() or len(task_id) > 200:
            raise ValueError("Paired tasks need a short stable identifier")
        with evaluation_lock(self.path):
            return self._evaluate_pair(request, strategy, task_id, adapter, target_model, treatment_first)

    def _evaluate_pair(
        self, request: AgentRequest, strategy: Strategy, task_id: str,
        adapter: Callable[[AgentRequest], Outcome[Value]],
        target_model: str | None, treatment_first: bool,
    ) -> Pair:
        with connect(self.path, read_only=True) as connection:
            connection.execute("BEGIN")
            note = self._experience(connection, request)
            target = self._target(request, strategy, target_model, note)
            existing = connection.execute(
                f"SELECT 1 FROM treatment WHERE {_SCOPE} AND strategy = ? AND target = ? AND task_id = ?",
                (*request.scope, strategy.value, target, task_id),
            ).fetchone()
            previous = connection.execute(
                f"""SELECT success, cost, overhead, tokens, elapsed_ms FROM baseline
                    WHERE {_SCOPE} AND task_id = ?""", (*request.scope, task_id),
            ).fetchone()
        if existing is not None:
            raise ValueError("Pair already exists for this intervention")
        candidate = _candidate(request, strategy, target, note)
        if candidate == request:
            raise ValueError("This strategy does not change the adapter input")
        if previous is not None:
            baseline = Measurement(
                bool(previous["success"]), Decimal(previous["cost"]),
                Decimal(previous["overhead"]), previous["tokens"], previous["elapsed_ms"],
            )
            treatment = adapter(candidate).measurement
        elif treatment_first:
            treatment = adapter(candidate).measurement
            baseline = adapter(request).measurement
        else:
            baseline = adapter(request).measurement
            treatment = adapter(candidate).measurement
        pair = Pair(task_id, baseline, treatment)
        self._record_pair(request, strategy, pair, target)
        return pair

    @staticmethod
    def _target(
        request: AgentRequest, strategy: Strategy, target_model: str | None, note: str,
    ) -> str:
        if not isinstance(strategy, Strategy):
            raise TypeError("Strategy must be a Strategy")
        targets = _targets(request, strategy, note)
        if strategy is Strategy.EXPERIENCE:
            if target_model is not None or not targets:
                raise ValueError("Experience must be configured and does not accept a target model")
            return targets[0]
        target = target_model or ""
        if target not in targets:
            raise ValueError("Target model must be an allowed alternate for the model strategy")
        return target

    def _record_pair(
        self, request: AgentRequest, strategy: Strategy, pair: Pair, target: str,
    ) -> None:
        key = (*request.scope, pair.task_id)
        baseline = pair.baseline
        treatment = pair.treatment
        with connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                f"SELECT success, cost FROM baseline WHERE {_SCOPE} AND task_id = ?", key,
            ).fetchone()
            if existing is None:
                connection.execute(
                    "INSERT INTO baseline VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (*key, int(baseline.success), str(baseline.cost_usd), str(baseline.overhead_usd),
                     baseline.tokens, baseline.elapsed_ms),
                )
            elif existing["success"] != baseline.success or Decimal(existing["cost"]) != baseline.cost_usd:
                raise ValueError("Paired strategies must share the same baseline")
            inserted = connection.execute(
                "INSERT OR IGNORE INTO treatment VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*key, strategy.value, target, int(treatment.success),
                 str(treatment.cost_usd), str(treatment.overhead_usd)),
            )
            if not inserted.rowcount:
                raise ValueError("Pair already exists for this intervention")

    def remember(self, request: AgentRequest, note: str, verified: Measurement) -> None:
        """Store an explicitly approved, verified note in the request's scope."""
        note = note.strip()
        if not verified.success or not 0 < len(note) <= _MAXIMUM_HINT_CHARS:
            raise ValueError("Experience requires a verified success and a bounded note")
        with connect(self.path) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO experience VALUES (?, ?, ?, ?, ?)", (*request.scope, note),
            )

    def activity(self) -> list[dict]:
        return read_activity(self.path)

    @staticmethod
    def _experience(connection, request: AgentRequest) -> str:
        row = connection.execute(
            f"SELECT content FROM experience WHERE {_SCOPE}", request.scope,
        ).fetchone()
        return row["content"] if row else ""

    def _select(
        self, request: AgentRequest, strategies: Iterable[Strategy], start: float,
    ) -> tuple[AgentRequest, Strategy | None, str]:
        eligible = []
        with connect(self.path, read_only=True) as connection:
            connection.execute("BEGIN")
            experience = self._experience(connection, request)
            for strategy in strategies:
                for target in _targets(request, strategy, experience):
                    rows = connection.execute(
                        f"""SELECT b.success AS base_ok, b.cost AS base_cost,
                                   t.success AS new_ok, t.cost AS new_cost, t.overhead
                            FROM treatment t
                            JOIN baseline b USING (workspace, workload, revision, model, task_id)
                            WHERE t.rowid IN (
                                SELECT rowid FROM treatment WHERE {_SCOPE}
                                AND strategy = ? AND target = ?
                                ORDER BY rowid DESC LIMIT ?
                            )
                            AND NOT EXISTS (
                                SELECT 1 FROM quarantine WHERE {_SCOPE}
                                AND strategy = ? AND target = ?
                            )""",
                        (*request.scope, strategy.value, target, _EVIDENCE_WINDOW,
                         *request.scope, strategy.value, target),
                    ).fetchall()
                    if _saving(rows) >= _MINIMUM_SAVINGS:
                        candidate = _candidate(request, strategy, target, experience)
                        if candidate != request:
                            eligible.append((candidate, strategy, target, rows))
        gate_cost = self._gate_cost(perf_counter() - start)
        best = Decimal(0)
        selected = (request, None, "")
        for candidate, strategy, target, rows in eligible:
            saving = _saving(rows, gate_cost)
            if saving >= _MINIMUM_SAVINGS and saving > best:
                best = saving
                selected = (candidate, strategy, target)
        return selected

    def _gate_cost(self, seconds: float) -> Decimal:
        return Decimal(str(seconds)) * self._gate_cost_per_second_usd

    def _quarantine(self, request: AgentRequest, strategy: Strategy, target: str) -> None:
        with connect(self.path) as connection:
            connection.execute(
                "INSERT OR IGNORE INTO quarantine VALUES (?, ?, ?, ?, ?, ?)",
                (*request.scope, strategy.value, target),
            )

    def _log_activity(
        self, workload: str, strategy: Strategy | None, *, success: bool,
        total: Decimal, overhead: Decimal, tokens: int, elapsed_ms: float, gate_ms: float,
        rolled_back: bool, cost_complete: bool,
    ) -> None:
        with connect(self.path) as connection:
            connection.execute(
                """INSERT INTO activity
                   (workload, strategy, success, cost_usd, overhead_usd, tokens,
                    elapsed_ms, gate_ms, rolled_back, cost_complete)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (workload, strategy.value if strategy else "baseline", success,
                 str(total), str(overhead), tokens, elapsed_ms, gate_ms, rolled_back, cost_complete),
            )

    def run(
        self, request: AgentRequest, adapter: Callable[[AgentRequest], Outcome[Value]],
        *, strategies: Iterable[Strategy] = tuple(Strategy), replay_safe: bool = False,
    ) -> RunResult[Value]:
        """Execute once, with a baseline retry only for a caller-approved replay."""
        start = perf_counter()
        candidate, strategy, target = self._select(request, strategies, start)
        gate_ms = (perf_counter() - start) * 1000
        gate_cost = self._gate_cost(gate_ms / 1000)
        total = gate_cost
        overhead = gate_cost
        tokens = 0
        rolled_back = False
        active_request = candidate
        while True:
            try:
                result = adapter(active_request)
                measured = result.measurement
            except Exception as error:
                try:
                    if strategy is not None and not rolled_back:
                        self._quarantine(request, strategy, target)
                    self._log_activity(
                        request.workload, strategy, success=False, total=total, overhead=overhead,
                        tokens=tokens, elapsed_ms=(perf_counter() - start) * 1000, gate_ms=gate_ms,
                        rolled_back=rolled_back, cost_complete=False,
                    )
                except sqlite3.Error:
                    error.add_note("Aurolio could not persist this failed run")
                raise
            total += measured.cost_usd
            overhead += measured.overhead_usd
            tokens += measured.tokens
            if strategy is None or rolled_back or measured.success:
                break
            self._quarantine(request, strategy, target)
            if not replay_safe:
                break
            active_request = request
            rolled_back = True
        elapsed_ms = (perf_counter() - start) * 1000
        self._log_activity(
            request.workload, strategy, success=measured.success, total=total, overhead=overhead,
            tokens=tokens, elapsed_ms=elapsed_ms, gate_ms=gate_ms, rolled_back=rolled_back,
            cost_complete=True,
        )
        return RunResult(result, strategy, rolled_back, total, tokens, elapsed_ms, gate_ms)
