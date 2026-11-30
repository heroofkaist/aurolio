"""Failure diagnosis for recorded coding-agent runs (Stage 11B).

Reads the ``runs.jsonl`` of an evidence bundle and summarises, per condition,
why attempts failed: tool-argument aborts, turn limits, recovery turns, repeated
actions, and (for runs recorded with the Stage 11B reliability layer) repairs and
typed tool-error categories. It reads only recorded fields and never re-runs a
model, so it can be used on any historical bundle.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def load_runs(path: Path) -> list[dict[str, Any]]:
    """Load run records from a ``runs.jsonl`` file or an evidence bundle directory."""
    file = path / "runs.jsonl" if path.is_dir() else path
    runs = []
    with file.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError(f"line {number} is not a JSON object")
            runs.append(record)
    return runs


def _longest_streak(tools: list[str]) -> tuple[str | None, int]:
    best_tool, best, current_tool, current = None, 0, None, 0
    for tool in tools:
        current = current + 1 if tool == current_tool else 1
        current_tool = tool
        if current > best:
            best_tool, best = tool, current
    return best_tool, best


def diagnose_runs(runs: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    by_condition: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for run in runs:
        by_condition[str(run.get("condition", "unknown"))].append(run)

    conditions: dict[str, Any] = {}
    for condition, items in sorted(by_condition.items()):
        failures = Counter(str(r.get("failure_reason")) for r in items if not r.get("success"))
        recovery = Counter()
        streaks = Counter()
        error_categories: Counter[str] = Counter()
        for run in items:
            turns = run.get("turn_diagnostics") or []
            for turn in turns:
                if turn.get("is_recovery") and turn.get("recovery_for"):
                    recovery[str(turn["recovery_for"])] += 1
            tools = [",".join(t.get("tool_names") or []) or "<no tool>" for t in turns]
            tool, length = _longest_streak(tools)
            if tool is not None and length >= 3:
                streaks[tool] += 1
            for category, count in (run.get("tool_error_categories") or {}).items():
                error_categories[str(category)] += int(count)
        successes = sum(1 for r in items if r.get("success"))
        tool_calls = sum(int(r.get("tool_calls") or 0) for r in items)
        failed_calls = sum(int(r.get("failed_tool_calls") or 0) for r in items)
        conditions[condition] = {
            "attempts": len(items),
            "successes": successes,
            "failure_reasons": dict(failures.most_common()),
            "tool_calls": tool_calls,
            "failed_tool_calls": failed_calls,
            "failed_tool_call_rate": round(failed_calls / tool_calls, 4) if tool_calls else None,
            "recovery_turns": dict(recovery.most_common()),
            "runs_with_repeated_action_streak": dict(streaks.most_common()),
            "reliability_layer_runs": sum(1 for r in items if r.get("tool_reliability")),
            "tool_call_repairs": sum(int(r.get("tool_call_repairs") or 0) for r in items),
            "blocked_repeat_calls": sum(int(r.get("blocked_repeat_calls") or 0) for r in items),
            "tool_error_categories": dict(error_categories.most_common()),
        }

    total = sum(c["attempts"] for c in conditions.values())
    aborted = sum(c["failure_reasons"].get("invalid_tool_arguments", 0) for c in conditions.values())
    return {
        "attempts": total,
        "invalid_tool_argument_aborts": aborted,
        "conditions": conditions,
        "note": (
            "Typed tool-error categories are only available for runs recorded with the Stage 11B "
            "reliability layer; older bundles report failure reasons and recovery turns only."
        ),
    }
