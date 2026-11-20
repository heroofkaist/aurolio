"""Adaptive Navigation Recovery Gate: Triggered, Bounded, Evidence-Driven.

Architectural Guarantees:
1. Zero Proactive Interference: During NORMAL execution, the gate is completely passive.
   Zero model prompt modifications, zero token overhead, zero background inference.
2. Complete Benchmark Metadata Isolation: The gate accepts NO ground-truth benchmark signals
   (target_file, failing_test_name, test_command, reference_fix, or grader metadata).
3. Observable Signal Gating: Intervenes ONLY when observable navigation failures occur
   (e.g. FileNotFoundError on read_file, repeated identical unsuccessful searches).
4. Strict Engineering Caps: At most one bounded intervention per task, with a hard output
   length cap (~256 tokens / ~1,000 characters).
5. Deterministic, Model-Agnostic Ranking: Operates without LLM inference, paid embeddings,
   or external API dependencies.
"""
from __future__ import annotations

import ast
import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Pattern to extract meaningful search tokens from natural language descriptions
_IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")

# Stop words to ignore during task description keyword extraction
_STOP_WORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "where",
    "when", "should", "could", "would", "must", "will", "does", "currently",
    "not", "none", "true", "false", "raise", "raises", "raising", "error",
    "exception", "locate", "update", "fix", "inspect", "codebase", "repository",
    "function", "class", "module", "file", "method", "test", "tests",
    "return", "returns", "value", "values", "valid", "invalid", "argument",
    "arguments", "parameter", "parameters", "before", "after", "instead",
})


class AdaptiveGateState(str, Enum):
    """Deterministic lifecycle states for the Adaptive Navigation Gate."""
    NORMAL = "NORMAL"
    NAVIGATION_FAILURE_OBSERVED = "NAVIGATION_FAILURE_OBSERVED"
    RECOVERY_OFFERED = "RECOVERY_OFFERED"
    RECOVERY_CONSUMED = "RECOVERY_CONSUMED"
    DISABLED = "DISABLED"


class AdaptiveStrategy(str, Enum):
    """Supported recovery generation strategies."""
    NONE = "none"
    MINIMAL_ERROR_HINT = "minimal_error_hint"
    CONTEXTUAL_RETRIEVAL = "deterministic_contextual_retrieval"


@dataclass(frozen=True)
class AdaptiveRecoveryIntervention:
    """Immutable audit record of a navigation recovery intervention."""
    turn_index: int
    trigger_reason: str
    attempted_target: str
    strategy: str
    offered_hint: str
    suggested_paths: tuple[str, ...]
    overhead_ms: float
    token_estimate: int


class AdaptiveNavigationGate:
    """Minimal, deterministic, model-independent adaptive navigation recovery gate.

    Monitors tool execution events for observable navigation failures. When triggered,
    generates a bounded, factual hint of genuinely existing source paths.
    """

    def __init__(
        self,
        workspace_root: Path,
        *,
        strategy: AdaptiveStrategy | str = AdaptiveStrategy.NONE,
        max_interventions: int = 1,
        allowed_source_prefixes: Sequence[str] | None = None,
        task_description: str = "",
        max_token_budget: int = 256,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        if isinstance(strategy, str):
            try:
                self._strategy = AdaptiveStrategy(strategy)
            except ValueError:
                self._strategy = AdaptiveStrategy.NONE
        else:
            self._strategy = strategy

        self._max_interventions = max_interventions
        self._allowed_source_prefixes = tuple(
            p.strip().strip("/") for p in (allowed_source_prefixes or ()) if p.strip()
        )
        self._task_description = task_description
        self._max_token_budget = max_token_budget

        self._state = AdaptiveGateState.NORMAL if self._strategy != AdaptiveStrategy.NONE else AdaptiveGateState.DISABLED
        self._interventions_count = 0
        self._history: list[AdaptiveRecoveryIntervention] = []
        self._total_overhead_ms = 0.0
        self._last_searches: list[str] = []
        self._consecutive_search_count = 0

    @property
    def state(self) -> AdaptiveGateState:
        return self._state

    @property
    def strategy(self) -> AdaptiveStrategy:
        return self._strategy

    @property
    def interventions_count(self) -> int:
        return self._interventions_count

    @property
    def total_overhead_ms(self) -> float:
        return round(self._total_overhead_ms, 3)

    @property
    def history(self) -> tuple[AdaptiveRecoveryIntervention, ...]:
        return tuple(self._history)

    def _resolve_safe_path(self, rel_path: str) -> Path | None:
        """Resolve path strictly within workspace_root, rejecting symlinks and traversal."""
        try:
            norm_rel = rel_path.strip().lstrip("/")
            candidate = (self.workspace_root / norm_rel).resolve()
            candidate.relative_to(self.workspace_root)
            if candidate.is_symlink():
                return None
            return candidate
        except (ValueError, OSError):
            return None

    def _get_candidate_source_files(self) -> list[str]:
        """Discover legitimate, non-test source files in workspace root."""
        candidates: list[str] = []
        if not self.workspace_root.is_dir():
            return []

        for root, dirs, files in os.walk(self.workspace_root):
            # Prune hidden dirs, git, caches, and test directories
            dirs[:] = [
                d for d in dirs
                if not d.startswith(".")
                and d != "__pycache__"
                and d not in ("tests", "test", "testing")
            ]
            for f in sorted(files):
                if not f.endswith(".py") or f.startswith("."):
                    continue
                fpath = Path(root) / f
                if fpath.is_symlink():
                    continue
                try:
                    rel = fpath.relative_to(self.workspace_root).as_posix()
                except ValueError:
                    continue

                # Exclude test files
                if "/tests/" in f"/{rel}/" or "/test/" in f"/{rel}/" or f.startswith("test_") or f.endswith("_test.py"):
                    continue

                # Filter by allowed prefixes if configured
                if self._allowed_source_prefixes and not any(
                    rel == p or rel.startswith(p + "/") for p in self._allowed_source_prefixes
                ):
                    continue

                candidates.append(rel)

        return sorted(candidates)

    def _generate_minimal_error_hint(self, attempted_path: str) -> tuple[str, tuple[str, ...]]:
        """Arm B: Generate a short list of real nearby source paths."""
        candidates = self._get_candidate_source_files()
        if not candidates:
            return f"Hint: File '{attempted_path}' not found. No source files discovered.", ()

        # Group by package / directory matching attempted path
        norm_attempt = attempted_path.strip().lstrip("/").replace("\\", "/")
        attempt_parts = [p.lower() for p in norm_attempt.split("/") if p]
        attempt_dir = attempt_parts[0] if len(attempt_parts) > 1 else ""
        attempt_stem = Path(norm_attempt).stem.lower()

        # Prioritize candidates in same directory or with matching stem
        scored: list[tuple[int, str]] = []
        for c in candidates:
            c_stem = Path(c).stem.lower()
            c_dir = c.split("/")[0] if "/" in c else ""
            score = 0
            # Directory match or attempted path references directory
            if c_dir and (c_dir == attempt_dir or c_dir in attempt_parts or attempt_stem == c_dir):
                score += 5
            if attempt_stem and (attempt_stem in c_stem or c_stem in attempt_stem):
                score += 2
            scored.append((-score, c))

        scored.sort()
        # Include relevant nearby candidates (up to 20 files, easily fitting under 1000 chars)
        matched_candidates = [c for s, c in scored if s < 0]
        if matched_candidates:
            selected = tuple(matched_candidates[:20])
        else:
            selected = tuple(c for _, c in scored[:20])
        files_str = ", ".join(selected)
        hint = f"Hint: File not found: '{attempted_path}'. Existing source modules in repository: {files_str}. Please inspect with read_file."
        # Enforce strict length cap (~256 tokens / ~1000 chars)
        if len(hint) > 1000:
            hint = hint[:997] + "..."
        return hint, selected

    def _generate_contextual_retrieval_hint(self, attempted_path: str) -> tuple[str, tuple[str, ...]]:
        """Arm C: Deterministically rank up to 3 candidate files based on description, filename, and AST symbols."""
        candidates = self._get_candidate_source_files()
        if not candidates:
            return f"Hint: File '{attempted_path}' not found. No source files discovered.", ()

        # 1. Extract keyword tokens from public task description
        desc_tokens: set[str] = set()
        for word in _IDENTIFIER_PATTERN.findall(self._task_description.lower()):
            if word not in _STOP_WORDS and len(word) >= 3:
                desc_tokens.add(word)

        norm_attempt = attempted_path.strip().lstrip("/").replace("\\", "/")
        attempt_stem = Path(norm_attempt).stem.lower()
        attempt_parts = [p.lower() for p in norm_attempt.split("/") if p]

        # 2. Score each candidate file deterministically
        candidate_scores: list[tuple[float, str, list[str]]] = []

        for rel_path in candidates:
            full_path = self.workspace_root / rel_path
            score = 0.0
            matching_symbols: list[str] = []

            # Feature A: Path / Stem overlap with attempted path
            c_stem = Path(rel_path).stem.lower()
            if attempt_stem and attempt_stem == c_stem:
                score += 15.0
            elif attempt_stem and (attempt_stem in c_stem or c_stem in attempt_stem):
                score += 8.0

            for p in attempt_parts:
                if p in rel_path.lower():
                    score += 5.0

            # Feature B: Path / Stem overlap with task description tokens
            if c_stem in desc_tokens:
                score += 12.0

            # Feature C: AST Symbol extraction & matching
            try:
                content = full_path.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(content, filename=rel_path)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        sym_name = node.name
                        sym_lower = sym_name.lower()
                        # Exact symbol match with task description
                        if sym_lower in desc_tokens:
                            score += 25.0
                            if sym_name not in matching_symbols:
                                matching_symbols.append(sym_name)
                        # Partial symbol match
                        elif any(token in sym_lower for token in desc_tokens):
                            score += 5.0
                            if sym_name not in matching_symbols and len(matching_symbols) < 3:
                                matching_symbols.append(sym_name)
            except (SyntaxError, OSError):
                pass

            candidate_scores.append((-score, rel_path, matching_symbols[:3]))

        # Deterministic sorting: highest score first, tie-break by relative path
        candidate_scores.sort(key=lambda item: (item[0], item[1]))

        top_candidates = candidate_scores[:3]
        selected_paths = tuple(path for _, path, _ in top_candidates)

        parts: list[str] = []
        for idx, (_, path, syms) in enumerate(top_candidates, start=1):
            if syms:
                parts.append(f"{idx}. {path} (defines: {', '.join(syms)})")
            else:
                parts.append(f"{idx}. {path}")

        cands_str = ", ".join(parts)
        hint = (
            f"Hint: File not found: '{attempted_path}'. "
            f"Relevant candidate files based on task description: {cands_str}. "
            "Please inspect with read_file."
        )

        # Enforce strict length cap (~256 tokens / ~1000 chars)
        if len(hint) > 1000:
            hint = hint[:997] + "..."

        return hint, selected_paths

    def observe_tool_result(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        result: dict[str, Any],
        turn: int,
    ) -> dict[str, Any] | None:
        """Inspect a completed tool execution for observable navigation failure signals.

        Returns a recovery dictionary if triggered, or None if no recovery is offered.
        """
        # If already disabled or max interventions reached, advance state if consumed and return None
        if self._state == AdaptiveGateState.DISABLED or self._strategy == AdaptiveStrategy.NONE:
            return None

        if self._state == AdaptiveGateState.RECOVERY_OFFERED:
            self._state = AdaptiveGateState.RECOVERY_CONSUMED
            if self._interventions_count >= self._max_interventions:
                self._state = AdaptiveGateState.DISABLED
            return None

        if self._state == AdaptiveGateState.RECOVERY_CONSUMED:
            if self._interventions_count >= self._max_interventions:
                self._state = AdaptiveGateState.DISABLED
            return None

        if self._state != AdaptiveGateState.NORMAL:
            return None

        # Check for qualifying failure signals
        triggered = False
        trigger_reason = ""
        attempted_target = ""

        # Signal 1: Missing file error from read_file
        if tool_name == "read_file":
            self._consecutive_search_count = 0
            is_error = result.get("status") == "error"
            err_type = str(result.get("error_type", ""))
            err_msg = str(result.get("error", ""))
            if is_error and (err_type == "FileNotFoundError" or "File not found" in err_msg):
                triggered = True
                trigger_reason = "missing_file_error"
                attempted_target = str(arguments.get("path", "")).strip()

        # Signal 2: Repeated identical unsuccessful searches or search looping
        elif tool_name == "search_code":
            query = str(arguments.get("query", "")).strip().lower()
            self._consecutive_search_count += 1
            if query in self._last_searches and self._consecutive_search_count >= 2:
                triggered = True
                trigger_reason = "repeated_search_loop"
                attempted_target = query
            self._last_searches.append(query)

        if not triggered:
            return None

        # Execute recovery intervention
        self._state = AdaptiveGateState.NAVIGATION_FAILURE_OBSERVED
        t0 = time.perf_counter()

        if self._strategy == AdaptiveStrategy.MINIMAL_ERROR_HINT:
            hint, suggested = self._generate_minimal_error_hint(attempted_target)
        elif self._strategy == AdaptiveStrategy.CONTEXTUAL_RETRIEVAL:
            hint, suggested = self._generate_contextual_retrieval_hint(attempted_target)
        else:
            self._state = AdaptiveGateState.DISABLED
            return None

        overhead_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._interventions_count += 1
        self._total_overhead_ms += overhead_ms

        # Approximate token count (1 token ~= 4 chars)
        token_estimate = max(1, len(hint) // 4)

        intervention = AdaptiveRecoveryIntervention(
            turn_index=turn,
            trigger_reason=trigger_reason,
            attempted_target=attempted_target,
            strategy=self._strategy.value,
            offered_hint=hint,
            suggested_paths=suggested,
            overhead_ms=overhead_ms,
            token_estimate=token_estimate,
        )
        self._history.append(intervention)
        self._state = AdaptiveGateState.RECOVERY_OFFERED

        logger.info(
            "[ADAPTIVE GATE] Offered %s recovery on turn %d (overhead: %.2fms): %s",
            self._strategy.value, turn, overhead_ms, hint[:80]
        )

        return {
            "hint": hint,
            "strategy": self._strategy.value,
            "suggested_paths": list(suggested),
            "overhead_ms": overhead_ms,
            "token_estimate": token_estimate,
            "trigger_reason": trigger_reason,
        }
