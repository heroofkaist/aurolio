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
    CHEAP_SYMBOL_LOOKUP = "cheap_symbol_lookup"
    CONTEXTUAL_RETRIEVAL = "deterministic_contextual_retrieval"


def conservative_token_count(text: str) -> int:
    """Heuristic token estimate, not a tokenizer-independent upper bound.

    Uses conservative approximations for:
    - Dense punctuation: each symbol is counted as at least 1 token.
    - Unicode: each non-ASCII code point counts as its UTF-8 byte length (up to 4 tokens per char).
    - Long identifiers: partitioned into 3-character chunks.
    - Path separators and numbers: individually counted.
    """
    if not text:
        return 0
    count = 0
    # First, handle non-ASCII code points (allocating up to UTF-8 byte count per char)
    for ch in text:
        if ord(ch) >= 128:
            count += max(1, len(ch.encode("utf-8")))

    # For ASCII characters, segment into alnum words, whitespace, and punctuation
    ascii_text = "".join(ch for ch in text if ord(ch) < 128)
    for chunk in re.findall(r"[a-zA-Z0-9]+|\s+|[^a-zA-Z0-9\s]", ascii_text):
        if not chunk:
            continue
        if chunk.isalnum():
            count += max(1, (len(chunk) + 2) // 3)
        elif chunk.isspace():
            count += max(1, (len(chunk) + 3) // 4)
        else:
            count += len(chunk)
    return count


def _format_bounded_hint(
    header: str,
    candidates: Sequence[tuple[str, str | None]],
    suffix: str,
    max_tokens: int = 256,
    max_chars: int = 1000,
) -> tuple[str, tuple[str, ...]]:
    """Assemble a hint ensuring the total string never exceeds max_tokens or max_chars,
    never truncating a path string into an invalid suggestion.

    candidates is a sequence of (rel_path, optional_annotation_string).
    Returns (hint_text, tuple_of_included_rel_paths).
    """
    def fits(value: str) -> bool:
        return len(value) <= max_chars and conservative_token_count(value) <= max_tokens

    if not candidates:
        fallback = f"{header}No source files discovered.{suffix}"
        return (fallback if fits(fallback) else ""), ()

    base_prefix = header
    base_suffix = suffix
    included_paths: list[str] = []
    formatted_items: list[str] = []

    for idx, (path, annotation) in enumerate(candidates, start=1):
        candidate_item = f"{idx}. {path} ({annotation})" if annotation else f"{idx}. {path}"
        candidate_item_fallback = f"{idx}. {path}"

        test_items = formatted_items + [candidate_item]
        cands_str = ", ".join(test_items)
        candidate_hint = f"{base_prefix}{cands_str}.{base_suffix}"

        if (
            conservative_token_count(candidate_hint) <= max_tokens
            and len(candidate_hint) <= max_chars
        ):
            formatted_items.append(candidate_item)
            included_paths.append(path)
            continue

        # If annotation caused overflow, try bare path
        if annotation:
            test_items_fallback = formatted_items + [candidate_item_fallback]
            cands_str_fallback = ", ".join(test_items_fallback)
            candidate_hint_fallback = f"{base_prefix}{cands_str_fallback}.{base_suffix}"

            if (
                conservative_token_count(candidate_hint_fallback) <= max_tokens
                and len(candidate_hint_fallback) <= max_chars
            ):
                formatted_items.append(candidate_item_fallback)
                included_paths.append(path)
                continue

        # Cannot include this candidate without exceeding budget.
        # Stop adding further candidates to guarantee paths are never truncated into invalid suggestions.
        break

    if not formatted_items:
        first_path = candidates[0][0]
        minimal_hint = f"{base_prefix}1. {first_path}.{base_suffix}"
        if (
            conservative_token_count(minimal_hint) <= max_tokens
            and len(minimal_hint) <= max_chars
        ):
            return minimal_hint, (first_path,)
        fallback = f"{base_prefix}Existing source modules present.{base_suffix}"
        return (fallback if fits(fallback) else ""), ()

    final_cands = ", ".join(formatted_items)
    final_hint = f"{base_prefix}{final_cands}.{base_suffix}"
    return final_hint, tuple(included_paths)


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
        max_char_budget: int = 1000,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        if isinstance(strategy, str):
            try:
                self._strategy = AdaptiveStrategy(strategy)
            except ValueError:
                self._strategy = AdaptiveStrategy.NONE
        else:
            self._strategy = strategy

        if max_interventions not in (0, 1):
            raise ValueError("Only zero or one recovery intervention is supported")
        if max_token_budget < 0 or max_char_budget < 0:
            raise ValueError("Recovery budgets must be nonnegative")
        self._max_interventions = max_interventions
        self._allowed_source_prefixes = tuple(
            p.strip().strip("/") for p in (allowed_source_prefixes or ()) if p.strip()
        )
        self._task_description = task_description
        self._max_token_budget = max_token_budget
        self._max_char_budget = max_char_budget

        self._state = (
            AdaptiveGateState.NORMAL
            if self._strategy != AdaptiveStrategy.NONE and max_interventions > 0
            else AdaptiveGateState.DISABLED
        )
        self._interventions_count = 0
        self._history: list[AdaptiveRecoveryIntervention] = []
        self._total_overhead_ms = 0.0
        self._search_history: list[dict[str, Any]] = []
        self._all_discovered_files: set[str] = set()
        self._consecutive_searches_without_read = 0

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
        """Discover legitimate, non-test source files in workspace root across all packages."""
        candidates: list[str] = []
        if not self.workspace_root.is_dir():
            return []

        ignore_dirs = frozenset({
            "tests", "test", "testing",
            "venv", ".venv", "env", ".env",
            "build", "dist", "eggs", "node_modules",
            "__pycache__", ".tox", ".pytest_cache", ".mypy_cache", ".ruff_cache",
        })

        # Bound directory traversal as well as candidate count. Never follow symlink directories.
        max_directories = 512
        max_files = 512
        max_entries = 8192
        entries_seen = 0
        for directory_number, (root, dirs, files) in enumerate(os.walk(self.workspace_root), 1):
            if directory_number > max_directories:
                break
            # Prune hidden dirs and ignored directories
            dirs[:] = sorted(
                d for d in dirs
                if not d.startswith(".")
                and d not in ignore_dirs
                and not d.endswith(".egg-info")
                and not (Path(root) / d).is_symlink()
            )
            for f in sorted(files):
                entries_seen += 1
                if entries_seen > max_entries:
                    return sorted(candidates)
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

                candidates.append(rel)
                if len(candidates) >= max_files:
                    return sorted(candidates)

        return sorted(candidates)

    def _read_bounded_source(self, relative_path: str) -> str:
        """Read at most 64 KiB per candidate; skip oversized or unsafe files."""
        path = self.workspace_root / relative_path
        if path.is_symlink() or not path.is_file():
            return ""
        try:
            path.resolve().relative_to(self.workspace_root)
            if path.stat().st_size > 65536:
                return ""
            with path.open("rb") as source:
                data = source.read(65537)
            if len(data) > 65536:
                return ""
            return data.decode("utf-8", errors="replace")
        except (OSError, ValueError):
            return ""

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
        matched_candidates = [c for s, c in scored if s < 0]
        if matched_candidates:
            selected = matched_candidates[:20]
        else:
            selected = [c for _, c in scored[:20]]

        formatted = [(c, None) for c in selected]
        header = f"Hint: File not found: '{attempted_path}'. Existing source modules in repository: "
        suffix = " Please inspect with read_file."
        return _format_bounded_hint(
            header,
            formatted,
            suffix,
            max_tokens=self._max_token_budget,
            max_chars=self._max_char_budget,
        )

    def _generate_cheap_symbol_lookup_hint(self, attempted_path: str) -> tuple[str, tuple[str, ...]]:
        """Arm C: Cheap bounded symbol lookup using literal task token matching without AST parsing.

        Uses only publicly available task description text and basic substring/grep search.
        """
        candidates = self._get_candidate_source_files()
        if not candidates:
            return f"Hint: Target '{attempted_path}' not found. No source files discovered. Please inspect with read_file.", ()

        desc_tokens: set[str] = set()
        for word in _IDENTIFIER_PATTERN.findall(self._task_description.lower()):
            if word not in _STOP_WORDS and len(word) >= 3:
                desc_tokens.add(word)

        norm_attempt = attempted_path.strip().lstrip("/").replace("\\", "/")
        attempt_stem = Path(norm_attempt).stem.lower()
        attempt_parts = [p.lower() for p in norm_attempt.split("/") if p]

        candidate_scores: list[tuple[float, str, list[str]]] = []
        for rel_path in candidates:
            score = 0.0
            matched_terms: list[str] = []

            c_stem = Path(rel_path).stem.lower()
            if attempt_stem and attempt_stem == c_stem:
                score += 10.0
            elif attempt_stem and (attempt_stem in c_stem or c_stem in attempt_stem):
                score += 5.0

            for p in attempt_parts:
                if p in rel_path.lower():
                    score += 3.0

            if c_stem in desc_tokens:
                score += 8.0
                matched_terms.append(c_stem)

            # Literal substring search across file content (no AST parsing)
            try:
                content_lower = self._read_bounded_source(rel_path).lower()
                for token in sorted(desc_tokens):
                    if token in content_lower:
                        score += 3.0
                        if token not in matched_terms and len(matched_terms) < 3:
                            matched_terms.append(token)
            except OSError:
                pass

            candidate_scores.append((-score, rel_path, matched_terms))

        candidate_scores.sort(key=lambda item: (item[0], item[1]))

        formatted = []
        for _, path, terms in candidate_scores[:5]:
            annot = f"matches: {', '.join(terms)}" if terms else None
            formatted.append((path, annot))

        header = f"Hint: File not found: '{attempted_path}'. Files matching task terms: "
        suffix = " Please inspect with read_file."
        return _format_bounded_hint(
            header,
            formatted,
            suffix,
            max_tokens=self._max_token_budget,
            max_chars=self._max_char_budget,
        )

    def _generate_contextual_retrieval_hint(self, attempted_path: str) -> tuple[str, tuple[str, ...]]:
        """Arm D: Deterministically rank candidate files based on description, filename, and AST symbols."""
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
                content = self._read_bounded_source(rel_path)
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
            except (SyntaxError, OSError, ValueError, RecursionError):
                pass

            candidate_scores.append((-score, rel_path, matching_symbols[:3]))

        # Deterministic sorting: highest score first, tie-break by relative path
        candidate_scores.sort(key=lambda item: (item[0], item[1]))

        top_candidates = candidate_scores[:5]
        formatted = []
        for _, path, syms in top_candidates:
            annot = f"defines: {', '.join(syms)}" if syms else None
            formatted.append((path, annot))

        header = f"Hint: File not found: '{attempted_path}'. Relevant candidate files based on task description: "
        suffix = " Please inspect with read_file."
        return _format_bounded_hint(
            header,
            formatted,
            suffix,
            max_tokens=self._max_token_budget,
            max_chars=self._max_char_budget,
        )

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
            is_error = result.get("status") == "error"
            err_type = str(result.get("error_type", ""))
            err_msg = str(result.get("error", ""))
            if is_error and (err_type == "FileNotFoundError" or "File not found" in err_msg):
                triggered = True
                trigger_reason = "missing_file_error"
                attempted_target = str(arguments.get("path", "")).strip()
            else:
                # Valid file read clears search loop counters
                self._consecutive_searches_without_read = 0

        # Signal 2: Genuine unproductive search loop or repeated failing search
        elif tool_name == "search_code":
            query = str(arguments.get("query", "")).strip().lower()
            path_scope = str(arguments.get("path", "")).strip()
            match_count = int(result.get("match_count", 0))
            matches = result.get("matches", [])
            files_found = {
                str(m.get("path", ""))
                for m in matches
                if isinstance(m, dict) and m.get("path")
            }

            self._consecutive_searches_without_read += 1

            # Check if this search discovered any new files
            new_files_discovered = bool(files_found - self._all_discovered_files)
            if files_found:
                self._all_discovered_files.update(files_found)

            # Check for identical failing query in previous searches
            failing_query_repeated = False
            for prev_search in self._search_history:
                if (
                    prev_search["query"] == query
                    and prev_search["path"] == path_scope
                    and prev_search["match_count"] == 0
                    and match_count == 0
                ):
                    failing_query_repeated = True
                    break

            # Failure Criteria (conservative):
            # A. An identical search (same query + scope) failed with 0 matches repeatedly
            # B. Agent has executed >= 3 consecutive searches without reading any file,
            #    AND the latest search yielded 0 matches or no new candidate files
            if failing_query_repeated:
                triggered = True
                trigger_reason = "repeated_failing_search"
                attempted_target = query
            elif (
                self._consecutive_searches_without_read >= 3
                and (match_count == 0 or not new_files_discovered)
            ):
                triggered = True
                trigger_reason = "unproductive_search_loop"
                attempted_target = query

            self._search_history.append({
                "query": query,
                "path": path_scope,
                "match_count": match_count,
                "files_found": files_found,
                "turn": turn,
            })

        if not triggered:
            return None

        # Execute recovery intervention
        self._state = AdaptiveGateState.NAVIGATION_FAILURE_OBSERVED
        t0 = time.perf_counter()

        if self._strategy == AdaptiveStrategy.MINIMAL_ERROR_HINT:
            hint, suggested = self._generate_minimal_error_hint(attempted_target)
        elif self._strategy == AdaptiveStrategy.CHEAP_SYMBOL_LOOKUP:
            hint, suggested = self._generate_cheap_symbol_lookup_hint(attempted_target)
        elif self._strategy == AdaptiveStrategy.CONTEXTUAL_RETRIEVAL:
            hint, suggested = self._generate_contextual_retrieval_hint(attempted_target)
        else:
            self._state = AdaptiveGateState.DISABLED
            return None

        overhead_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._total_overhead_ms += overhead_ms
        # Every return path, including no-candidate and long attempted paths, must fit.
        token_estimate = conservative_token_count(hint)
        if not hint or token_estimate > self._max_token_budget or len(hint) > self._max_char_budget:
            self._state = AdaptiveGateState.DISABLED
            return None
        self._interventions_count += 1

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
