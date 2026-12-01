"""Frozen, reproducible experiment protocol specification and verification for TokenPilot benchmarks.

Enforces pre-registration commitments before execution begins:
- Frozen task specs, upstream commits, and ground-truth test SHA-256 hashes
- Frozen runtime configuration, model identifier, and prompt settings
- Frozen attempt matrix and execution order (alternating condition sequence)
- Explicit budget bounds (turns, wall-clock seconds, tokens, compute cost)
- Acceptance criteria (artifact access verification, independent test pass, no false savings)
- Deterministic canonical protocol hashing
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..ollama_agent import (
    ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
    BASELINE_USER_PROMPT_TEMPLATE,
    CODING_AGENT_SYSTEM_PROMPT,
    CODING_AGENT_SYSTEM_PROMPT_V1,
    CODING_TOOL_SCHEMAS,
    PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
    RELIABLE_CODING_AGENT_SYSTEM_PROMPT,
    STAGE7_4_CODING_AGENT_SYSTEM_PROMPT,
    STAGE7_5_CODING_AGENT_SYSTEM_PROMPT,
    STAGE8B1_LEGACY_SYSTEM_PROMPT,
    STAGE8B1_LEGACY_USER_PROMPT_TEMPLATE,
    STAGE8B1_STRUCTURED_SYSTEM_PROMPT,
    STAGE8B1_STRUCTURED_USER_PROMPT_TEMPLATE,
    STAGE8B2_LEGACY_SYSTEM_PROMPT,
    STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE,
    STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT,
    STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE,
    STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT,
    STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE,
    STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
    STAGE8B_CODING_AGENT_SYSTEM_PROMPT,
    STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
    STAGE8B_USER_PROMPT_TEMPLATE,
    STAGE9A_LEGACY_SYSTEM_PROMPT,
    STAGE9A_LEGACY_USER_PROMPT_TEMPLATE,
    STAGE9A_STRUCTURED_V2_SYSTEM_PROMPT,
    STAGE9A_STRUCTURED_V2_USER_PROMPT_TEMPLATE,
    STAGE9B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
    STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
    STAGE9B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
    STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE,
    STAGE9B_SYSTEM_PROMPT,
    OllamaAgentConfig,
    ProtocolToolPromptMismatchError,
    validate_arm_prompt_consistency,
)
from .tasks import (
    BENCHMARK_REPO_COMMIT,
    BENCHMARK_REPO_NAME,
    RSA_REPO_SOURCE,
    TASK_ASSERT_INT,
    TASK_BYTE_SIZE,
    TASK_INT2BYTES,
    TASK_INT2BYTES_PROSPECTIVE,
    TASK_TINYDB_OPERATIONS_INCREMENT,
    TASK_TINYDB_QUERIES_MATCHES_FLAGS,
    TASK_TINYDB_STORAGE_READONLY_WRITE,
    TINYDB_REPO_SOURCE,
    CodingTask,
)

PROTOCOL_SCHEMA_VERSION = "tokenpilot-protocol-v1"


@dataclass(frozen=True)
class FrozenTaskSpec:
    """Immutable specification of a benchmark task evaluated under a frozen protocol."""

    task_id: str
    repo_name: str
    repo_commit: str
    target_file: str
    test_command: tuple[str, ...]
    failing_test_name: str
    trusted_test_relpath: str
    trusted_test_sha256: str
    allowed_source_prefixes: tuple[str, ...]
    description_sha256: str = ""
    source_tree_sha256: str = ""
    task_type: str = "navigation_sensitive"
    split: str = "holdout"
    independent_audit_sha256: str = ""
    repo_upstream: str = ""
    repo_license: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {
            "allowed_source_prefixes": list(self.allowed_source_prefixes),
            "failing_test_name": self.failing_test_name,
            "repo_commit": self.repo_commit,
            "repo_name": self.repo_name,
            "split": self.split,
            "target_file": self.target_file,
            "task_id": self.task_id,
            "task_type": self.task_type,
            "test_command": list(self.test_command),
            "trusted_test_relpath": self.trusted_test_relpath,
            "trusted_test_sha256": self.trusted_test_sha256,
        }
        if self.description_sha256:
            d["description_sha256"] = self.description_sha256
        if self.source_tree_sha256:
            d["source_tree_sha256"] = self.source_tree_sha256
        if self.independent_audit_sha256:
            d["independent_audit_sha256"] = self.independent_audit_sha256
            d["repo_upstream"] = self.repo_upstream
            d["repo_license"] = self.repo_license
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrozenTaskSpec:
        return cls(
            task_id=str(data["task_id"]),
            repo_name=str(data.get("repo_name", BENCHMARK_REPO_NAME)),
            repo_commit=str(data.get("repo_commit", BENCHMARK_REPO_COMMIT)),
            target_file=str(data["target_file"]),
            test_command=tuple(str(x) for x in data["test_command"]),
            failing_test_name=str(data["failing_test_name"]),
            trusted_test_relpath=str(data["trusted_test_relpath"]),
            trusted_test_sha256=str(data["trusted_test_sha256"]),
            allowed_source_prefixes=tuple(str(x) for x in data["allowed_source_prefixes"]),
            description_sha256=str(data.get("description_sha256", "")),
            source_tree_sha256=str(data.get("source_tree_sha256", "")),
            independent_audit_sha256=str(data.get("independent_audit_sha256", "")),
            repo_upstream=str(data.get("repo_upstream", "")),
            repo_license=str(data.get("repo_license", "")),
            task_type=str(data.get("task_type", "navigation_sensitive")),
            split=str(data.get("split", "holdout")),
        )


@dataclass(frozen=True)
class FrozenAttemptSpec:
    """Pre-registered execution attempt within the protocol attempt matrix."""

    attempt_id: str
    task_id: str
    condition: str
    effective_treatment: str
    repetition: int
    split: str = "holdout"

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "condition": self.condition,
            "effective_treatment": self.effective_treatment,
            "repetition": self.repetition,
            "split": self.split,
            "task_id": self.task_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrozenAttemptSpec:
        return cls(
            attempt_id=str(data["attempt_id"]),
            task_id=str(data["task_id"]),
            condition=str(data["condition"]),
            effective_treatment=str(data.get("effective_treatment", data["condition"])),
            repetition=int(data.get("repetition", 1)),
            split=str(data.get("split", "holdout")),
        )


def _mined_task_source(task_id: str) -> Path | None:
    """Snapshot directory of a mined (Stage 11C) task, or None for hand-built tasks."""
    from .tasks import get_task_by_id

    try:
        task = get_task_by_id(task_id)
    except KeyError:
        return None
    return task.repo_source if task.task_type == "test_driven_repair" else None


def compute_task_test_sha256(task: CodingTask) -> tuple[str, str]:
    """Resolve relative test path and compute its SHA-256 hash from repository source."""
    if task.sealed_grader is not None:
        from .sealed_holdout import SEALED_GRADER_LABEL, sha256

        return SEALED_GRADER_LABEL, sha256(task.sealed_grader.path)
    test_mod = task.test_command[3] if len(task.test_command) > 3 else ""
    test_rel = test_mod.replace(".", "/") + ".py"
    test_path = task.repo_source / test_rel
    if not test_path.is_file():
        # Mined tasks pass full unittest ids (module.Class.method); use the first that resolves to a file.
        for arg in task.test_command[1:]:
            parts = arg.split(".") if re.fullmatch(r"[A-Za-z_][\w.]*", arg) else []
            while len(parts) > 1:
                candidate = "/".join(parts) + ".py"
                if (task.repo_source / candidate).is_file():
                    test_rel, test_path = candidate, task.repo_source / candidate
                    break
                parts.pop()
            if test_path.is_file():
                break
    if not test_path.is_file():
        raise FileNotFoundError(f"Trusted test source not found for task '{task.task_id}' at: {test_path}")
    test_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    return test_rel, test_hash


def compute_source_tree_sha256(
    repo_source: Path,
    allowed_prefixes: Sequence[str] = ("rsa", "tinydb"),
) -> str:
    """Compute deterministic canonical SHA-256 hash covering all source files under allowed prefixes."""
    entries: list[tuple[str, str]] = []
    if not repo_source.is_dir():
        return ""
    for path in sorted(repo_source.rglob("*")):
        if (
            path.is_file()
            and not path.is_symlink()
            and "__pycache__" not in path.parts
            and not path.name.endswith(".pyc")
        ):
            rel = path.relative_to(repo_source).as_posix()
            if any(rel == pfx.rstrip("/") or rel.startswith(pfx.rstrip("/") + "/") for pfx in allowed_prefixes):
                f_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                entries.append((rel, f_hash))
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def freeze_task(task: CodingTask) -> FrozenTaskSpec:
    """Freeze a CodingTask into an immutable FrozenTaskSpec with ground-truth test and source hashes."""
    test_rel, test_hash = compute_task_test_sha256(task)
    desc_hash = hashlib.sha256(task.description.encode("utf-8")).hexdigest()
    source_tree_hash = compute_source_tree_sha256(task.repo_source, task.allowed_source_prefixes)
    return FrozenTaskSpec(
        task_id=task.task_id,
        repo_name=task.repo_name,
        repo_commit=task.repo_commit,
        target_file=task.target_file,
        test_command=task.test_command,
        failing_test_name=task.failing_test_name,
        trusted_test_relpath=test_rel,
        trusted_test_sha256=test_hash,
        allowed_source_prefixes=task.allowed_source_prefixes,
        description_sha256=desc_hash,
        source_tree_sha256=source_tree_hash,
        independent_audit_sha256=task.sealed_grader.receipt_digest if task.sealed_grader else "",
        repo_upstream=task.repo_upstream if task.sealed_grader else "",
        repo_license=task.repo_license if task.sealed_grader else "",
        task_type=task.task_type,
        split=task.split,
    )


def compute_str_sha256(s: str) -> str:
    """Compute sha256 hex digest for a string encoded in UTF-8."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def compute_tools_sha256(tools: Sequence[dict[str, Any]]) -> str:
    """Compute deterministic sha256 hex digest for a tool schema list."""
    canonical_json = json.dumps(tools, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExperimentProtocol:
    """Immutable, verifiable pre-registration protocol for benchmark execution."""

    protocol_id: str
    created_at: str
    target_model: str
    ollama_endpoint: str
    runtime_config: dict[str, Any]
    tasks: tuple[FrozenTaskSpec, ...]
    conditions: tuple[str, ...]
    repetitions: int
    execution_order: tuple[tuple[str, str, int], ...]
    attempt_matrix: tuple[FrozenAttemptSpec, ...]
    budgets: dict[str, Any]
    acceptance_criteria: dict[str, Any]
    canonical_prompts: dict[str, str] = field(default_factory=dict)
    model_digest: str | None = None
    protocol_version: str = PROTOCOL_SCHEMA_VERSION
    protocol_hash: str = ""

    def has_bounded_resources(self) -> bool:
        """Require the resource limits checked before frozen benchmark execution."""
        tokens = self.budgets.get("max_total_tokens")
        turns = self.budgets.get("max_turns_per_attempt")
        seconds = self.budgets.get("max_total_wall_clock_seconds")
        context = self.budgets.get("max_context_tokens_per_turn")
        return (
            type(tokens) is int and tokens > 0
            and type(turns) is int and turns > 0
            and type(seconds) in (int, float) and 0 < seconds < float("inf")
            and (context is None or (type(context) is int and 0 < context < tokens))
        )

    def compute_protocol_hash(self) -> str:
        """Calculate canonical SHA-256 hash of the complete protocol content."""
        canonical_dict = {
            "acceptance_criteria": self.acceptance_criteria,
            "attempt_matrix": [a.to_dict() for a in self.attempt_matrix],
            "budgets": self.budgets,
            "canonical_prompts": self.canonical_prompts,
            "conditions": list(self.conditions),
            "created_at": self.created_at,
            "execution_order": [list(x) for x in self.execution_order],
            "model_digest": self.model_digest,
            "ollama_endpoint": self.ollama_endpoint,
            "protocol_id": self.protocol_id,
            "protocol_version": self.protocol_version,
            "repetitions": self.repetitions,
            "runtime_config": self.runtime_config,
            "target_model": self.target_model,
            "tasks": [t.to_dict() for t in self.tasks],
        }
        encoded = json.dumps(canonical_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        p_hash = self.protocol_hash or self.compute_protocol_hash()
        return {
            "acceptance_criteria": self.acceptance_criteria,
            "attempt_matrix": [a.to_dict() for a in self.attempt_matrix],
            "budgets": self.budgets,
            "canonical_prompts": self.canonical_prompts,
            "conditions": list(self.conditions),
            "created_at": self.created_at,
            "execution_order": [list(x) for x in self.execution_order],
            "model_digest": self.model_digest,
            "ollama_endpoint": self.ollama_endpoint,
            "protocol_hash": p_hash,
            "protocol_id": self.protocol_id,
            "protocol_version": self.protocol_version,
            "repetitions": self.repetitions,
            "runtime_config": self.runtime_config,
            "target_model": self.target_model,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentProtocol:
        tasks = tuple(FrozenTaskSpec.from_dict(t) for t in data.get("tasks", []))
        attempts = tuple(FrozenAttemptSpec.from_dict(a) for a in data.get("attempt_matrix", []))
        raw_order = data.get("execution_order", [])
        order = tuple((str(x[0]), str(x[1]), int(x[2])) for x in raw_order)

        proto = cls(
            protocol_id=str(data["protocol_id"]),
            created_at=str(data.get("created_at", "")),
            target_model=str(data.get("target_model", "qwen3:4b")),
            model_digest=data.get("model_digest"),
            ollama_endpoint=str(data.get("ollama_endpoint", "http://127.0.0.1:11434")),
            runtime_config=dict(data.get("runtime_config", {})),
            tasks=tasks,
            conditions=tuple(str(c) for c in data.get("conditions", ("baseline", "static"))),
            repetitions=int(data.get("repetitions", 1)),
            execution_order=order,
            attempt_matrix=attempts,
            budgets=dict(data.get("budgets", {})),
            acceptance_criteria=dict(data.get("acceptance_criteria", {})),
            canonical_prompts=dict(data.get("canonical_prompts", {})),
            protocol_version=str(data.get("protocol_version", PROTOCOL_SCHEMA_VERSION)),
            protocol_hash=str(data.get("protocol_hash", "")),
        )
        if not proto.protocol_hash:
            object.__setattr__(proto, "protocol_hash", proto.compute_protocol_hash())
        return proto

    def save(self, path: Path) -> Path:
        """Persist frozen protocol to JSON file."""
        path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> ExperimentProtocol:
        """Load and validate frozen protocol from JSON file."""
        data = json.loads(path.read_text(encoding="utf-8"))
        proto = cls.from_dict(data)
        computed = proto.compute_protocol_hash()
        if proto.protocol_hash and proto.protocol_hash != computed:
            raise ValueError(
                f"Protocol hash mismatch in {path}: file declared {proto.protocol_hash!r}, "
                f"independently computed {computed!r}"
            )
        return proto

    def validate_runtime_config(self, config: OllamaAgentConfig) -> list[str]:
        """Verify that an active agent configuration matches frozen protocol parameters."""
        mismatches: list[str] = []
        cfg_map = {
            "model": config.model,
            "endpoint": config.endpoint,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "max_turns": config.max_turns,
            "timeout_seconds": config.timeout_seconds,
            "allow_local_inference": config.allow_local_inference,
            "think": config.think,
            "max_truncation_recoveries": config.max_truncation_recoveries,
            "max_no_tool_recoveries": config.max_no_tool_recoveries,
            "max_invalid_arg_recoveries": config.max_invalid_arg_recoveries,
            "recovery_policy_version": config.recovery_policy_version,
            "parser_policy_version": config.parser_policy_version,
        }
        for k, v in self.runtime_config.items():
            if k in cfg_map and cfg_map[k] != v:
                mismatches.append(f"configuration.{k}: expected {v!r}, got {cfg_map[k]!r}")
        return mismatches

    def validate_prompt_integrity(self) -> list[str]:
        """Verify that protocol canonical prompt templates match active agent execution prompts."""
        violations: list[str] = []
        c_prompts = self.canonical_prompts or {}

        # 1. System prompt check: accept either historical V1 or RELIABLE prompt
        sys_prompt = c_prompts.get("system_prompt", "")
        allowed_sys_prompts = (
            CODING_AGENT_SYSTEM_PROMPT,
            CODING_AGENT_SYSTEM_PROMPT_V1,
            RELIABLE_CODING_AGENT_SYSTEM_PROMPT,
            STAGE7_4_CODING_AGENT_SYSTEM_PROMPT,
            STAGE7_5_CODING_AGENT_SYSTEM_PROMPT,
            STAGE8B_CODING_AGENT_SYSTEM_PROMPT,
            STAGE8B1_STRUCTURED_SYSTEM_PROMPT,
            STAGE8B1_LEGACY_SYSTEM_PROMPT,
            STAGE8B2_LEGACY_SYSTEM_PROMPT,
            STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT,
            STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT,
            STAGE9A_LEGACY_SYSTEM_PROMPT,
            STAGE9A_STRUCTURED_V2_SYSTEM_PROMPT,
            STAGE9B_SYSTEM_PROMPT,
        )
        if sys_prompt not in allowed_sys_prompts:
            violations.append(
                "canonical_prompts.system_prompt mismatch: protocol system prompt does not match active agent execution prompt"
            )
        sys_sha = c_prompts.get("system_prompt_sha256", "")
        expected_sys_sha = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()
        if sys_sha != expected_sys_sha:
            violations.append(
                f"canonical_prompts.system_prompt_sha256 mismatch: expected {expected_sys_sha!r}, got {sys_sha!r}"
            )

        # 2. Baseline user prompt template check
        user_template = c_prompts.get("user_prompt_template", "")
        allowed_user_templates = (
            BASELINE_USER_PROMPT_TEMPLATE,
            STAGE8B_USER_PROMPT_TEMPLATE,
            STAGE8B1_STRUCTURED_USER_PROMPT_TEMPLATE,
            STAGE8B1_LEGACY_USER_PROMPT_TEMPLATE,
            STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE,
            STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE,
            STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE,
            STAGE9A_LEGACY_USER_PROMPT_TEMPLATE,
            STAGE9A_STRUCTURED_V2_USER_PROMPT_TEMPLATE,
            STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        )
        if user_template not in allowed_user_templates:
            violations.append(
                "canonical_prompts.user_prompt_template mismatch: protocol template does not match active agent execution template"
            )

        # 3. Active static user prompt template check
        if (
            any(c in ("active_static", "active_static_catalog") for c in self.conditions)
            or "active_static_user_prompt_template" in c_prompts
        ):
            act_template = c_prompts.get("active_static_user_prompt_template", "")
            allowed_active_templates = (
                ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
                STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
                STAGE9B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
            )
            if act_template not in allowed_active_templates:
                violations.append(
                    "canonical_prompts.active_static_user_prompt_template mismatch: protocol template does not match active agent execution template"
                )

        # 4. Prompt control user prompt template check
        if (
            any(c in ("prompt_control", "prompt_control_catalog") for c in self.conditions)
            or "prompt_control_user_prompt_template" in c_prompts
        ):
            pc_template = c_prompts.get("prompt_control_user_prompt_template", "")
            allowed_pc_templates = (
                PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
                STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
                STAGE9B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
            )
            if pc_template not in allowed_pc_templates:
                violations.append(
                    "canonical_prompts.prompt_control_user_prompt_template mismatch: protocol template does not match active agent execution template"
                )

        # 5. Search first control user prompt template check
        if (
            any(c in ("search_first_control", "search_first") for c in self.conditions)
            or "search_first_user_prompt_template" in c_prompts
        ):
            sf_template = c_prompts.get("search_first_user_prompt_template", "")
            allowed_sf_templates = (
                STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE,
            )
            if sf_template and sf_template not in allowed_sf_templates:
                violations.append(
                    "canonical_prompts.search_first_user_prompt_template mismatch: protocol template does not match active agent execution template"
                )

        # 5. Per-arm prompt and tool schema consistency check
        if "arm_prompts" in c_prompts:
            arm_prompts = c_prompts["arm_prompts"]
            if not isinstance(arm_prompts, dict):
                violations.append("canonical_prompts.arm_prompts must be a dictionary")
            else:
                for arm_name, arm_spec in arm_prompts.items():
                    if not isinstance(arm_spec, dict):
                        violations.append(f"canonical_prompts.arm_prompts.{arm_name} must be a dictionary")
                        continue
                    arm_sys = arm_spec.get("system_prompt", "")
                    arm_sys_sha = arm_spec.get("system_prompt_sha256", "")
                    if not arm_sys:
                        violations.append(f"canonical_prompts.arm_prompts.{arm_name}.system_prompt is empty")
                    elif compute_str_sha256(arm_sys) != arm_sys_sha:
                        violations.append(
                            f"canonical_prompts.arm_prompts.{arm_name}.system_prompt_sha256 mismatch: "
                            f"expected {compute_str_sha256(arm_sys)!r}, got {arm_sys_sha!r}"
                        )

                    arm_tmpl = arm_spec.get("user_prompt_template", "")
                    arm_tmpl_sha = arm_spec.get("user_prompt_template_sha256", "")
                    if not arm_tmpl:
                        violations.append(f"canonical_prompts.arm_prompts.{arm_name}.user_prompt_template is empty")
                    elif compute_str_sha256(arm_tmpl) != arm_tmpl_sha:
                        violations.append(
                            f"canonical_prompts.arm_prompts.{arm_name}.user_prompt_template_sha256 mismatch: "
                            f"expected {compute_str_sha256(arm_tmpl)!r}, got {arm_tmpl_sha!r}"
                        )

                    arm_tools = arm_spec.get("tools_schema", [])
                    arm_tools_sha = arm_spec.get("tools_schema_sha256", "")
                    if not isinstance(arm_tools, list):
                        violations.append(f"canonical_prompts.arm_prompts.{arm_name}.tools_schema must be a list")
                    elif compute_tools_sha256(arm_tools) != arm_tools_sha:
                        violations.append(
                            f"canonical_prompts.arm_prompts.{arm_name}.tools_schema_sha256 mismatch: "
                            f"expected {compute_tools_sha256(arm_tools)!r}, got {arm_tools_sha!r}"
                        )

                    try:
                        validate_arm_prompt_consistency(arm_name, arm_tools, arm_sys, arm_tmpl)
                    except ProtocolToolPromptMismatchError as err:
                        violations.append(
                            f"canonical_prompts.arm_prompts.{arm_name} tool-prompt mismatch: {err}"
                        )

        return violations

    def validate_test_integrity(
        self,
        repo_sources: Mapping[str, Path] | None = None,
        *,
        sealed_tasks: Mapping[str, CodingTask] | None = None,
    ) -> list[str]:
        """Verify ground-truth test files on disk match frozen cryptographic hashes."""
        violations: list[str] = []
        for t_spec in self.tasks:
            if t_spec.independent_audit_sha256:
                task = (sealed_tasks or {}).get(t_spec.task_id)
                if task is None:
                    violations.append(f"Task '{t_spec.task_id}': missing private sealed bundle")
                else:
                    violations.extend(self.validate_task_spec(task))
                continue
            repo_dir = None
            mined_source = _mined_task_source(t_spec.task_id)
            if mined_source is not None:
                # Mined tasks share a repository name but each has its own pinned snapshot.
                repo_dir = mined_source
            elif repo_sources and t_spec.repo_name in repo_sources:
                repo_dir = repo_sources[t_spec.repo_name]
            elif t_spec.repo_name == "tinydb":
                repo_dir = TINYDB_REPO_SOURCE
            else:
                repo_dir = RSA_REPO_SOURCE

            test_path = repo_dir / t_spec.trusted_test_relpath
            if not test_path.is_file():
                violations.append(f"Task {t_spec.task_id}: test file missing at {test_path}")
                continue
            cur_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
            if cur_hash != t_spec.trusted_test_sha256:
                violations.append(
                    f"Task {t_spec.task_id}: test file hash mismatch: expected {t_spec.trusted_test_sha256!r}, "
                    f"computed {cur_hash!r} at {test_path}"
                )
        return violations

    def validate_task_spec(
        self,
        task: CodingTask,
        repo_sources: Mapping[str, Path] | None = None,
    ) -> list[str]:
        """Verify that an active CodingTask strictly matches the frozen task specification."""
        violations: list[str] = []
        matching_spec = next((t for t in self.tasks if t.task_id == task.task_id), None)
        if matching_spec is None:
            violations.append(f"Task '{task.task_id}' is not in protocol task specifications")
            return violations

        if tuple(task.test_command) != matching_spec.test_command:
            violations.append(
                f"Task '{task.task_id}' test_command mismatch: expected {list(matching_spec.test_command)}, "
                f"got {list(task.test_command)}"
            )
        if tuple(task.allowed_source_prefixes) != matching_spec.allowed_source_prefixes:
            violations.append(
                f"Task '{task.task_id}' allowed_source_prefixes mismatch: "
                f"expected {list(matching_spec.allowed_source_prefixes)}, got {list(task.allowed_source_prefixes)}"
            )
        if task.target_file != matching_spec.target_file:
            violations.append(
                f"Task '{task.task_id}' target_file mismatch: expected {matching_spec.target_file!r}, "
                f"got {task.target_file!r}"
            )
        if task.failing_test_name != matching_spec.failing_test_name:
            violations.append(
                f"Task '{task.task_id}' failing_test_name mismatch: expected {matching_spec.failing_test_name!r}, "
                f"got {task.failing_test_name!r}"
            )
        if task.repo_name != matching_spec.repo_name:
            violations.append(
                f"Task '{task.task_id}' repo_name mismatch: expected {matching_spec.repo_name!r}, "
                f"got {task.repo_name!r}"
            )
        if task.repo_commit != matching_spec.repo_commit:
            violations.append(
                f"Task '{task.task_id}' repo_commit mismatch: expected {matching_spec.repo_commit!r}, "
                f"got {task.repo_commit!r}"
            )
        if task.task_type != matching_spec.task_type:
            violations.append(
                f"Task '{task.task_id}' task_type mismatch: expected {matching_spec.task_type!r}, "
                f"got {task.task_type!r}"
            )
        allowed_splits = {task.split}
        if getattr(task, "prospective_split", None):
            allowed_splits.add(task.prospective_split)
        if getattr(task, "historical_split", None):
            allowed_splits.add(task.historical_split)
        if matching_spec.split not in allowed_splits:
            violations.append(
                f"Task '{task.task_id}' split mismatch: expected {matching_spec.split!r}, "
                f"got {task.split!r}"
            )
        if matching_spec.description_sha256:
            desc_hash = hashlib.sha256(task.description.encode("utf-8")).hexdigest()
            if desc_hash != matching_spec.description_sha256:
                violations.append(
                    f"Task '{task.task_id}' description SHA-256 hash mismatch: "
                    f"expected {matching_spec.description_sha256!r}, computed {desc_hash!r}"
                )

        repo_dir = None
        if repo_sources and matching_spec.repo_name in repo_sources:
            repo_dir = repo_sources[matching_spec.repo_name]
        elif getattr(task, "repo_source", None):
            repo_dir = task.repo_source
        elif matching_spec.repo_name == "tinydb":
            repo_dir = TINYDB_REPO_SOURCE
        else:
            repo_dir = RSA_REPO_SOURCE

        if matching_spec.independent_audit_sha256 or task.sealed_grader is not None:
            from .sealed_holdout import SEALED_GRADER_LABEL, is_public_source, sha256

            grader = task.sealed_grader
            if (
                not matching_spec.repo_upstream or not matching_spec.repo_license
                or matching_spec.repo_upstream != task.repo_upstream
                or matching_spec.repo_license != task.repo_license
            ):
                violations.append(f"Task '{task.task_id}': sealed repository provenance mismatch")
            if (
                grader is None
                or grader.method != matching_spec.failing_test_name
                or grader.package != matching_spec.repo_name
                or grader.digest != matching_spec.trusted_test_sha256
                or grader.receipt_digest != matching_spec.independent_audit_sha256
                or not is_public_source(repo_dir, f"src/{task.repo_name}")
                or matching_spec.trusted_test_relpath != SEALED_GRADER_LABEL
                or not grader.path.is_file()
                or not grader.receipt.is_file()
                or sha256(grader.path) != matching_spec.trusted_test_sha256
                or sha256(grader.receipt) != matching_spec.independent_audit_sha256
            ):
                violations.append(f"Task '{task.task_id}': private grader or receipt digest mismatch")
        elif not (test_path := repo_dir / matching_spec.trusted_test_relpath).is_file():
            violations.append(f"Task '{task.task_id}' test file missing at {test_path}")
        else:
            cur_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
            if cur_hash != matching_spec.trusted_test_sha256:
                violations.append(
                    f"Task '{task.task_id}' test file hash mismatch: "
                    f"expected {matching_spec.trusted_test_sha256!r}, computed {cur_hash!r}"
                )

        target_path = repo_dir / matching_spec.target_file
        if not target_path.is_file():
            violations.append(f"Task '{task.task_id}' target source file missing at {target_path}")

        # Verify cryptographic source tree integrity
        if not repo_dir.is_dir():
            violations.append(f"Task '{task.task_id}' repository source directory missing at {repo_dir}")
        elif matching_spec.source_tree_sha256:
            cur_source_tree_hash = compute_source_tree_sha256(repo_dir, matching_spec.allowed_source_prefixes)
            if cur_source_tree_hash != matching_spec.source_tree_sha256:
                violations.append(
                    f"Task '{task.task_id}' source tree hash mismatch: "
                    f"expected {matching_spec.source_tree_sha256!r}, computed {cur_source_tree_hash!r} at {repo_dir}"
                )
        else:
            violations.append(
                f"Task '{task.task_id}' baseline source tree is unverified: source_tree_sha256 is not pinned"
            )

        return violations

    def validate_all_task_specs(
        self,
        task_map: Mapping[str, CodingTask] | None = None,
        repo_sources: Mapping[str, Path] | None = None,
    ) -> list[str]:
        """Verify all tasks declared in protocol against benchmark task implementations."""
        from .tasks import BENCHMARK_TASKS

        available = task_map or {t.task_id: t for t in BENCHMARK_TASKS}
        all_violations: list[str] = []
        for t_spec in self.tasks:
            if t_spec.task_id not in available:
                all_violations.append(f"Task '{t_spec.task_id}' not found in benchmark tasks registry")
                continue
            all_violations.extend(self.validate_task_spec(available[t_spec.task_id], repo_sources=repo_sources))
        return all_violations


def build_experiment_protocol(
    *,
    protocol_id: str,
    tasks: Sequence[CodingTask],
    conditions: Sequence[str] = ("baseline", "static"),
    repetitions: int = 1,
    model: str = "qwen3:4b",
    endpoint: str = "http://127.0.0.1:11434",
    model_digest: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    allow_local_inference: bool = True,
    think: bool = False,
    compute_rate: Decimal = Decimal("2.00"),
    created_at: str = "2026-11-15T00:00:00Z",
    system_prompt: str | None = None,
    max_truncation_recoveries: int | None = None,
    max_no_tool_recoveries: int | None = None,
    max_invalid_arg_recoveries: int | None = None,
    recovery_policy_version: str | None = None,
    parser_policy_version: str | None = None,
    max_total_wall_clock_seconds: float | None = None,
    max_total_tokens: int | None = None,
    max_context_tokens_per_turn: int | None = None,
    user_prompt_template: str | None = None,
    active_static_user_prompt_template: str | None = None,
    prompt_control_user_prompt_template: str | None = None,
    search_first_user_prompt_template: str | None = None,
    arm_prompts: Mapping[str, Mapping[str, Any]] | None = None,
    execution_order_override: Sequence[tuple[str, str, int]] | None = None,
    max_compute_cost_usd: Decimal | None = None,
) -> ExperimentProtocol:
    """Construct an immutable ExperimentProtocol with deterministic ordering and budget bounds."""
    frozen_tasks = tuple(freeze_task(t) for t in tasks)
    cond_list = tuple(conditions)

    # Deterministic alternating or explicitly counterbalanced execution order
    execution_order: list[tuple[str, str, int]] = []
    attempt_matrix: list[FrozenAttemptSpec] = []

    if execution_order_override is not None:
        execution_order = list(execution_order_override)
        for tid, cond, rep in execution_order:
            t_spec = next(t for t in frozen_tasks if t.task_id == tid)
            aid = f"run-{cond}-{tid}-{rep}"
            eff_treat = (
                "active_static"
                if cond in ("active_static", "active_static_catalog")
                else (
                    "static"
                    if cond in ("static", "static_catalog", "passive_static", "passive_static_catalog")
                    else ("prompt_control" if cond in ("prompt_control", "prompt_control_catalog") else ("baseline" if cond == "baseline" else cond))
                )
            )
            attempt_matrix.append(
                FrozenAttemptSpec(
                    attempt_id=aid,
                    task_id=tid,
                    condition=cond,
                    effective_treatment=eff_treat,
                    repetition=rep,
                    split=t_spec.split,
                )
            )
    else:
        for rep in range(1, repetitions + 1):
            cond_order = list(cond_list) if rep % 2 == 1 else list(reversed(cond_list))
            for cond in cond_order:
                for t_spec in frozen_tasks:
                    execution_order.append((t_spec.task_id, cond, rep))
                    aid = f"run-{cond}-{t_spec.task_id}-{rep}"
                    eff_treat = (
                        "active_static"
                        if cond in ("active_static", "active_static_catalog")
                        else (
                            "static"
                            if cond in ("static", "static_catalog", "passive_static", "passive_static_catalog")
                            else ("prompt_control" if cond in ("prompt_control", "prompt_control_catalog") else ("baseline" if cond == "baseline" else cond))
                        )
                    )
                    attempt_matrix.append(
                        FrozenAttemptSpec(
                            attempt_id=aid,
                            task_id=t_spec.task_id,
                            condition=cond,
                            effective_treatment=eff_treat,
                            repetition=rep,
                            split=t_spec.split,
                        )
                    )

    total_attempts = len(attempt_matrix)
    max_total_turns = total_attempts * max_turns
    max_total_wall_sec = (
        round(max_total_wall_clock_seconds, 1)
        if max_total_wall_clock_seconds is not None
        else round(total_attempts * timeout_seconds, 1)
    )
    # Generous token safety bound: default ~25k tokens per attempt
    actual_max_total_tokens = max_total_tokens if max_total_tokens is not None else total_attempts * 25_000
    if max_compute_cost_usd is not None:
        max_compute_usd = max_compute_cost_usd.quantize(Decimal("0.000001"))
    else:
        max_compute_usd = (Decimal(str(max_total_wall_sec / 3600.0)) * compute_rate).quantize(Decimal("0.000001"))

    budgets = {
        "compute_rate_usd_per_hour": f"{compute_rate:.2f}",
        "max_estimated_compute_usd": str(max_compute_usd),
        "max_external_billing_usd": "0.00",
        "max_timeout_per_turn_seconds": timeout_seconds,
        "max_total_tokens": actual_max_total_tokens,
        "max_total_turns": max_total_turns,
        "max_total_wall_clock_seconds": max_total_wall_sec,
        "max_turns_per_attempt": max_turns,
        "total_attempts": total_attempts,
    }

    if max_context_tokens_per_turn is not None:
        budgets["max_context_tokens_per_turn"] = max_context_tokens_per_turn

    acceptance_criteria = {
        "forbid_cloud_billing_claims": True,
        "forbid_misleading_savings_claims": True,
        "min_success_rate_for_savings": 1.0,
        "require_artifact_access_for_advantage": True,
        "require_independent_test_pass": True,
    }

    runtime_config: dict[str, Any] = {
        "allow_local_inference": allow_local_inference,
        "endpoint": endpoint,
        "max_tokens": max_tokens,
        "max_turns": max_turns,
        "model": model,
        "temperature": temperature,
        "think": think,
        "timeout_seconds": timeout_seconds,
    }
    if max_truncation_recoveries is not None:
        runtime_config["max_truncation_recoveries"] = max_truncation_recoveries
    if max_no_tool_recoveries is not None:
        runtime_config["max_no_tool_recoveries"] = max_no_tool_recoveries
    if max_invalid_arg_recoveries is not None:
        runtime_config["max_invalid_arg_recoveries"] = max_invalid_arg_recoveries
    if recovery_policy_version is not None:
        runtime_config["recovery_policy_version"] = recovery_policy_version
    if parser_policy_version is not None:
        runtime_config["parser_policy_version"] = parser_policy_version

    active_sys_prompt = system_prompt or CODING_AGENT_SYSTEM_PROMPT
    canonical_prompts = {
        "system_prompt": active_sys_prompt,
        "system_prompt_sha256": hashlib.sha256(active_sys_prompt.encode("utf-8")).hexdigest(),
        "user_prompt_template": user_prompt_template or BASELINE_USER_PROMPT_TEMPLATE,
    }
    if any(c in ("active_static", "active_static_catalog") for c in cond_list):
        canonical_prompts["active_static_user_prompt_template"] = (
            active_static_user_prompt_template or ACTIVE_STATIC_USER_PROMPT_TEMPLATE
        )
    if any(c in ("prompt_control", "prompt_control_catalog") for c in cond_list):
        canonical_prompts["prompt_control_user_prompt_template"] = (
            prompt_control_user_prompt_template or PROMPT_CONTROL_USER_PROMPT_TEMPLATE
        )
    if any(c in ("search_first_control", "search_first") for c in cond_list):
        canonical_prompts["search_first_user_prompt_template"] = (
            search_first_user_prompt_template or STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE
        )
    if arm_prompts is not None:
        canonical_prompts["arm_prompts"] = dict(arm_prompts)

    proto = ExperimentProtocol(
        protocol_id=protocol_id,
        created_at=created_at,
        target_model=model,
        model_digest=model_digest,
        ollama_endpoint=endpoint,
        runtime_config=runtime_config,
        tasks=frozen_tasks,
        conditions=cond_list,
        repetitions=repetitions,
        execution_order=tuple(execution_order),
        attempt_matrix=tuple(attempt_matrix),
        budgets=budgets,
        acceptance_criteria=acceptance_criteria,
        canonical_prompts=canonical_prompts,
    )
    p_hash = proto.compute_protocol_hash()
    return ExperimentProtocol(
        protocol_id=proto.protocol_id,
        created_at=proto.created_at,
        target_model=proto.target_model,
        model_digest=proto.model_digest,
        ollama_endpoint=proto.ollama_endpoint,
        runtime_config=proto.runtime_config,
        tasks=proto.tasks,
        conditions=proto.conditions,
        repetitions=proto.repetitions,
        execution_order=proto.execution_order,
        attempt_matrix=proto.attempt_matrix,
        budgets=proto.budgets,
        acceptance_criteria=proto.acceptance_criteria,
        canonical_prompts=proto.canonical_prompts,
        protocol_version=proto.protocol_version,
        protocol_hash=p_hash,
    )


def create_stage7_pilot_protocol(
    task: CodingTask | None = None,
    *,
    repetitions: int = 1,
    max_turns: int = 6,
    timeout_seconds: float = 120.0,
) -> ExperimentProtocol:
    """Create the frozen Stage 7.1 minimal bounded pilot protocol.

    Compares Baseline vs Deterministic STATIC on one navigation-sensitive task
    with strictly bounded turns, wall time, and zero paid API calls.
    """
    target_task = task or TASK_INT2BYTES
    return build_experiment_protocol(
        protocol_id=f"protocol-stage7-pilot-{target_task.task_id}-rep{repetitions}",
        tasks=[target_task],
        conditions=("baseline", "static"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at="2026-11-15T12:00:00Z",
        system_prompt=CODING_AGENT_SYSTEM_PROMPT_V1,
    )


def create_stage7_active_static_pilot_protocol(
    task: CodingTask | None = None,
    *,
    repetitions: int = 1,
    max_turns: int = 6,
    timeout_seconds: float = 120.0,
) -> ExperimentProtocol:
    """Create the frozen Stage 7.2 active-static bounded pilot protocol.

    Compares Baseline vs Active STATIC on one navigation-sensitive task
    with strictly bounded turns, wall time, and zero paid API calls.
    """
    target_task = task or TASK_INT2BYTES
    return build_experiment_protocol(
        protocol_id=f"protocol-stage7-active-static-pilot-{target_task.task_id}-rep{repetitions}",
        tasks=[target_task],
        conditions=("baseline", "active_static"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at="2026-11-16T12:00:00Z",
        system_prompt=CODING_AGENT_SYSTEM_PROMPT_V1,
    )


def create_stage7_reliable_pilot_protocol(
    task: CodingTask | None = None,
    *,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 1,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage7.3-recovery-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
) -> ExperimentProtocol:
    """Create the frozen Stage 7.3 reliability pilot protocol.

    Compares Baseline vs Active STATIC with reliable coding agent harness
    (tool discipline, pythonic call parsing, bounded recovery) on training task.
    """
    target_task = task or TASK_ASSERT_INT
    return build_experiment_protocol(
        protocol_id=f"protocol-stage7-reliable-pilot-{target_task.task_id}-rep{repetitions}",
        tasks=[target_task],
        conditions=("baseline", "active_static"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at="2026-11-17T12:00:00Z",
        system_prompt=RELIABLE_CODING_AGENT_SYSTEM_PROMPT,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
    )


def create_stage7_cost_benchmark_protocol(
    task: CodingTask | None = None,
    *,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage7.4-recovery-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model_digest: str | None = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
) -> ExperimentProtocol:
    """Create the frozen Stage 7.4 empirical coding-agent cost and reliability benchmark protocol.

    Compares Baseline vs Active STATIC under strict fail-closed parsing,
    unpolluted assistant context, and bounded envelope recovery on training task.
    """
    target_task = task or TASK_ASSERT_INT
    return build_experiment_protocol(
        protocol_id=f"protocol-stage7-cost-benchmark-{target_task.task_id}-rep{repetitions}",
        tasks=[target_task],
        conditions=("baseline", "active_static"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at="2026-11-18T12:00:00Z",
        system_prompt=STAGE7_4_CODING_AGENT_SYSTEM_PROMPT,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=720.0,
        max_total_tokens=75_000,
    )


def create_stage7_5_verified_repair_protocol(
    task: CodingTask | None = None,
    *,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage7.5-recovery-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model_digest: str | None = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
) -> ExperimentProtocol:
    """Create the frozen Stage 7.5 native tool dispatch reliability & verified repair protocol.

    Compares Baseline vs Active STATIC under strict fail-closed parsing,
    phase-aware envelope recovery, concise thought bounds, and deduplicated tool execution.
    """
    target_task = task or TASK_ASSERT_INT
    return build_experiment_protocol(
        protocol_id=f"protocol-stage7-5-verified-repair-{target_task.task_id}-rep{repetitions}",
        tasks=[target_task],
        conditions=("baseline", "active_static"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at="2026-11-19T02:00:00Z",
        system_prompt=STAGE7_5_CODING_AGENT_SYSTEM_PROMPT,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=720.0,
        max_total_tokens=75_000,
    )


def create_stage7_6_reliability_ablation_protocol(
    task: CodingTask | None = None,
    *,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage7.5-recovery-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model_digest: str | None = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
    created_at: str = "2026-11-18T17:35:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 7.6 reliability replication & causal ablation protocol.

    Ablation arms:
      - Baseline: Unassisted exploration in clean workspace
      - Static: Passive CATALOG.md materialized in workspace root (unprompted)
      - Active Static: CATALOG.md materialized in root with explicit navigation instruction
    """
    target_task = task or TASK_ASSERT_INT
    return build_experiment_protocol(
        protocol_id=f"protocol-stage7-6-reliability-ablation-{target_task.task_id}-rep{repetitions}",
        tasks=[target_task],
        conditions=("baseline", "static", "active_static"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE7_5_CODING_AGENT_SYSTEM_PROMPT,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=1080.0,
        max_total_tokens=100_000,
    )


def create_stage8a_navigation_ablation_protocol(
    task: CodingTask | None = None,
    *,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage7.5-recovery-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model_digest: str | None = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
    created_at: str = "2026-11-18T18:30:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 8A 4-arm navigation ablation & attribution protocol.

    Ablation arms:
      - Baseline: Unassisted exploration in clean workspace
      - Passive Static: CATALOG.md materialized in workspace root (unprompted)
      - Active Static: CATALOG.md materialized in root with explicit navigation instruction
      - Prompt Control: Length-matched neutral navigation prompt in clean workspace (no catalog)
    """
    from .tasks import TASK_INT2BYTES_PROSPECTIVE

    target_task = task or TASK_INT2BYTES_PROSPECTIVE
    return build_experiment_protocol(
        protocol_id=f"protocol-stage8a-navigation-ablation-{target_task.task_id}-rep{repetitions}",
        tasks=[target_task],
        conditions=("baseline", "passive_static", "active_static", "prompt_control"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE7_5_CODING_AGENT_SYSTEM_PROMPT,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=1440.0,
        max_total_tokens=150_000,
    )


def create_stage8b_repair_reliability_protocol(
    task: CodingTask | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage8b-recovery-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model_digest: str | None = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
    created_at: str = "2026-11-19T03:30:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 8B repair reliability & leakage-free navigation protocol.

    Ablation arms:
      - Baseline: Unassisted exploration in clean workspace with leakage-free prompt
      - Passive Static: CATALOG.md in root, unguided leakage-free prompt
      - Active Static: CATALOG.md in root, explicit catalog instruction
      - Prompt Control: Clean workspace, length-matched neutral navigation prompt
    """
    from .tasks import TASK_INT2BYTES_PROSPECTIVE

    target_task = task or TASK_INT2BYTES_PROSPECTIVE
    return build_experiment_protocol(
        protocol_id=f"protocol-stage8b-repair-reliability-{target_task.task_id}-rep{repetitions}",
        tasks=[target_task],
        conditions=("baseline", "passive_static", "active_static", "prompt_control"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE8B_CODING_AGENT_SYSTEM_PROMPT,
        user_prompt_template=STAGE8B_USER_PROMPT_TEMPLATE,
        active_static_user_prompt_template=STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
        prompt_control_user_prompt_template=STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=1440.0,
        max_total_tokens=150_000,
    )


def create_stage8b1_structured_editing_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage8b1-recovery-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model_digest: str | None = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
    created_at: str = "2026-11-19T09:30:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 8B.1 structured line editing vs legacy patch protocol.

    Ablation arms:
      - legacy_editing: Legacy apply_patch tool in clean workspace
      - structured_editing: Structured replace_lines tool with 64-char sha256 verification and structured read
    Evaluated across training tasks: rsa-assert-int-bool and rsa-int2bytes-fill-size.
    """
    target_tasks = list(tasks) if tasks is not None else [TASK_ASSERT_INT, TASK_INT2BYTES_PROSPECTIVE]
    task_ids = "-".join(t.task_id for t in target_tasks)
    return build_experiment_protocol(
        protocol_id=f"protocol-stage8b1-structured-editing-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=("legacy_editing", "structured_editing"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE8B1_STRUCTURED_SYSTEM_PROMPT,
        user_prompt_template=STAGE8B1_STRUCTURED_USER_PROMPT_TEMPLATE,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=1440.0,
        max_total_tokens=150_000,
    )


def create_stage8b2_small_model_reliability_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage8b2-recovery-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model_digest: str | None = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
    created_at: str = "2026-11-19T11:00:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 8B.2 experimental integrity & small-model reliability protocol.

    Ablation arms:
      - legacy_editing: apply_patch with exact matched legacy prompt and tool schema
      - structured_editing: replace_lines with 64-char sha256 verification and structured v1 prompt
      - structured_v2_editing: replace_lines_v2 with session-scoped file_ref and structured v2 prompt
    Evaluated across training tasks rsa-assert-int-bool and rsa-int2bytes-fill-size
    under counterbalanced execution order.
    """
    target_tasks = list(tasks) if tasks is not None else [TASK_ASSERT_INT, TASK_INT2BYTES_PROSPECTIVE]
    task_ids = "-".join(t.task_id for t in target_tasks)

    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    structured_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("apply_patch", "replace_lines_v2")
    ]
    structured_v2_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("apply_patch", "replace_lines")
    ]

    arm_prompts = {
        "legacy_editing": {
            "system_prompt": STAGE8B2_LEGACY_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE8B2_LEGACY_SYSTEM_PROMPT),
            "user_prompt_template": STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": compute_tools_sha256(legacy_tools),
        },
        "structured_editing": {
            "system_prompt": STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT),
            "user_prompt_template": STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE),
            "tools_schema": structured_tools,
            "tools_schema_sha256": compute_tools_sha256(structured_tools),
        },
        "structured_v2_editing": {
            "system_prompt": STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT),
            "user_prompt_template": STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE),
            "tools_schema": structured_v2_tools,
            "tools_schema_sha256": compute_tools_sha256(structured_v2_tools),
        },
    }

    # Counterbalanced execution order:
    # Task 0 (assert_int): legacy -> structured -> structured_v2
    # Task 1 (int2bytes): structured_v2 -> structured -> legacy
    exec_order: list[tuple[str, str, int]] = []
    for idx, t in enumerate(target_tasks):
        conds = (
            ("legacy_editing", "structured_editing", "structured_v2_editing")
            if idx % 2 == 0
            else ("structured_v2_editing", "structured_editing", "legacy_editing")
        )
        for c in conds:
            exec_order.append((t.task_id, c, 1))

    return build_experiment_protocol(
        protocol_id=f"protocol-stage8b2-small-model-reliability-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=("legacy_editing", "structured_editing", "structured_v2_editing"),
        repetitions=repetitions,
        model="qwen3:4b",
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT,
        user_prompt_template=STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=1440.0,
        max_total_tokens=150_000,
    )


def create_stage9a_stronger_model_baseline_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage9-model-agnostic-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = None,
    include_structured_v2: bool = False,
    created_at: str = "2026-11-19T13:00:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 9A stronger coding model baseline protocol.

    Establishes an independent, unoptimized baseline for a stronger local model
    (default: qwen2.5-coder:7b) across training tasks rsa-assert-int-bool and
    rsa-int2bytes-fill-size using legacy apply_patch editing in a pure repo environment.
    """
    target_tasks = list(tasks) if tasks is not None else [TASK_ASSERT_INT, TASK_INT2BYTES_PROSPECTIVE]
    task_ids = "-".join(t.task_id for t in target_tasks)

    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    structured_v2_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("apply_patch", "replace_lines")
    ]

    arm_prompts: dict[str, dict[str, Any]] = {
        "baseline": {
            "system_prompt": STAGE9A_LEGACY_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9A_LEGACY_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9A_LEGACY_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9A_LEGACY_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": compute_tools_sha256(legacy_tools),
        },
    }

    if include_structured_v2:
        arm_prompts["structured_v2_editing"] = {
            "system_prompt": STAGE9A_STRUCTURED_V2_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9A_STRUCTURED_V2_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9A_STRUCTURED_V2_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9A_STRUCTURED_V2_USER_PROMPT_TEMPLATE),
            "tools_schema": structured_v2_tools,
            "tools_schema_sha256": compute_tools_sha256(structured_v2_tools),
        }
        conditions = ("baseline", "structured_v2_editing")
        exec_order: list[tuple[str, str, int]] = []
        for idx, t in enumerate(target_tasks):
            conds = ("baseline", "structured_v2_editing") if idx % 2 == 0 else ("structured_v2_editing", "baseline")
            for c in conds:
                exec_order.append((t.task_id, c, 1))
    else:
        conditions = ("baseline",)
        exec_order = [(t.task_id, "baseline", 1) for t in target_tasks]

    total_attempts = len(target_tasks) * len(conditions) * repetitions

    return build_experiment_protocol(
        protocol_id=f"protocol-stage9a-stronger-model-baseline-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=repetitions,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE9A_LEGACY_SYSTEM_PROMPT,
        user_prompt_template=STAGE9A_LEGACY_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=float(total_attempts * timeout_seconds * 1.5),
        max_total_tokens=100_000 if not include_structured_v2 else 150_000,
    )


def create_stage9a1_stronger_model_baseline_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage9-model-agnostic-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    created_at: str = "2026-11-20T01:00:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 9A.1 stronger coding model baseline protocol with verified digest.

    Establishes an empirical, unoptimized baseline for qwen2.5-coder:7b across training tasks
    rsa-assert-int-bool and rsa-int2bytes-fill-size using legacy apply_patch editing in a
    pure repository environment under strict 8-turn and 180s limits.
    """
    target_tasks = list(tasks) if tasks is not None else [TASK_ASSERT_INT, TASK_INT2BYTES_PROSPECTIVE]
    task_ids = "-".join(t.task_id for t in target_tasks)

    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]

    arm_prompts: dict[str, dict[str, Any]] = {
        "baseline": {
            "system_prompt": STAGE9A_LEGACY_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9A_LEGACY_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9A_LEGACY_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9A_LEGACY_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": compute_tools_sha256(legacy_tools),
        },
    }

    conditions = ("baseline",)
    exec_order = [(t.task_id, "baseline", 1) for t in target_tasks]
    total_attempts = len(target_tasks) * len(conditions) * repetitions

    return build_experiment_protocol(
        protocol_id=f"protocol-stage9a1-stronger-model-baseline-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=repetitions,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE9A_LEGACY_SYSTEM_PROMPT,
        user_prompt_template=STAGE9A_LEGACY_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=float(total_attempts * timeout_seconds * 1.5),
        max_total_tokens=100_000,
    )


def create_stage9b_navigation_cost_pilot_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage9-model-agnostic-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    created_at: str = "2026-11-20T02:00:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 9B 5-arm causal navigation optimization & cost-per-success protocol.

    Arms:
      - Arm A (baseline): Pure repository, standard prompt.
      - Arm B (passive_static): CATALOG.md in root, standard prompt (unprompted).
      - Arm C (active_static): CATALOG.md in root, prompt directs agent to inspect CATALOG.md.
      - Arm D (prompt_control): Pure repository, length-matched neutral navigation instruction.
      - Arm E (search_first_control): Pure repository, minimal generic instruction to use search_code / list_files.

    Tasks: rsa-assert-int-bool and rsa-int2bytes-fill-size (training split).
    Model: qwen2.5-coder:7b with verified local digest.
    Budgets: 8 turns/attempt, 180s timeout/turn, 2,700s wall clock, 250,000 tokens, $1.00 max compute.
    """
    target_tasks = list(tasks) if tasks is not None else [TASK_ASSERT_INT, TASK_INT2BYTES_PROSPECTIVE]
    task_ids = "-".join(t.task_id for t in target_tasks)

    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)

    conditions = (
        "baseline",
        "passive_static",
        "active_static",
        "prompt_control",
        "search_first_control",
    )

    arm_prompts: dict[str, dict[str, Any]] = {
        "baseline": {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        },
        "passive_static": {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        },
        "active_static": {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        },
        "prompt_control": {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        },
        "search_first_control": {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        },
    }

    # Interleaved execution order across tasks and conditions (10 attempts total)
    exec_order: list[tuple[str, str, int]] = []
    for cond in conditions:
        for t in target_tasks:
            exec_order.append((t.task_id, cond, 1))

    return build_experiment_protocol(
        protocol_id=f"protocol-stage9b-navigation-cost-pilot-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=repetitions,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        active_static_user_prompt_template=STAGE9B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
        prompt_control_user_prompt_template=STAGE9B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
        search_first_user_prompt_template=STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=2700.0,
        max_total_tokens=250_000,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage10a_adaptive_recovery_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage9-model-agnostic-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    created_at: str = "2026-11-20T05:30:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 10A 3-arm triggered adaptive navigation recovery protocol.

    Arms:
      - Arm A (baseline): Pure repository, standard prompt, gate disabled.
      - Arm B (minimal_error_hint): Pure repository, gate offers short list of real nearby package source paths on failure.
      - Arm C (adaptive_contextual_retrieval): Pure repository, gate ranks up to 3 candidate files via AST symbol matching on failure.

    Tasks: rsa-assert-int-bool (control) and rsa-int2bytes-fill-size (navigation sensitive).
    Model: qwen2.5-coder:7b with verified local digest.
    Execution order: counterbalanced across 6 attempts to neutralize warm-up and task ordering effects:
      1. rsa-assert-int-bool, baseline
      2. rsa-int2bytes-fill-size, adaptive_contextual_retrieval
      3. rsa-assert-int-bool, minimal_error_hint
      4. rsa-int2bytes-fill-size, minimal_error_hint
      5. rsa-assert-int-bool, adaptive_contextual_retrieval
      6. rsa-int2bytes-fill-size, baseline
    Budgets: 8 turns/attempt, 180s timeout/turn, 1,800s wall clock, 150,000 tokens, $1.00 max compute.
    """
    target_tasks = list(tasks) if tasks is not None else [TASK_ASSERT_INT, TASK_INT2BYTES_PROSPECTIVE]
    task_ids = "-".join(t.task_id for t in target_tasks)

    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)

    conditions = (
        "baseline",
        "minimal_error_hint",
        "adaptive_contextual_retrieval",
    )

    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }

    # Counterbalanced execution order:
    exec_order = [
        ("rsa-assert-int-bool", "baseline", 1),
        ("rsa-int2bytes-fill-size", "adaptive_contextual_retrieval", 1),
        ("rsa-assert-int-bool", "minimal_error_hint", 1),
        ("rsa-int2bytes-fill-size", "minimal_error_hint", 1),
        ("rsa-assert-int-bool", "adaptive_contextual_retrieval", 1),
        ("rsa-int2bytes-fill-size", "baseline", 1),
    ]

    return build_experiment_protocol(
        protocol_id=f"protocol-stage10a-adaptive-recovery-pilot-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=repetitions,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=1800.0,
        max_total_tokens=150_000,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage10b_development_pilot_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage9-model-agnostic-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    created_at: str = "2026-11-20T06:00:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 10B 4-arm adaptive navigation development pilot protocol.

    Evaluates cross-repository generalization across Python-RSA and TinyDB:
      - rsa-assert-int-bool (python-rsa, direct file control, training)
      - rsa-int2bytes-fill-size (python-rsa, navigation sensitive, training)
      - tinydb-operations-increment-type (tinydb, direct file control, training)
      - tinydb-queries-matches-flags (tinydb, navigation sensitive, validation)

    Conditions (4 arms):
      - Arm A: baseline (pure unassisted repository)
      - Arm B: minimal_error_hint (real nearby package source paths on failure)
      - Arm C: cheap_symbol_lookup (bounded substring/token symbol lookup without AST)
      - Arm D: adaptive_contextual_retrieval (bounded AST-ranked candidate retrieval)

    Execution order: counterbalanced across 16 attempts.
    """
    target_tasks = (
        list(tasks)
        if tasks is not None
        else [
            TASK_ASSERT_INT,
            TASK_INT2BYTES_PROSPECTIVE,
            TASK_TINYDB_OPERATIONS_INCREMENT,
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,
        ]
    )
    task_ids = "-".join(t.task_id for t in target_tasks)

    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)

    conditions = (
        "baseline",
        "minimal_error_hint",
        "cheap_symbol_lookup",
        "adaptive_contextual_retrieval",
    )

    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }

    # Counterbalanced execution order: 4 tasks x 4 arms = 16 attempts
    exec_order = [
        ("rsa-assert-int-bool", "baseline", 1),
        ("tinydb-queries-matches-flags", "adaptive_contextual_retrieval", 1),
        ("rsa-int2bytes-fill-size", "cheap_symbol_lookup", 1),
        ("tinydb-operations-increment-type", "minimal_error_hint", 1),
        ("tinydb-queries-matches-flags", "baseline", 1),
        ("rsa-assert-int-bool", "cheap_symbol_lookup", 1),
        ("tinydb-operations-increment-type", "adaptive_contextual_retrieval", 1),
        ("rsa-int2bytes-fill-size", "minimal_error_hint", 1),
        ("rsa-int2bytes-fill-size", "baseline", 1),
        ("tinydb-operations-increment-type", "cheap_symbol_lookup", 1),
        ("tinydb-queries-matches-flags", "minimal_error_hint", 1),
        ("rsa-assert-int-bool", "adaptive_contextual_retrieval", 1),
        ("tinydb-operations-increment-type", "baseline", 1),
        ("rsa-int2bytes-fill-size", "adaptive_contextual_retrieval", 1),
        ("rsa-assert-int-bool", "minimal_error_hint", 1),
        ("tinydb-queries-matches-flags", "cheap_symbol_lookup", 1),
    ]

    return build_experiment_protocol(
        protocol_id=f"protocol-stage10b-development-pilot-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=repetitions,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=3600.0,
        max_total_tokens=250_000,
        max_compute_cost_usd=Decimal("2.00"),
    )


def create_stage10b_holdout_evaluation_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage9-model-agnostic-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    created_at: str = "2026-11-20T06:00:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 10B sealed holdout evaluation protocol.

    NOTE: This protocol is registered and frozen for future evaluation, but must NOT be
    executed during Stage 10B development without explicit operator review.

    Sealed tasks:
      - rsa-byte-size-negative (python-rsa holdout)
      - tinydb-storage-readonly-write (tinydb holdout)

    Conditions (4 arms):
      - baseline
      - minimal_error_hint
      - cheap_symbol_lookup
      - adaptive_contextual_retrieval

    Execution order: counterbalanced across 8 attempts.
    """
    target_tasks = (
        list(tasks)
        if tasks is not None
        else [
            TASK_BYTE_SIZE,
            TASK_TINYDB_STORAGE_READONLY_WRITE,
        ]
    )
    task_ids = "-".join(t.task_id for t in target_tasks)

    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)

    conditions = (
        "baseline",
        "minimal_error_hint",
        "cheap_symbol_lookup",
        "adaptive_contextual_retrieval",
    )

    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }

    exec_order = [
        ("rsa-byte-size-negative", "baseline", 1),
        ("tinydb-storage-readonly-write", "adaptive_contextual_retrieval", 1),
        ("rsa-byte-size-negative", "cheap_symbol_lookup", 1),
        ("tinydb-storage-readonly-write", "minimal_error_hint", 1),
        ("rsa-byte-size-negative", "minimal_error_hint", 1),
        ("tinydb-storage-readonly-write", "cheap_symbol_lookup", 1),
        ("rsa-byte-size-negative", "adaptive_contextual_retrieval", 1),
        ("tinydb-storage-readonly-write", "baseline", 1),
    ]

    return build_experiment_protocol(
        protocol_id=f"protocol-stage10b-holdout-evaluation-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=repetitions,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=1800.0,
        max_total_tokens=150_000,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage10d_prospective_benchmark_protocol(
    tasks: Sequence[CodingTask] | None = None,
    repetitions: int = 1,
    max_turns: int = 8,
    timeout_seconds: float = 180.0,
    max_truncation_recoveries: int = 1,
    max_no_tool_recoveries: int = 2,
    max_invalid_arg_recoveries: int = 2,
    recovery_policy_version: str = "stage9-model-agnostic-v1",
    parser_policy_version: str = "stage7.3-parser-v1",
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    created_at: str = "2026-11-20T08:00:00Z",
) -> ExperimentProtocol:
    """Create the frozen Stage 10D two-arm prospective validation benchmark protocol.

    Compares Baseline vs Adaptive Contextual Retrieval on independent, unexposed
    validation tasks under strict fail-closed preflight and identical model conditions.

    Arms (2 primary arms):
      - baseline
      - adaptive_contextual_retrieval

    Evaluated tasks (unexposed validation split):
      - rsa-byte-size-negative (python-rsa validation, navigation sensitive)
      - tinydb-queries-matches-flags (tinydb validation, navigation sensitive)

    Execution order: counterbalanced Latin square across 4 attempts.
    """
    target_tasks = (
        list(tasks)
        if tasks is not None
        else [
            TASK_BYTE_SIZE,
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,
        ]
    )
    task_ids = "-".join(t.task_id for t in target_tasks)

    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)

    conditions = (
        "baseline",
        "adaptive_contextual_retrieval",
    )

    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }

    exec_order = [
        ("rsa-byte-size-negative", "baseline", 1),
        ("tinydb-queries-matches-flags", "adaptive_contextual_retrieval", 1),
        ("tinydb-queries-matches-flags", "baseline", 1),
        ("rsa-byte-size-negative", "adaptive_contextual_retrieval", 1),
    ]

    return build_experiment_protocol(
        protocol_id=f"protocol-stage10d-prospective-benchmark-{task_ids}-rep{repetitions}",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=repetitions,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=max_truncation_recoveries,
        max_no_tool_recoveries=max_no_tool_recoveries,
        max_invalid_arg_recoveries=max_invalid_arg_recoveries,
        recovery_policy_version=recovery_policy_version,
        parser_policy_version=parser_policy_version,
        model_digest=model_digest,
        max_total_wall_clock_seconds=1200.0,
        max_total_tokens=100_000,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage11b_tool_reliability_protocol(
    tasks: Sequence[CodingTask] | None = None,
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    revision: int = 3,
) -> ExperimentProtocol:
    """Create the frozen Stage 11B two-arm tool-reliability development protocol.

    Revision 1 was aborted by the runner after an Ollama HTTP 500 (the provider
    could not parse a model tool call). Revision 2 freezes the same tasks, arms,
    order and budgets for a fresh run of the harness that recovers from that
    error in the reliable_tools arm. Revision 2 stopped at the same attempt: the
    actual provider error was an aborted generation (token repeat limit), not a
    parse error. Revision 3 runs the harness that also recovers from aborted
    generations. All revisions are separate experiments.

    Arms differ only in the tool-call reliability layer:
      - baseline: Stage 10F baseline prompts, tools, recovery and parser policies
      - reliable_tools: identical, plus ``aurolio.reliability.ToolCallGuard``
        (argument repair, path resolution, typed errors, repeated-call blocking)

    Tasks are the three Stage 10F development tasks (already exposed in earlier
    development runs). Sealed holdout tasks are deliberately excluded. Each task
    runs once per arm in two repetitions; the second repetition reverses the
    order, so both arms have the same mean position.
    """
    target_tasks = (
        list(tasks)
        if tasks is not None
        else [TASK_ASSERT_INT, TASK_BYTE_SIZE, TASK_TINYDB_QUERIES_MATCHES_FLAGS]
    )
    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)
    conditions = ("baseline", "reliable_tools")
    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }
    first: list[tuple[str, str, int]] = []
    for index, task in enumerate(target_tasks):
        pair = conditions if index % 2 == 0 else tuple(reversed(conditions))
        first.extend((task.task_id, cond, 1) for cond in pair)
    exec_order = first + [(task_id, cond, 2) for task_id, cond, _ in reversed(first)]

    return build_experiment_protocol(
        protocol_id="protocol-stage11b-tool-reliability-development-rep2"
        + ("" if revision == 1 else f"-v{revision}"),
        tasks=target_tasks,
        conditions=conditions,
        repetitions=2,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=8,
        timeout_seconds=35.0,
        allow_local_inference=True,
        created_at={1: "2026-12-01T00:00:00Z", 2: "2026-12-01T01:00:00Z"}.get(revision, "2026-12-01T02:00:00Z"),
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=1,
        max_no_tool_recoveries=2,
        max_invalid_arg_recoveries=2,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        model_digest=model_digest,
        max_total_wall_clock_seconds=900.0,
        max_total_tokens=200_000,
        max_context_tokens_per_turn=4096,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage11b_early_stop_protocol(
    tasks: Sequence[CodingTask] | None = None,
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
) -> ExperimentProtocol:
    """Create the frozen Stage 11B four-arm early-stopping development protocol.

    Arms share the Stage 10F baseline prompts, tool schema, recovery and parser
    policies, model and graders:
      - baseline
      - early_stop: baseline plus ``aurolio.stopping.AttemptMonitor`` (primary comparison)
      - reliable_tools: baseline plus ``aurolio.reliability.ToolCallGuard``
      - reliable_early_stop: both

    Tasks: the three Stage 11B v3 development tasks, on whose earlier traces the
    stop limits were chosen, plus two training tasks not used in v3
    (rsa-int2bytes-fill-size, tinydb-operations-increment-type). No holdout task.
    One repetition: at temperature zero the v3 repetitions were identical.
    Arm order rotates across tasks (Latin square), so every arm takes each
    position once in the first four tasks.
    """
    target_tasks = (
        list(tasks)
        if tasks is not None
        else [
            TASK_ASSERT_INT,
            TASK_BYTE_SIZE,
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,
            TASK_INT2BYTES_PROSPECTIVE,
            TASK_TINYDB_OPERATIONS_INCREMENT,
        ]
    )
    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)
    conditions = ("baseline", "early_stop", "reliable_tools", "reliable_early_stop")
    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }
    exec_order = [
        (task.task_id, conditions[(index + offset) % len(conditions)], 1)
        for index, task in enumerate(target_tasks)
        for offset in range(len(conditions))
    ]
    return build_experiment_protocol(
        protocol_id="protocol-stage11b-early-stop-development-rep1",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=1,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=8,
        timeout_seconds=35.0,
        allow_local_inference=True,
        created_at="2026-12-01T03:00:00Z",
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=1,
        max_no_tool_recoveries=2,
        max_invalid_arg_recoveries=2,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        model_digest=model_digest,
        max_total_wall_clock_seconds=1200.0,
        max_total_tokens=300_000,
        max_context_tokens_per_turn=4096,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage11b_test_feedback_protocol(
    tasks: Sequence[CodingTask] | None = None,
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    revision: int = 2,
) -> ExperimentProtocol:
    """Create the frozen Stage 11B four-arm test-feedback development protocol.

    All arms share the Stage 10F baseline prompts, tools, policies, model and graders:
      - baseline
      - early_stop: stop after the first failed test run (Stage 11B part 2)
      - retry_early_stop: allow one corrected patch after a failed test run, raw test output
      - feedback_early_stop: the same retry, with ``aurolio.test_feedback`` replacing the raw
        output (primary treatment; primary comparison against retry_early_stop)

    The retry arm separates the value of a second attempt from the value of the feedback.
    Tasks and order follow the Stage 11B early-stop protocol. No holdout task.

    In revision 1 the feedback never reached the model: the only failed test run
    was an import crash with no unittest header, and the raw output was cut to its
    first 4,096 characters. Revision 2 runs the harness that parses import and
    syntax crashes from the tail of the full output (feedback arm only).
    """
    target_tasks = (
        list(tasks)
        if tasks is not None
        else [
            TASK_ASSERT_INT,
            TASK_BYTE_SIZE,
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,
            TASK_INT2BYTES_PROSPECTIVE,
            TASK_TINYDB_OPERATIONS_INCREMENT,
        ]
    )
    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)
    conditions = ("baseline", "early_stop", "retry_early_stop", "feedback_early_stop")
    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }
    exec_order = [
        (task.task_id, conditions[(index + offset) % len(conditions)], 1)
        for index, task in enumerate(target_tasks)
        for offset in range(len(conditions))
    ]
    return build_experiment_protocol(
        protocol_id="protocol-stage11b-test-feedback-development-rep1" + ("" if revision == 1 else f"-v{revision}"),
        tasks=target_tasks,
        conditions=conditions,
        repetitions=1,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=8,
        timeout_seconds=35.0,
        allow_local_inference=True,
        created_at="2026-12-01T04:00:00Z" if revision == 1 else "2026-12-01T05:00:00Z",
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=1,
        max_no_tool_recoveries=2,
        max_invalid_arg_recoveries=2,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        model_digest=model_digest,
        max_total_wall_clock_seconds=1200.0,
        max_total_tokens=300_000,
        max_context_tokens_per_turn=4096,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage11b_edit_guard_protocol(
    tasks: Sequence[CodingTask] | None = None,
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
) -> ExperimentProtocol:
    """Create the frozen Stage 11B four-arm edit-guard development protocol.

    All arms share the Stage 10F baseline prompts, tools, policies, model and graders:
      - baseline
      - early_stop: stop after the first failed test run
      - guarded_early_stop: early_stop plus ``aurolio.edit_guard`` on apply_patch
        (primary treatment; primary comparison against early_stop)
      - guarded_feedback_early_stop: edit guard, structured test feedback, and one
        corrected patch after a failed test run

    Tasks and order follow the Stage 11B early-stop protocol. No holdout task.
    """
    target_tasks = (
        list(tasks)
        if tasks is not None
        else [
            TASK_ASSERT_INT,
            TASK_BYTE_SIZE,
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,
            TASK_INT2BYTES_PROSPECTIVE,
            TASK_TINYDB_OPERATIONS_INCREMENT,
        ]
    )
    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)
    conditions = ("baseline", "early_stop", "guarded_early_stop", "guarded_feedback_early_stop")
    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }
    exec_order = [
        (task.task_id, conditions[(index + offset) % len(conditions)], 1)
        for index, task in enumerate(target_tasks)
        for offset in range(len(conditions))
    ]
    return build_experiment_protocol(
        protocol_id="protocol-stage11b-edit-guard-development-rep1",
        tasks=target_tasks,
        conditions=conditions,
        repetitions=1,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=8,
        timeout_seconds=35.0,
        allow_local_inference=True,
        created_at="2026-12-01T06:00:00Z",
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=1,
        max_no_tool_recoveries=2,
        max_invalid_arg_recoveries=2,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        model_digest=model_digest,
        max_total_wall_clock_seconds=1200.0,
        max_total_tokens=300_000,
        max_context_tokens_per_turn=4096,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage11b_stronger_model_protocol(
    model_digest: str,
    tasks: Sequence[CodingTask] | None = None,
    model: str = "qwen2.5-coder:14b",
    conditions: Sequence[str] = ("baseline", "early_stop", "guarded_early_stop"),
    variant: str | None = None,
    created_at: str = "2026-12-01T07:00:00Z",
    max_tokens: int = 4096,
    timeout_seconds: float = 120.0,
) -> ExperimentProtocol:
    """Create the Stage 11B stronger-model development protocol.

    Same tasks, prompts, tools, policies, graders and 4,096-token context
    reservation as the 7B Stage 11B protocols, with a stronger model pinned by
    digest. Freeze it to JSON only after the model is installed and its digest
    is known. Arms:
      - baseline
      - early_stop
      - guarded_early_stop (the recommended Stage 11B setting)

    Pre-registered Stage 11B exit criterion: the baseline arm verifies at least
    3 of the 5 tasks. Secondary: early stopping loses no repair that the baseline
    makes, and cost per verified repair is reported for every arm.
    Per-turn timeout and overall wall budget are raised for slower models.
    """
    if not model_digest or len(model_digest) != 64 or any(c not in "0123456789abcdef" for c in model_digest):
        raise ValueError("model_digest must be the full 64-character sha256 of the installed model")
    target_tasks = (
        list(tasks)
        if tasks is not None
        else [
            TASK_ASSERT_INT,
            TASK_BYTE_SIZE,
            TASK_TINYDB_QUERIES_MATCHES_FLAGS,
            TASK_INT2BYTES_PROSPECTIVE,
            TASK_TINYDB_OPERATIONS_INCREMENT,
        ]
    )
    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)
    conditions = tuple(conditions)
    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }
    exec_order = [
        (task.task_id, conditions[(index + offset) % len(conditions)], 1)
        for index, task in enumerate(target_tasks)
        for offset in range(len(conditions))
    ]
    safe_model = model.replace(":", "-").replace("/", "-")
    return build_experiment_protocol(
        protocol_id=f"protocol-stage11b-stronger-model-{safe_model}-rep1" + (f"-{variant}" if variant else ""),
        tasks=target_tasks,
        conditions=conditions,
        repetitions=1,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=8,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at,
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=1,
        max_no_tool_recoveries=2,
        max_invalid_arg_recoveries=2,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        model_digest=model_digest,
        max_total_wall_clock_seconds=3600.0,
        max_total_tokens=300_000,
        max_context_tokens_per_turn=4096,
        max_compute_cost_usd=Decimal("2.00"),
    )


def stage11c_smoke_task_ids(catalog: dict[str, Any], per_repo: int = 2, total: int = 4) -> list[str]:
    """Deterministic smoke selection: training-split behavior tasks, round-robin across repositories."""
    by_repo: dict[str, list[str]] = {}
    for entry in sorted(catalog["tasks"], key=lambda e: e["task_id"]):
        if entry["split"] == "training" and entry.get("defect_kind") == "behavior":
            by_repo.setdefault(entry["repo"], []).append(entry["task_id"])
    chosen: list[str] = []
    for round_index in range(per_repo):
        for repo in sorted(by_repo):
            if round_index < len(by_repo[repo]) and len(chosen) < total:
                chosen.append(by_repo[repo][round_index])
    return chosen


def create_stage11c_mined_smoke_protocol(
    tasks: Sequence[CodingTask],
    model: str = "qwen2.5-coder:7b",
    model_digest: str | None = "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
) -> ExperimentProtocol:
    """Stage 11C end-to-end smoke protocol on mined tasks: baseline vs guarded_early_stop.

    Checks that mined tasks run through the frozen-protocol runner, sandboxed test
    execution, independent grading and evidence export. Descriptive only.
    """
    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)
    conditions = ("baseline", "guarded_early_stop")
    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }
    exec_order = [
        (task.task_id, conditions[(index + offset) % len(conditions)], 1)
        for index, task in enumerate(tasks)
        for offset in range(len(conditions))
    ]
    return build_experiment_protocol(
        protocol_id="protocol-stage11c-mined-smoke-rep1",
        tasks=list(tasks),
        conditions=conditions,
        repetitions=1,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=8,
        timeout_seconds=35.0,
        allow_local_inference=True,
        created_at="2026-12-01T08:00:00Z",
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=1,
        max_no_tool_recoveries=2,
        max_invalid_arg_recoveries=2,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        model_digest=model_digest,
        max_total_wall_clock_seconds=1200.0,
        max_total_tokens=200_000,
        max_context_tokens_per_turn=4096,
        max_compute_cost_usd=Decimal("1.00"),
    )


def create_stage11c_mined_baseline_protocol(
    model_digest: str,
    tasks: Sequence[CodingTask],
    model: str = "qwen2.5-coder:14b",
    split: str = "validation",
    revision: int = 2,
    max_turns: int = 8,
    conditions: Sequence[str] = ("baseline", "guarded_early_stop"),
    variant: str | None = None,
    created_at: str | None = None,
    repetitions: int = 1,
    timeout_seconds: float = 180.0,
    confirmatory: bool = False,
) -> ExperimentProtocol:
    """Create the Stage 11C stronger-model protocol on mined tasks of one split.

    Arms: baseline and guarded_early_stop (the recommended Stage 11B setting), in
    alternating order across tasks. Mined tasks use sandboxed test execution and
    reads bounded to 150 lines; the context reservation is 16,384 tokens because
    upstream files are large.

    Pre-registered analysis (fixed before any run on this split):
      1. Baseline verified-repair rate with a 95% interval, clustered by repository.
      2. Repairs lost by guarded_early_stop relative to baseline, task by task.
         Early stopping passes if it loses at most 5 percentage points of repairs.
      3. Total tokens, wall time and modeled compute per verified repair for each arm.
    Holdout tasks are never used here.

    Revision 1 (4,096 output tokens per turn) stopped after 39 of 94 attempts: one
    Qwen2.5-Coder 14B generation outran the 180-second turn timeout, so its usage
    could not be verified and the runner halted. Revision 2 caps output at 1,024
    tokens per turn (a tool call needs far fewer) and is otherwise identical.

    ``confirmatory=True`` is the only way to build it on the holdout split
    (Stage 11J). It is meant for one pre-registered run of settings already fixed
    on development tasks; nothing may be tuned on its results.

    ``max_turns`` other than 8 gives the Stage 11D turn-budget follow-up: the same
    revision-2 design with only the per-attempt turn limit changed (and overall
    budgets scaled so they cannot bind). Mined-task attempts also end when the
    prompt nears the context reservation, instead of being truncated silently.
    """
    if not model_digest or len(model_digest) != 64 or any(c not in "0123456789abcdef" for c in model_digest):
        raise ValueError("model_digest must be the full 64-character sha256 of the installed model")
    if split == "holdout" and not confirmatory:
        raise ValueError("the Stage 11C development protocol must not use holdout tasks")
    if confirmatory and split != "holdout":
        raise ValueError("a confirmatory protocol must use the holdout split")
    target_tasks = [t for t in tasks if t.split == split]
    if not target_tasks:
        raise ValueError(f"no mined tasks in split {split!r}")
    legacy_tools = [
        s for s in CODING_TOOL_SCHEMAS
        if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
    ]
    legacy_tools_sha = compute_tools_sha256(legacy_tools)
    conditions = tuple(conditions)
    arm_prompts: dict[str, dict[str, Any]] = {
        cond: {
            "system_prompt": STAGE9B_SYSTEM_PROMPT,
            "system_prompt_sha256": compute_str_sha256(STAGE9B_SYSTEM_PROMPT),
            "user_prompt_template": STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
            "user_prompt_template_sha256": compute_str_sha256(STAGE9B_BASELINE_USER_PROMPT_TEMPLATE),
            "tools_schema": legacy_tools,
            "tools_schema_sha256": legacy_tools_sha,
        }
        for cond in conditions
    }
    first_pass = [
        (task.task_id, conditions[(index + offset) % len(conditions)])
        for index, task in enumerate(target_tasks)
        for offset in range(len(conditions))
    ]
    # Repetitions alternate forward and reversed order so every arm keeps the same mean position.
    exec_order = [
        (task_id, condition, rep)
        for rep in range(1, repetitions + 1)
        for task_id, condition in (first_pass if rep % 2 == 1 else list(reversed(first_pass)))
    ]
    safe_model = model.replace(":", "-").replace("/", "-")
    return build_experiment_protocol(
        protocol_id=f"protocol-stage11c-mined-{split}-{safe_model}-rep1"
        + ("" if revision == 1 else f"-v{revision}")
        + ("" if max_turns == 8 else f"-turns{max_turns}")
        + (f"-{variant}" if variant else "")
        + ("" if repetitions == 1 else f"-rep{repetitions}"),
        tasks=target_tasks,
        conditions=conditions,
        repetitions=repetitions,
        model=model,
        endpoint="http://127.0.0.1:11434",
        max_turns=max_turns,
        max_tokens=4096 if revision == 1 else 1024,
        timeout_seconds=timeout_seconds,
        allow_local_inference=True,
        created_at=created_at or (
            "2026-12-01T09:00:00Z" if revision == 1
            else "2026-12-01T12:00:00Z" if max_turns == 8
            else "2026-12-01T15:00:00Z"
        ),
        system_prompt=STAGE9B_SYSTEM_PROMPT,
        user_prompt_template=STAGE9B_BASELINE_USER_PROMPT_TEMPLATE,
        arm_prompts=arm_prompts,
        execution_order_override=exec_order,
        max_truncation_recoveries=1,
        max_no_tool_recoveries=2,
        max_invalid_arg_recoveries=2,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        model_digest=model_digest,
        max_total_wall_clock_seconds=14_400.0 if max_turns == 8 else 28_800.0,
        max_total_tokens=4_000_000 if max_turns == 8 else 12_000_000,
        max_context_tokens_per_turn=16_384,
        max_compute_cost_usd=Decimal("10.00") if max_turns == 8 else Decimal("20.00"),
    )
