"""Auditable Evidence Bundle format and offline cryptographic verifier for TokenPilot benchmarks.

Enforces reproducibility, cryptographic integrity, split isolation, economic
recalculation, attempt-matrix completeness, and privacy boundaries for coding-agent runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import httpx2

from .benchmark.runner import BenchmarkReport
from .benchmark.tasks import (
    BENCHMARK_REPO_COMMIT,
    BENCHMARK_REPO_LICENSE,
    BENCHMARK_REPO_NAME,
    BENCHMARK_REPO_UPSTREAM,
)
from .ollama_agent import OllamaAgentConfig
from .optimization.candidates import candidate_identity

EVIDENCE_SCHEMA_VERSION = "tokenpilot-evidence-v1"
MANIFEST_FILENAME = "manifest.json"
RUNS_FILENAME = "runs.jsonl"
SUMMARY_FILENAME = "summary.json"
METHODOLOGY_FILENAME = "methodology.md"
CHECKSUMS_FILENAME = "checksums.sha256"

REQUIRED_BUNDLE_FILES = (
    MANIFEST_FILENAME,
    RUNS_FILENAME,
    SUMMARY_FILENAME,
    METHODOLOGY_FILENAME,
    CHECKSUMS_FILENAME,
)

EXPECTED_CHECKSUM_FILES = frozenset({
    MANIFEST_FILENAME,
    METHODOLOGY_FILENAME,
    RUNS_FILENAME,
    SUMMARY_FILENAME,
})

DATA_ORIGIN_SYNTHETIC = "synthetic_fixture"
DATA_ORIGIN_OBSERVED = "observed_local"
DATA_ORIGIN_ATTESTED = "externally_attested"
VALID_DATA_ORIGINS = frozenset({
    DATA_ORIGIN_SYNTHETIC,
    DATA_ORIGIN_OBSERVED,
    DATA_ORIGIN_ATTESTED,
})

SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")
DIGEST_PATTERN = re.compile(r"^(sha256:[0-9a-f]{64}|[0-9a-f]{64})$")
KNOWN_ARCHITECTURE_STRINGS = frozenset({
    "arm64",
    "bert",
    "gemma",
    "gpt",
    "llama",
    "mistral",
    "qwen",
    "qwen2",
    "qwen3",
    "x86_64",
})

PRIVACY_SUSPICIOUS_PATTERNS = (
    ("<think>", "raw <think> block"),
    ("</think>", "raw </think> block"),
    ('"thinking":', "private thinking field"),
    ("'thinking':", "private thinking field"),
    ("sk-ant-", "Anthropic API credential"),
    ("Bearer ", "HTTP Bearer authorization token"),
    ("ghp_", "GitHub personal access token"),
    ("gho_", "GitHub OAuth token"),
    ("AKIA", "AWS access key"),
    ("-----BEGIN ", "private cryptographic key"),
)

MANIFEST_ALLOWED_KEYS = frozenset({
    "attempt_matrix",
    "benchmark_repo",
    "bundle_id",
    "candidate_provenance",
    "configuration",
    "configuration_provenance",
    "created_at",
    "data_origin",
    "environment",
    "file_manifest",
    "preregistration_commitment_sha256",
    "protocol",
    "schema_version",
    "selected_candidate",
    "selected_decision",
    "splits",
    "tokenpilot_dirty_working_tree",
    "tokenpilot_git_commit",
    "uncertainty_and_limitations",
})

SUMMARY_ALLOWED_KEYS = frozenset({
    "benchmark_mode",
    "bundle_id",
    "comparison_eligible",
    "conditions",
    "data_origin",
    "measurable_run",
    "optimization_overhead",
    "schema_version",
    "selected_candidate",
    "selected_decision",
    "selection_rationale",
    "tokenpilot_delta_vs_baseline",
    "tokenpilot_delta_vs_static",
    "validation_evaluations",
})

VALID_CONFIGURATION_PROVENANCES = frozenset({
    "authenticated_runtime",
    "reconstructed_posthoc",
    "supplied_config",
    "unverified_default",
})

RUN_ALLOWED_KEYS = frozenset({
    # Stage 11H localizer hint: version, hint text, top file and the localization time
    # (already included in wall_clock_ms)
    "localizer",
    # Stage 11B tool-reliability telemetry (present only for runs recorded with the layer)
    "tool_reliability",
    "tool_call_repairs",
    "blocked_repeat_calls",
    "rejected_tool_calls",
    "tool_error_categories",
    "provider_errors_recovered",
    "provider_tool_parse_errors",  # name used by the archived Stage 11B v2 bundle
    "usage_upper_bound_tokens",
    "early_stop_policy",
    "early_stop_reason",
    "test_feedback",
    "test_feedback_count",
    "edit_guard",
    "edit_guard_reindented",
    "edit_guard_rejected",
    "accessed_navigation_artifact",
    "adaptive_gate_interventions",
    "adaptive_gate_overhead_ms",
    "adaptive_gate_state",
    "adaptive_gate_strategy",
    "adaptive_gate_triggered",
    "attempt_id",
    "cache_telemetry_complete",
    "cached_tokens",
    "condition",
    "content_json_tool_calls",
    "distinct_files_read",
    "effective_treatment",
    "envelope_tool_calls",
    "execution_phase",
    "failed_tool_calls",
    "failure_reason",
    "first_catalog_read_turn",
    "first_target_read_turn",
    "input_tokens",
    "integrity_verified",
    "localized_target_file",
    "model",
    "model_digest",
    "model_duration_ms",
    "modified_files",
    "native_tool_calls",
    "navigation_artifact_access_count",
    "navigation_artifact_paths",
    "output_tokens",
    "patch_applied_count",
    "recovery_attempts",
    "repetition",
    "search_tool_calls",
    "split",
    "success",
    "task_id",
    "telemetry_complete",
    "tokens_before_first_target_read",
    "tool_calls",
    "total_tokens",
    "turn_diagnostics",
    "turns",
    "uncached_tokens",
    "valid_patch_submitted",
    "wall_clock_ms",
})


def compute_file_sha256(path: Path) -> str:
    """Compute standard SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_data_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest for byte content."""
    return hashlib.sha256(data).hexdigest()


def is_ignored_untracked_path(rel_path: str) -> bool:
    """Check if an untracked git path is a known generated output, cache, or scratch file.

    Untracked files in source, test, protocol, config, or benchmark repo paths are NOT
    ignored and will cause the working tree to be considered dirty.
    """
    p = rel_path.strip().strip('"').replace("\\", "/")
    if (
        p.startswith((
            "benchmarks/evidence/",
            ".tokenpilot/",
            "scratch/",
            ".pytest_cache/",
            ".ruff_cache/",
            ".hypothesis/",
            "htmlcov/",
            ".coverage.",
        ))
        or p.endswith((".pyc", "/.DS_Store"))
        or "/__pycache__/" in f"/{p}/"
        or p in (".DS_Store", ".coverage")
    ):
        return True

    # Benchmark report JSON files directly under benchmarks/ (not in benchmarks/protocols/ or benchmarks/repos/)
    if (
        p.startswith("benchmarks/")
        and p.endswith(".json")
        and not p.startswith("benchmarks/protocols/")
        and not p.startswith("benchmarks/repos/")
    ):
        sub_path = p[len("benchmarks/"):]
        if "/" not in sub_path:
            return True

    return False


def get_git_metadata(repo_path: Path | None = None) -> dict[str, Any]:
    """Capture TokenPilot git commit and dirty status safely without crashing.

    Evaluates full git porcelain status without -uno, explicitly ignoring designated
    output, scratch, and cache directories while flagging untracked inputs in source,
    test, protocol, and repo directories as dirty.
    Fails closed: if git inspection fails or returns unknown commit, marks is_dirty=True.
    """
    target = repo_path or Path(__file__).resolve().parents[2]
    try:
        commit_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(target),
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(target),
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
        commit = commit_proc.stdout.strip() if commit_proc.returncode == 0 else "unknown"
        is_dirty = False
        if status_proc.returncode == 0 and commit_proc.returncode == 0 and commit != "unknown":
            for raw_line in status_proc.stdout.splitlines():
                line = raw_line.rstrip()
                if not line:
                    continue
                code = line[:2]
                path_str = line[3:].strip()
                if code == "??":
                    if not is_ignored_untracked_path(path_str):
                        is_dirty = True
                        break
                else:
                    is_dirty = True
                    break
        else:
            is_dirty = True

        return {
            "git_commit": commit,
            "is_dirty": is_dirty,
        }
    except (subprocess.SubprocessError, OSError):
        return {
            "git_commit": "unknown",
            "is_dirty": True,
        }


def get_platform_metadata() -> dict[str, Any]:
    """Capture OS, machine architecture, and python runtime metadata."""
    return {
        "architecture": platform.machine(),
        "hardware_metadata": {
            "cpu_count": os.cpu_count(),
            "platform_details": platform.platform(),
        },
        "os": platform.system(),
        "os_release": platform.release(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
    }


def get_ollama_metadata(
    endpoint: str = "http://127.0.0.1:11434",
    model: str = "qwen3:4b",
    http_client: httpx2.Client | None = None,
) -> dict[str, Any]:
    """Safely probe local Ollama instance for version and model digest if reachable."""
    ollama_version: str | None = None
    model_digest: str | None = None

    client_to_close = None
    client = http_client
    if client is None:
        try:
            client = httpx2.Client(base_url=endpoint, timeout=2.0)
            client_to_close = client
        except (httpx2.HTTPError, OSError):
            client = None

    if client is not None:
        try:
            v_resp = client.get("/api/version")
            if v_resp.status_code == 200:
                data = v_resp.json()
                if isinstance(data, dict):
                    ollama_version = str(data.get("version", "")) or None
        except (httpx2.HTTPError, OSError, ValueError):
            pass

        try:
            show_resp = client.post("/api/show", json={"name": model})
            if show_resp.status_code == 200:
                sdata = show_resp.json()
                if isinstance(sdata, dict):
                    raw_digest = sdata.get("digest") or sdata.get("details", {}).get("parent_model")
                    if raw_digest and isinstance(raw_digest, str):
                        clean_digest = raw_digest.strip()
                        if DIGEST_PATTERN.match(clean_digest):
                            model_digest = clean_digest
        except (httpx2.HTTPError, OSError, ValueError):
            pass

        if model_digest is None:
            try:
                tags_resp = client.get("/api/tags")
                if tags_resp.status_code == 200:
                    tdata = tags_resp.json()
                    if isinstance(tdata, dict) and "models" in tdata:
                        for m in tdata["models"]:
                            if isinstance(m, dict) and (m.get("name") == model or m.get("model") == model):
                                raw_digest = m.get("digest")
                                if raw_digest and isinstance(raw_digest, str):
                                    clean_digest = raw_digest.strip()
                                    if DIGEST_PATTERN.match(clean_digest):
                                        model_digest = clean_digest
                                        break
            except (httpx2.HTTPError, OSError, ValueError):
                pass

    if client_to_close is not None:
        client_to_close.close()

    meta = get_platform_metadata()
    meta.update({
        "model_digest": model_digest,
        "model_id": model,
        "ollama_version": ollama_version,
    })
    if model_digest is None:
        meta["model_digest_limitation"] = (
            "Authoritative model digest was not available from Ollama tags/show API; "
            "model execution is authenticated by model name string only."
        )
    return meta


def compute_benchmark_config_sha256(
    config: OllamaAgentConfig | dict[str, Any],
    compute_rate: Decimal | None = None,
) -> str:
    """Compute canonical SHA-256 fingerprint of the frozen benchmark configuration.

    Independently computable from either an OllamaAgentConfig instance or the
    manifest configuration dictionary.
    """
    if isinstance(config, dict):
        rate = config.get("local_compute_rate_usd_per_hour", "2.00")
        canonical: dict[str, Any] = {
            "allow_local_inference": bool(config.get("allow_local_inference", False)),
            "endpoint": str(config.get("endpoint", "")),
            "local_compute_rate_usd_per_hour": str(rate),
            "max_tokens": int(config.get("max_tokens", 4096)),
            "max_turns": int(config.get("max_turns", 8)),
            "model": str(config.get("model", "")),
            "temperature": float(config.get("temperature", 0.0)),
            "think": bool(config.get("think", False)),
            "timeout_seconds": float(config.get("timeout_seconds", 180.0)),
        }
        if "max_truncation_recoveries" in config:
            canonical["max_truncation_recoveries"] = int(config["max_truncation_recoveries"])
        if "max_no_tool_recoveries" in config:
            canonical["max_no_tool_recoveries"] = int(config["max_no_tool_recoveries"])
        if "max_invalid_arg_recoveries" in config:
            canonical["max_invalid_arg_recoveries"] = int(config["max_invalid_arg_recoveries"])
        if "recovery_policy_version" in config:
            canonical["recovery_policy_version"] = str(config["recovery_policy_version"])
        if "parser_policy_version" in config:
            canonical["parser_policy_version"] = str(config["parser_policy_version"])
    else:
        rate = compute_rate or Decimal("2.00")
        canonical = {
            "allow_local_inference": config.allow_local_inference,
            "endpoint": config.endpoint,
            "local_compute_rate_usd_per_hour": str(rate),
            "max_tokens": config.max_tokens,
            "max_turns": config.max_turns,
            "model": config.model,
            "temperature": config.temperature,
            "think": config.think,
            "timeout_seconds": config.timeout_seconds,
        }
        if getattr(config, "recovery_policy_version", None) is not None:
            canonical["max_truncation_recoveries"] = config.max_truncation_recoveries
            canonical["max_no_tool_recoveries"] = config.max_no_tool_recoveries
            canonical["max_invalid_arg_recoveries"] = config.max_invalid_arg_recoveries
            canonical["recovery_policy_version"] = config.recovery_policy_version
            canonical["parser_policy_version"] = config.parser_policy_version
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def render_methodology_markdown(
    bundle_id: str,
    model_id: str,
    benchmark_repo_name: str,
    benchmark_repo_commit: str,
    splits_meta: dict[str, Any],
    compute_rate: Decimal,
    data_origin: str = DATA_ORIGIN_OBSERVED,
) -> str:
    """Render human-readable methodology and epistemological boundary documentation."""
    is_sealed = splits_meta.get("holdout_sealed", False)
    mode = splits_meta.get("benchmark_mode", "independent_benchmark")

    lines = [
        "# TokenPilot Verifiable Benchmark Methodology & Epistemological Audit Trail",
        "",
        f"**Bundle Identifier:** `{bundle_id}`  ",
        f"**Schema Version:** `{EVIDENCE_SCHEMA_VERSION}`  ",
        f"**Data Origin Classification:** `{data_origin}`  ",
        f"**Target Model:** `{model_id}`  ",
        f"**Benchmark Repository:** `{benchmark_repo_name}` (`{benchmark_repo_commit[:12]}`)  ",
        f"**Benchmark Mode:** `{mode}` (Holdout Sealed: `{is_sealed}`)  ",
        f"**Local Compute Rate:** `${compute_rate:.2f} / hour`  ",
        "",
        "---",
        "",
        "## 1. Data Origin Classification & Evidence Tiers",
        "",
        "- `synthetic_fixture`: Deterministic simulated run logs or synthetic fixtures for schema testing and verifier validation. Does not represent actual model execution.",
        "- `observed_local`: Local model inference executed on macOS/Linux workstation. Self-reported telemetry; does not provide cryptographic hardware attestation.",
        "- `externally_attested`: Reserved for future schema versions with hardware enclave / independent cryptographic attestation. Rejected in schema v1.",
        "",
        "## 2. Scientific Protocol & Paired Evaluation",
        "",
        "- **Target Agent Configuration**: Evaluated model, prompts, tool definitions, temperature (0.0), and timeout bounds remain strictly identical across all paired condition arms.",
        "- **Timeout Scope**: Configured `timeout_seconds` specifies the per-request HTTP timeout for each Ollama `/api/chat` call (per-request socket timeout), not a cumulative task wall-clock timeout.",
        "- **Alternating Trial Ordering**: Trials alternate execution order across repetitions (e.g. `baseline -> static -> tokenpilot` followed by `tokenpilot -> static -> baseline`) to prevent systemic bias from hardware thermal throttling, OS caching, or model warm-up.",
        "- **Independent Test Grading**: Task success is evaluated via independent subprocess test execution on clean, untampered workspace checkouts. An agent cannot declare itself successful; tests must pass and source modifications must be verified.",
        "",
        "## 3. Split Disjointness & Holdout Isolation",
        "",
        "- **Training Split**: Tasks used to generate baseline agent execution traces and tool telemetry.",
        "- **Validation Split**: Tasks used to benchmark competing optimization candidates against baseline and static indices.",
        "- **Holdout Split**: Tasks strictly held out for final evaluation. The optimizer must commit to its decision (or choose NO CHANGE) prior to holdout evaluation.",
        "- **Sealed Holdout Rule**: An independent benchmark requires non-empty, pairwise disjoint splits across train, validation, and holdout. Any run with overlapping tasks or single-task scope is labeled `smoke_only` and is disqualified from claiming generalizable savings.",
        "",
        "## 4. Benchmark Task & Test Provenance",
        "",
        f"- **Upstream Baseline**: {benchmark_repo_name} upstream commit `{benchmark_repo_commit[:12] if len(benchmark_repo_commit) >= 12 else benchmark_repo_commit}`.",
        "- **Evaluation Test Scope**: Benchmark evaluation tests contain targeted regression assertions and defect reproductions that may extend or differ from the raw upstream checkout to ensure automated, reproducible grading.",
        "",
        "## 5. Economic Accounting & Denominator Integrity",
        "",
        "- **All Attempts Counted**: Failed attempts and timeouts are never discarded or dropped from token or cost totals. Dropping failed runs to compute synthetic savings is strictly rejected.",
        "- **Cost Per Successful Task**: Formulated as `total_compute_cost / tasks_passed` when `tasks_passed > 0`. If `tasks_passed == 0`, the metric is strictly undefined (`null`).",
        "- **Full Variant Lifecycle**: Net savings subtracts all upstream optimization overhead: research trace collection, LLM researcher inference calls, validation candidate screenings, and rejected proposal evaluations.",
        "- **Local Compute vs External Billing**: Local Ollama runs record `$0.00` in external API billing. Costs are derived strictly from wall-clock duration at the declared local compute rate. Fictional cloud API cost savings are prohibited.",
        "",
        "## 6. Epistemological Scope & Cryptographic Boundaries",
        "",
        "> [!IMPORTANT]",
        "> **What Cryptographic Checksums Prove**:",
        "> SHA-256 checksums and manifest hashes establish **tamper-evidence** and **internal mathematical consistency**. They guarantee that the bundle files have not been modified post-export, that all reported summary metrics match the exact sum of individual run logs, that candidate hashes match canonical parameters, and that no scheduled attempt was omitted.",
        "",
        "> [!WARNING]",
        "> **What Cryptographic Checksums DO NOT Prove**:",
        "> Checksums do not cryptographically prove that a physical local GPU or silicon chip executed the inference calls (as would a hardware enclave attestation or zero-knowledge proof of execution).",
        "> Furthermore, completeness relative to a frozen attempt matrix proves that no scheduled run in this declared execution was omitted, but does NOT prove that the author disclosed every separate preliminary probe, failed heuristic attempt, or exploratory iteration ever performed (publication / survivorship bias).",
        "> A declared attempt matrix in the manifest is NOT a genuine preregistration unless the experiment plan was frozen before execution and has a verifiable external commitment.",
        "",
        "## 7. Privacy, Redaction & Secret Scanning Scope",
        "",
        "- **No Private Reasoning Leaks**: Private model chain-of-thought (internal thinking blocks or private reasoning) is never serialized into run records.",
        "- **Best-Effort Secret Detection**: Automated audits scan bundle text files for known credential formats and private key headers. This scanning constitutes best-effort pattern detection rather than a mathematical guarantee that no proprietary or confidential information exists within natural language fields.",
        "- **Bounded Workspace Scope**: Source modifications are strictly bounded to allowed source module prefixes; test directories are read-only and verified via manifest comparison.",
        "",
        "## 8. Process Isolation & Workstation Execution Boundaries",
        "",
        "- **macOS Process Isolation Limitations**: On macOS and uncontainerized local workstations, agent tool execution operates under standard POSIX process boundaries without Linux kernel cgroups, seccomp filters, or container virtualization.",
        "- **Application-Level Confinement**: Directory confinement is enforced by `CodingToolExecutor`: strict path canonicalization (`resolve()`), directory root prefix containment, symlink rejection, and allowlisted source directory prefixes (`allowed_source_prefixes`).",
        "- **Test Integrity & Immutable Grading**: Test directories are verified against trusted source fixtures or restored prior to grading to prevent agent modification from falsifying results.",
        "- **Production Hardening Guidance**: In untrusted multi-tenant or production environments, evaluation must execute inside ephemeral containerized sandboxes or microVMs with read-only root filesystems and restricted outbound networking.",
        "",
        "---",
        "*Generated automatically by TokenPilot Evidence Exporter.*",
    ]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class VerificationResult:
    """Detailed audit report produced by independent offline evidence verification."""

    valid: bool
    bundle_id: str | None
    schema_version: str | None
    checks: dict[str, bool]
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "checks": self.checks,
            "errors": list(self.errors),
            "schema_version": self.schema_version,
            "summary": self.summary,
            "valid": self.valid,
            "warnings": list(self.warnings),
        }

    def format_report(self) -> str:
        lines = [
            "=" * 64,
            " TOKENPILOT EVIDENCE BUNDLE VERIFICATION REPORT",
            "=" * 64,
            f"Bundle ID:      {self.bundle_id or 'unknown'}",
            f"Schema Version: {self.schema_version or 'unknown'}",
            f"Data Origin:    {self.summary.get('data_origin', 'unknown')}",
            f"Audit Status:   {'PASSED (VALID AUDIT TRAIL)' if self.valid else 'FAILED (VERIFICATION REJECTED)'}",
            "",
            "Automated Checks:",
        ]
        for check, passed in sorted(self.checks.items()):
            symbol = "[✓]" if passed else "[✗]"
            lines.append(f"  {symbol} {check}")

        if self.errors:
            lines.append("")
            lines.append("Verification Failures:")
            for err in self.errors:
                lines.append(f"  [ERROR] {err}")

        if self.warnings:
            lines.append("")
            lines.append("Audit Warnings / Observations:")
            for warn in self.warnings:
                lines.append(f"  [WARN] {warn}")

        lines.extend([
            "",
            "Epistemological Boundary & Trust Audit Notice:",
            "  1. MATHEMATICALLY VERIFIABLE:",
            "     Exact sums of tokens, durations, tool counts, strict cost-per-successful-task",
            "     denominators, optimization overhead subtraction, and net economic deltas.",
            "  2. CRYPTOGRAPHICALLY INTEGRITY-CHECKED:",
            "     SHA-256 hashes anchor the exact 4-file bundle post-export against tampering.",
            "     Proves internal consistency between runs.jsonl, summary.json, and manifest.json.",
            "  3. SELF-REPORTED (CANNOT BE INDEPENDENTLY AUTHENTICATED):",
            "     - Physical execution on local silicon GPU (requires hardware enclave attestation).",
            "     - Completeness relative to all prior exploratory probes (survivorship bias).",
            "     - Declared attempt matrix completeness does NOT prove genuine prior preregistration.",
            "     - External cryptographic attestation is rejected in v1 (reserved for future schemas).",
            "     - Secret scanning is best-effort pattern matching, not a formal confidentiality proof.",
            "=" * 64,
        ])
        return "\n".join(lines)


def export_evidence_bundle(
    report: BenchmarkReport,
    output_dir: Path,
    *,
    config: OllamaAgentConfig | None = None,
    repo_source: Path | None = None,
    compute_rate: Decimal = Decimal("2.00"),
    bundle_id: str | None = None,
    data_origin: str = DATA_ORIGIN_OBSERVED,
    http_client: httpx2.Client | None = None,
) -> Path:
    """Export a versioned, verifiable evidence bundle for an executed benchmark comparison."""
    if data_origin == DATA_ORIGIN_ATTESTED:
        raise ValueError(
            f"data_origin {DATA_ORIGIN_ATTESTED!r} is not supported in schema {EVIDENCE_SCHEMA_VERSION!r} "
            "without independent cryptographic attestation; reserved for future schema version"
        )
    if data_origin not in (DATA_ORIGIN_SYNTHETIC, DATA_ORIGIN_OBSERVED):
        raise ValueError(f"Invalid data_origin: {data_origin!r}; expected one of {[DATA_ORIGIN_SYNTHETIC, DATA_ORIGIN_OBSERVED]}")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reconcile runtime configuration with provided config
    rep_cfg = getattr(report, "runtime_configuration", {}) or {}
    if rep_cfg:
        if config is not None:
            mismatches = []
            for field_name, exp_val in [
                ("model", config.model),
                ("endpoint", config.endpoint),
                ("max_turns", config.max_turns),
                ("timeout_seconds", config.timeout_seconds),
                ("allow_local_inference", config.allow_local_inference),
                ("temperature", config.temperature),
                ("max_tokens", config.max_tokens),
                ("think", config.think),
                ("max_truncation_recoveries", config.max_truncation_recoveries),
                ("max_no_tool_recoveries", config.max_no_tool_recoveries),
                ("max_invalid_arg_recoveries", config.max_invalid_arg_recoveries),
                ("recovery_policy_version", config.recovery_policy_version),
                ("parser_policy_version", config.parser_policy_version),
            ]:
                rep_val = rep_cfg.get(field_name)
                if rep_val is not None and rep_val != exp_val:
                    mismatches.append(f"{field_name}: report has {rep_val!r}, config has {exp_val!r}")
            if mismatches:
                raise ValueError(
                    f"Configuration mismatch between BenchmarkReport and export config: {'; '.join(mismatches)}"
                )
            agent_cfg = config
        else:
            agent_cfg = OllamaAgentConfig(
                model=rep_cfg.get("model", report.model),
                endpoint=rep_cfg.get("endpoint", "http://127.0.0.1:11434"),
                temperature=float(rep_cfg.get("temperature", 0.0)),
                max_tokens=int(rep_cfg.get("max_tokens", 4096)),
                max_turns=int(rep_cfg.get("max_turns", 8)),
                timeout_seconds=float(rep_cfg.get("timeout_seconds", 180.0)),
                allow_local_inference=bool(rep_cfg.get("allow_local_inference", False)),
                think=bool(rep_cfg.get("think", False)),
                max_truncation_recoveries=int(rep_cfg.get("max_truncation_recoveries", 1)),
                max_no_tool_recoveries=int(rep_cfg.get("max_no_tool_recoveries", 1)),
                max_invalid_arg_recoveries=int(rep_cfg.get("max_invalid_arg_recoveries", 2)),
                recovery_policy_version=str(rep_cfg.get("recovery_policy_version", "stage7.3-recovery-v1")),
                parser_policy_version=str(rep_cfg.get("parser_policy_version", "stage7.3-parser-v1")),
            )
        cfg_provenance = "authenticated_runtime"
    else:
        agent_cfg = config or OllamaAgentConfig(model=report.model)
        cfg_provenance = "supplied_config" if config is not None else "unverified_default"

    now_iso = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    clean_model = agent_cfg.model.replace(":", "-").replace("/", "-")
    b_id = bundle_id or f"evidence-{now_iso}-{clean_model}"

    conditions_list = sorted(report.conditions.keys())
    holdout_tasks = list(report.splits.get("holdout", []))
    max_reps = max((r.get("repetition", 1) for r in report.runs), default=1)

    # 1. Write runs.jsonl
    runs_path = output_dir / RUNS_FILENAME
    with runs_path.open("w", encoding="utf-8") as rf:
        for idx, r in enumerate(report.runs):
            in_tok = r.get("input_tokens", 0)
            out_tok = r.get("output_tokens", 0)
            c = r.get("condition")
            t = r.get("task_id")
            rep = r.get("repetition", 1)
            attempt_id = r.get("attempt_id") or f"run-{c}-{t}-{rep}"
            rec = {
                **{
                    k: r[k]
                    for k in (
                        "tool_reliability", "tool_call_repairs", "blocked_repeat_calls", "rejected_tool_calls",
                        "tool_error_categories", "provider_errors_recovered", "usage_upper_bound_tokens",
                    )
                    if r.get("tool_reliability") and k in r
                },
                **{k: r[k] for k in ("early_stop_policy", "early_stop_reason") if r.get("early_stop_policy") and k in r},
                **{k: r[k] for k in ("test_feedback", "test_feedback_count") if r.get("test_feedback") and k in r},
                **{
                    k: r[k]
                    for k in ("edit_guard", "edit_guard_reindented", "edit_guard_rejected")
                    if r.get("edit_guard") and k in r
                },
                **({"localizer": r["localizer"]} if r.get("localizer") else {}),
                "accessed_navigation_artifact": r.get("accessed_navigation_artifact", False),
                "adaptive_gate_interventions": r.get("adaptive_gate_interventions", 0),
                "adaptive_gate_overhead_ms": r.get("adaptive_gate_overhead_ms", 0.0),
                "adaptive_gate_state": r.get("adaptive_gate_state", "NORMAL"),
                "adaptive_gate_strategy": r.get("adaptive_gate_strategy", "none"),
                "adaptive_gate_triggered": r.get("adaptive_gate_triggered", False),
                "attempt_id": attempt_id,
                "cache_telemetry_complete": r.get("cache_telemetry_complete", True),
                "cached_tokens": r.get("cached_tokens"),
                "condition": c,
                "distinct_files_read": r.get("distinct_files_read", []),
                "effective_treatment": r.get("effective_treatment") or c,
                "envelope_tool_calls": r.get("envelope_tool_calls", 0),
                "execution_phase": r.get("execution_phase", "INITIAL"),
                "failed_tool_calls": r.get("failed_tool_calls", 0),
                "failure_reason": r.get("failure_reason"),
                "first_catalog_read_turn": r.get("first_catalog_read_turn"),
                "first_target_read_turn": r.get("first_target_read_turn"),
                "input_tokens": in_tok,
                "integrity_verified": r.get("integrity_verified", True),
                "localized_target_file": r.get("localized_target_file", False),
                "model": r.get("model"),
                "model_digest": r.get("model_digest"),
                "model_duration_ms": r.get("model_duration_ms", 0.0),
                "modified_files": r.get("modified_files", []),
                "native_tool_calls": r.get("native_tool_calls", 0),
                "content_json_tool_calls": r.get("content_json_tool_calls", 0),
                "navigation_artifact_access_count": r.get("navigation_artifact_access_count", 0),
                "navigation_artifact_paths": r.get("navigation_artifact_paths", []),
                "output_tokens": out_tok,
                "patch_applied_count": r.get("patch_applied_count", 0),
                "recovery_attempts": r.get("recovery_attempts", 0),
                "repetition": rep,
                "search_tool_calls": r.get("search_tool_calls", 0),
                "split": r.get("split", "holdout"),
                "success": r.get("success", False),
                "task_id": t,
                "telemetry_complete": r.get("telemetry_complete", True),
                "tokens_before_first_target_read": r.get("tokens_before_first_target_read"),
                "tool_calls": r.get("tool_calls", 0),
                "total_tokens": in_tok + out_tok,
                "turn_diagnostics": r.get("turn_diagnostics", []),
                "turns": r.get("turns", 0),
                "uncached_tokens": r.get("uncached_tokens"),
                "valid_patch_submitted": r.get("valid_patch_submitted", False),
                "wall_clock_ms": r.get("wall_clock_ms", 0.0),
            }
            filtered_rec = {k: v for k, v in rec.items() if k in RUN_ALLOWED_KEYS}
            rf.write(json.dumps(filtered_rec, sort_keys=True) + "\n")

    runs_sha256 = compute_file_sha256(runs_path)

    # 2. Write summary.json
    conditions_dict: dict[str, Any] = {}
    opt_oh = report.optimization_overhead if hasattr(report, "optimization_overhead") and isinstance(report.optimization_overhead, dict) else {}
    overhead_condition = opt_oh.get("treatment_condition")
    materialization_costs = opt_oh.get("materialization_compute_usd_by_condition")
    for c_name, c_sum in report.conditions.items():
        n_p = c_sum.tasks_passed
        exec_cpp = (
            f"{(Decimal(c_sum.estimated_local_compute_usd) / Decimal(n_p)):.6f}"
            if n_p > 0
            else None
        )
        oh_usd = Decimal(0)
        if c_name == overhead_condition:
            oh_usd = Decimal(str(opt_oh["incremental_overhead_compute_usd"]))
        elif materialization_costs is not None:
            oh_usd = Decimal(str(materialization_costs.get(c_name, 0)))
        elif overhead_condition is None and c_name in (
            "static", "active_static", "passive_static", "tokenpilot",
        ):
            oh_usd = Decimal(str(opt_oh.get("total_overhead_compute_usd", "0.000000")))
        loaded_cpp = (
            f"{((Decimal(c_sum.estimated_local_compute_usd) + oh_usd) / Decimal(n_p)):.6f}"
            if n_p > 0
            else None
        )
        c_dict = {
            "cache_dependent_cost_complete": c_sum.cache_dependent_cost_complete,
            "cache_telemetry_complete": c_sum.cache_telemetry_complete,
            "condition": c_sum.condition,
            "cost_per_successful_task_usd": exec_cpp,
            "execution_only_cost_per_successful_task_usd": exec_cpp,
            "fully_loaded_cost_per_successful_task_usd": loaded_cpp,
            "estimated_cache_adjusted_cost_usd": c_sum.estimated_cache_adjusted_cost_usd,
            "estimated_local_compute_usd": c_sum.estimated_local_compute_usd,
            "external_api_billing_usd": c_sum.external_api_billing_usd,
            "failed_tool_calls": c_sum.failed_tool_calls,
            "model_duration_seconds": c_sum.model_duration_seconds,
            "navigation_artifacts_accessed": c_sum.navigation_artifacts_accessed,
            "success_rate": c_sum.success_rate,
            "tasks_attempted": c_sum.tasks_attempted,
            "tasks_passed": c_sum.tasks_passed,
            "telemetry_complete": c_sum.telemetry_complete,
            "total_cached_tokens": c_sum.total_cached_tokens,
            "total_input_tokens": c_sum.total_input_tokens,
            "total_navigation_artifact_reads": c_sum.total_navigation_artifact_reads,
            "total_output_tokens": c_sum.total_output_tokens,
            "total_tokens": c_sum.total_input_tokens + c_sum.total_output_tokens,
            "total_tool_calls": c_sum.total_tool_calls,
            "total_turns": c_sum.total_turns,
            "total_uncached_tokens": c_sum.total_uncached_tokens,
            "wall_clock_seconds": c_sum.wall_clock_seconds,
        }
        conditions_dict[c_name] = c_dict

    summary_data = {
        "benchmark_mode": report.benchmark_mode,
        "bundle_id": b_id,
        "comparison_eligible": report.comparison_eligible,
        "conditions": conditions_dict,
        "data_origin": data_origin,
        "measurable_run": report.measurable_run,
        "optimization_overhead": report.optimization_overhead,
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "selected_candidate": report.selected_candidate,
        "selected_decision": report.selected_decision,
        "selection_rationale": report.selection_rationale,
        "tokenpilot_delta_vs_baseline": report.tokenpilot_delta_vs_baseline,
        "tokenpilot_delta_vs_static": report.tokenpilot_delta_vs_static,
        "validation_evaluations": report.validation_evaluations,
    }
    filtered_summary = {k: v for k, v in summary_data.items() if k in SUMMARY_ALLOWED_KEYS}
    summary_path = output_dir / SUMMARY_FILENAME
    summary_path.write_text(json.dumps(filtered_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_sha256 = compute_file_sha256(summary_path)

    # Determine benchmark repo metadata dynamically from tasks in report
    all_task_ids = set(report.tasks)
    for s_tasks in report.splits.values():
        if isinstance(s_tasks, (list, tuple)):
            all_task_ids.update(s_tasks)
    for r in report.runs:
        if isinstance(r, dict) and "task_id" in r:
            all_task_ids.add(r["task_id"])

    task_repos: dict[str, dict[str, Any]] = {}
    from .benchmark.tasks import REPOSITORIES, get_task_by_id

    for tid in all_task_ids:
        try:
            t_obj = get_task_by_id(tid)
            r_name = getattr(t_obj, "repo_name", "python-rsa")
            if r_name in REPOSITORIES:
                task_repos[r_name] = REPOSITORIES[r_name]
        except KeyError:
            pass

    sealed_specs = [
        task for task in (report.protocol or {}).get("tasks", [])
        if task.get("independent_audit_sha256")
    ]
    if sealed_specs:
        executed_task_ids = {row["task_id"] for row in report.runs}
        task_repos = {
            name: metadata for name, metadata in task_repos.items()
            if any(
                spec.get("repo_name") == name and spec.get("task_id") in executed_task_ids
                and not spec.get("independent_audit_sha256")
                for spec in report.protocol["tasks"]
            )
        }
        task_repos.update({
            f"{task['repo_name']}@{task['repo_commit']}": {
                "name": task["repo_name"], "commit": task["repo_commit"],
                "license": task["repo_license"], "upstream_url": task["repo_upstream"],
                "test_provenance": "Private one-test grader and independent RED/GREEN receipt pinned in protocol",
            }
            for task in sealed_specs
        })

    if len(task_repos) == 1:
        r_info = next(iter(task_repos.values()))
        b_repo_name = r_info["name"]
        b_repo_commit = r_info["commit"]
        b_repo_license = r_info["license"]
        b_repo_upstream = r_info["upstream_url"]
        b_repo_provenance = r_info["test_provenance"]
        b_repo_dict: dict[str, Any] = {
            "commit": b_repo_commit,
            "license": b_repo_license,
            "name": b_repo_name,
            "test_provenance": b_repo_provenance,
            "upstream_url": b_repo_upstream,
        }
    elif len(task_repos) > 1:
        repo_names = sorted({info["name"] for info in task_repos.values()})
        revisions = [task_repos[k] for k in sorted(task_repos)]
        b_repo_name = f"multi-repo ({', '.join(repo_names)})"
        commits = [info["commit"][:12] for info in revisions]
        b_repo_commit = "+".join(commits)
        licenses = sorted({info["license"] for info in revisions})
        b_repo_license = ", ".join(licenses)
        upstreams = sorted({info["upstream_url"] for info in revisions})
        b_repo_upstream = ", ".join(upstreams)
        b_repo_provenance = (
            f"Multi-repository benchmark evaluating bug fixes and boundary conditions across {', '.join(repo_names)}; "
            "test commands and assertions are frozen for automated evaluation."
        )
        b_repo_dict = {
            "commit": b_repo_commit,
            "license": b_repo_license,
            "name": b_repo_name,
            "test_provenance": b_repo_provenance,
            "upstream_url": b_repo_upstream,
            "repositories": [
                {
                    "name": r_data["name"],
                    "upstream_url": r_data["upstream_url"],
                    "commit": r_data["commit"],
                    "license": r_data["license"],
                    "test_provenance": r_data["test_provenance"],
                }
                for r_data in task_repos.values()
            ],
        }
    else:
        b_repo_name = BENCHMARK_REPO_NAME
        b_repo_commit = BENCHMARK_REPO_COMMIT
        b_repo_license = BENCHMARK_REPO_LICENSE
        b_repo_upstream = BENCHMARK_REPO_UPSTREAM
        b_repo_provenance = (
            "Benchmark tasks evaluate bugfixes and boundary conditions in python-rsa; "
            "test commands and assertions are frozen for automated evaluation and may extend "
            "or differ from upstream checkout at commit 42b0e14ffbeeb9d99d1037e6440a2cc61780e4ea."
        )
        b_repo_dict = {
            "commit": b_repo_commit,
            "license": b_repo_license,
            "name": b_repo_name,
            "test_provenance": b_repo_provenance,
            "upstream_url": b_repo_upstream,
        }

    # 3. Write methodology.md
    methodology_text = render_methodology_markdown(
        bundle_id=b_id,
        model_id=agent_cfg.model,
        benchmark_repo_name=b_repo_name,
        benchmark_repo_commit=b_repo_commit,
        splits_meta=report.splits,
        compute_rate=compute_rate,
        data_origin=data_origin,
    )
    methodology_path = output_dir / METHODOLOGY_FILENAME
    methodology_path.write_text(methodology_text, encoding="utf-8")
    methodology_sha256 = compute_file_sha256(methodology_path)

    # 4. Write manifest.json
    git_meta = get_git_metadata(repo_source)
    env_meta = get_ollama_metadata(
        endpoint=agent_cfg.endpoint,
        model=agent_cfg.model,
        http_client=http_client,
    )
    config_hash = compute_benchmark_config_sha256(agent_cfg, compute_rate)

    gate_decision_obj = getattr(report, "gate_decision", None)
    task_treatments = gate_decision_obj.get("task_treatments", {}) if isinstance(gate_decision_obj, dict) else {}
    report_proto = getattr(report, "protocol", None)

    if report_proto and "attempt_matrix" in report_proto:
        proto_attempts = [
            a if isinstance(a, dict) else a.to_dict()
            for a in report_proto["attempt_matrix"]
        ]
        manifest_attempt_matrix = {
            "conditions": list(report_proto.get("conditions", conditions_list)),
            "expected_attempts": proto_attempts,
            "repetitions": int(report_proto.get("repetitions", max_reps)),
        }
    else:
        expected_attempts = []
        for c in conditions_list:
            for t in holdout_tasks:
                for rep in range(1, max_reps + 1):
                    exp_treatment = task_treatments.get(t, c) if c == "tokenpilot" else c
                    expected_attempts.append({
                        "attempt_id": f"run-{c}-{t}-{rep}",
                        "condition": c,
                        "effective_treatment": exp_treatment,
                        "repetition": rep,
                        "split": "holdout",
                        "task_id": t,
                    })
        manifest_attempt_matrix = {
            "conditions": conditions_list,
            "expected_attempts": expected_attempts,
            "repetitions": max_reps,
        }

    cfg_dict: dict[str, Any] = {
        "allow_local_inference": agent_cfg.allow_local_inference,
        "benchmark_config_sha256": config_hash,
        "endpoint": agent_cfg.endpoint,
        "local_compute_rate_usd_per_hour": str(compute_rate),
        "max_tokens": agent_cfg.max_tokens,
        "max_turns": agent_cfg.max_turns,
        "model": agent_cfg.model,
        "temperature": agent_cfg.temperature,
        "think": agent_cfg.think,
        "timeout_seconds": agent_cfg.timeout_seconds,
    }
    if getattr(agent_cfg, "recovery_policy_version", None) is not None:
        cfg_dict["max_truncation_recoveries"] = agent_cfg.max_truncation_recoveries
        cfg_dict["max_no_tool_recoveries"] = agent_cfg.max_no_tool_recoveries
        cfg_dict["max_invalid_arg_recoveries"] = agent_cfg.max_invalid_arg_recoveries
        cfg_dict["recovery_policy_version"] = agent_cfg.recovery_policy_version
        cfg_dict["parser_policy_version"] = agent_cfg.parser_policy_version

    manifest_data = {
        "attempt_matrix": manifest_attempt_matrix,
        "benchmark_repo": b_repo_dict,
        "bundle_id": b_id,
        "candidate_provenance": {
            "decision": report.selected_decision,
            "gate_decision": getattr(report, "gate_decision", None),
            "materialized_artifacts": getattr(report, "materialized_artifacts", {}),
            "rationale": report.selection_rationale,
            "validation_evaluations": report.validation_evaluations,
        },
        "configuration": cfg_dict,
        "configuration_provenance": cfg_provenance,
        "created_at": datetime.now(UTC).isoformat(),
        "data_origin": data_origin,
        "environment": env_meta,
        "file_manifest": {
            METHODOLOGY_FILENAME: methodology_sha256,
            RUNS_FILENAME: runs_sha256,
            SUMMARY_FILENAME: summary_sha256,
        },
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "selected_candidate": report.selected_candidate,
        "selected_decision": report.selected_decision,
        "splits": report.splits,
        "tokenpilot_dirty_working_tree": git_meta["is_dirty"],
        "tokenpilot_git_commit": git_meta["git_commit"],
        "uncertainty_and_limitations": [
            "Checksum verification establishes cryptographic internal file consistency and aggregation integrity post-export. It does NOT establish physical model execution authenticity or authorship on local GPU/hardware.",
            "Completeness relative to a declared attempt matrix confirms all scheduled runs within this benchmark were recorded without discarding failed attempts. It does NOT prove that the author disclosed every separate experiment, preliminary prompt probe, or untracked run performed prior to freezing the benchmark plan (publication / survivorship bias).",
            "Token and estimated compute limits are evaluated at request and turn boundaries; because inference is non-streaming, a single oversized response can exceed the declared token budget before execution halts. Any threshold breach marks the attempt failed and prohibits savings claims.",
            "Final independent test suite grading occurs after turn loop conclusion and may extend beyond the inference wall-clock deadline.",
            "When model_digest is null, model build identity is unpinned and local model execution authenticity cannot be cryptographically verified.",
            "Privacy scanning performs automated best-effort heuristic pattern matching for known token/key formats and thinking tags; it does not constitute a formal guarantee that no confidential or proprietary information exists in natural language fields.",
            "Token counts are physical model metrics and local compute costs are duration-based estimates at standard rates, not paid provider API charges.",
            "Sample sizes in pilot benchmarks are insufficient for formal statistical hypothesis testing; results indicate observable direction without formal p-value guarantees.",
            "Single-task or contaminated splits are designated smoke-only and cannot establish independent generalization.",
            "Protocol pre-registration hash represents an internal canonical SHA-256 integrity hash of protocol commitments, not external registration on an independent registry.",
        ],
    }
    if report_proto:
        manifest_data["protocol"] = report_proto
    proto_commitment = (
        getattr(report, "protocol_hash", None)
        or (report_proto.get("protocol_hash") if report_proto else None)
        or report.splits.get("preregistration_commitment_sha256")
    )
    if proto_commitment:
        manifest_data["preregistration_commitment_sha256"] = proto_commitment
    filtered_manifest = {k: v for k, v in manifest_data.items() if k in MANIFEST_ALLOWED_KEYS}
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(filtered_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_sha256 = compute_file_sha256(manifest_path)

    # 5. Write checksums.sha256
    checksums_path = output_dir / CHECKSUMS_FILENAME
    checksum_lines = [
        f"{manifest_sha256}  {MANIFEST_FILENAME}",
        f"{methodology_sha256}  {METHODOLOGY_FILENAME}",
        f"{runs_sha256}  {RUNS_FILENAME}",
        f"{summary_sha256}  {SUMMARY_FILENAME}",
    ]
    checksums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    return output_dir


def verify_evidence_bundle(bundle_dir: Path) -> VerificationResult:
    """Independently audit and mathematically recalculate a TokenPilot evidence bundle."""
    bundle_dir = bundle_dir.resolve()
    checks: dict[str, bool] = {
        "check_bundle_directory": False,
        "check_checksums_sha256": False,
        "check_claim_validity": False,
        "check_denominators": False,
        "check_economic_recalculation": False,
        "check_privacy_audit": False,
        "check_provenance_metadata": False,
        "check_run_completeness": False,
        "check_schema_version": False,
        "check_split_isolation": False,
    }
    errors: list[str] = []
    warnings: list[str] = []

    # Check 1: Directory and required files
    if not bundle_dir.is_dir():
        errors.append(f"Evidence bundle directory not found: {bundle_dir}")
        return VerificationResult(
            valid=False,
            bundle_id=None,
            schema_version=None,
            checks=checks,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    for fname in REQUIRED_BUNDLE_FILES:
        target_f = bundle_dir / fname
        if target_f.is_symlink():
            errors.append(f"Symlinks are forbidden in evidence bundle: {fname}")
            return VerificationResult(
                valid=False,
                bundle_id=None,
                schema_version=None,
                checks=checks,
                errors=tuple(errors),
                warnings=tuple(warnings),
            )
        if not target_f.is_file():
            errors.append(f"Bundle directory is missing required file: {fname}")
            return VerificationResult(
                valid=False,
                bundle_id=None,
                schema_version=None,
                checks=checks,
                errors=tuple(errors),
                warnings=tuple(warnings),
            )
        try:
            target_f.resolve().relative_to(bundle_dir.resolve())
        except ValueError:
            errors.append(f"Path traversal detected for bundle file: {fname}")
            return VerificationResult(
                valid=False,
                bundle_id=None,
                schema_version=None,
                checks=checks,
                errors=tuple(errors),
                warnings=tuple(warnings),
            )

    checks["check_bundle_directory"] = True

    # Check 2: Checksum verification (fail-closed)
    checksums_file = bundle_dir / CHECKSUMS_FILENAME
    if checksums_file.is_symlink():
        errors.append(f"Symlinks are forbidden in evidence bundle: {CHECKSUMS_FILENAME}")
        return VerificationResult(
            valid=False,
            bundle_id=None,
            schema_version=None,
            checks=checks,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    recorded_checksums: dict[str, str] = {}
    duplicate_checksums: list[str] = []
    malformed_checksums: list[str] = []
    unsafe_filenames: list[str] = []
    unknown_filenames: list[str] = []

    try:
        raw_chk_text = checksums_file.read_text(encoding="utf-8")
        lines = raw_chk_text.splitlines()
        for line_no, raw_line in enumerate(lines, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                errors.append(f"Malformed line {line_no} in {CHECKSUMS_FILENAME}: {raw_line!r}")
                continue
            hash_val = parts[0].strip().lower()
            fname = parts[1].strip()

            if not SHA256_HEX_PATTERN.match(hash_val):
                malformed_checksums.append(f"line {line_no}: {hash_val!r} for {fname}")

            if "/" in fname or "\\" in fname or fname.startswith(".") or ".." in fname:
                unsafe_filenames.append(f"line {line_no}: {fname!r}")

            if fname not in EXPECTED_CHECKSUM_FILES:
                unknown_filenames.append(fname)

            if fname in recorded_checksums:
                duplicate_checksums.append(fname)
            else:
                recorded_checksums[fname] = hash_val

    except OSError as err:
        errors.append(f"Failed to read {CHECKSUMS_FILENAME}: {err}")

    if not recorded_checksums:
        errors.append(f"{CHECKSUMS_FILENAME} is empty or contains no valid checksum records")
    if duplicate_checksums:
        errors.append(f"Duplicate checksum entries in {CHECKSUMS_FILENAME}: {duplicate_checksums}")
    if malformed_checksums:
        errors.append(f"Malformed SHA-256 digests in {CHECKSUMS_FILENAME}: {malformed_checksums}")
    if unsafe_filenames:
        errors.append(f"Unsafe or path-traversing filenames in {CHECKSUMS_FILENAME}: {unsafe_filenames}")
    if unknown_filenames:
        errors.append(f"Unknown files in {CHECKSUMS_FILENAME}: {unknown_filenames}")

    if set(recorded_checksums.keys()) != EXPECTED_CHECKSUM_FILES:
        missing = sorted(EXPECTED_CHECKSUM_FILES - set(recorded_checksums.keys()))
        if missing:
            errors.append(f"{CHECKSUMS_FILENAME} missing required entries: {missing}")

    verified_checksum_count = 0
    for fname, expected_hash in recorded_checksums.items():
        if fname not in EXPECTED_CHECKSUM_FILES:
            continue
        target_f = bundle_dir / fname
        if target_f.is_symlink():
            errors.append(f"Symlinks are forbidden in evidence bundle: {fname}")
            continue
        if not target_f.is_file():
            errors.append(f"File listed in {CHECKSUMS_FILENAME} missing on disk: {fname}")
            continue
        try:
            target_f.resolve().relative_to(bundle_dir.resolve())
        except ValueError:
            errors.append(f"Path traversal detected in checksum path: {fname}")
            continue

        actual_hash = compute_file_sha256(target_f)
        if actual_hash != expected_hash:
            errors.append(f"Checksum mismatch for {fname}: recorded {expected_hash}, calculated {actual_hash}")
        else:
            verified_checksum_count += 1

    # Cross-check manifest.json
    try:
        manifest = json.loads((bundle_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as err:
        errors.append(f"Failed to parse manifest.json: {err}")
        manifest = {}

    try:
        summary = json.loads((bundle_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as err:
        errors.append(f"Failed to parse summary.json: {err}")
        summary = {}

    file_manifest = manifest.get("file_manifest", {})
    for m_fname in (METHODOLOGY_FILENAME, RUNS_FILENAME, SUMMARY_FILENAME):
        if m_fname not in file_manifest:
            errors.append(f"Manifest file_manifest is missing required entry: {m_fname}")
        elif file_manifest[m_fname] != recorded_checksums.get(m_fname):
            errors.append(
                f"Manifest file_manifest mismatch for {m_fname}: manifest has {file_manifest[m_fname]}, "
                f"checksums.sha256 has {recorded_checksums.get(m_fname)}"
            )

    checks["check_checksums_sha256"] = (
        verified_checksum_count == len(EXPECTED_CHECKSUM_FILES)
        and len(duplicate_checksums) == 0
        and len(malformed_checksums) == 0
        and len(unsafe_filenames) == 0
        and len(unknown_filenames) == 0
    )

    bundle_id = manifest.get("bundle_id")
    schema_version = manifest.get("schema_version")

    # Check 3: Schema version
    if schema_version == EVIDENCE_SCHEMA_VERSION:
        checks["check_schema_version"] = True
    else:
        errors.append(
            f"Unsupported or missing schema_version: expected {EVIDENCE_SCHEMA_VERSION!r}, got {schema_version!r}"
        )

    # Check 4: Provenance metadata
    repo_meta = manifest.get("benchmark_repo", {})
    tp_commit = manifest.get("tokenpilot_git_commit")
    env_meta = manifest.get("environment", {})
    cfg_meta = manifest.get("configuration", {})
    data_origin = manifest.get("data_origin")

    provenance_ok = True
    if not repo_meta.get("name") or not repo_meta.get("commit") or not repo_meta.get("license"):
        provenance_ok = False
        errors.append("Benchmark repository provenance incomplete in manifest (name, commit, license required)")
    elif not SHA256_HEX_PATTERN.match(repo_meta["commit"]) and len(repo_meta["commit"]) < 7:
        provenance_ok = False
        errors.append(f"Invalid benchmark_repo commit hash: {repo_meta['commit']!r}")

    if not repo_meta.get("test_provenance"):
        provenance_ok = False
        errors.append("Missing benchmark test_provenance description in manifest")

    if not tp_commit or len(tp_commit) < 7:
        provenance_ok = False
        errors.append(f"Invalid or missing tokenpilot_git_commit in manifest: {tp_commit!r}")

    if data_origin == DATA_ORIGIN_ATTESTED:
        provenance_ok = False
        errors.append(
            f"data_origin {DATA_ORIGIN_ATTESTED!r} is rejected in {EVIDENCE_SCHEMA_VERSION}: "
            "external cryptographic attestation is not supported in v1 and is reserved for future schema versions"
        )
    elif data_origin not in (DATA_ORIGIN_SYNTHETIC, DATA_ORIGIN_OBSERVED):
        provenance_ok = False
        errors.append(
            f"Invalid or missing data_origin in manifest: {data_origin!r}; expected one of "
            f"{[DATA_ORIGIN_SYNTHETIC, DATA_ORIGIN_OBSERVED]}"
        )
    if summary.get("data_origin") != data_origin:
        provenance_ok = False
        errors.append(f"data_origin mismatch between manifest ({data_origin!r}) and summary ({summary.get('data_origin')!r})")

    if manifest.get("preregistered") is True or manifest.get("is_preregistered") is True:
        commitment = manifest.get("preregistration_commitment_sha256") or manifest.get("preregistration_uri")
        if not commitment:
            provenance_ok = False
            errors.append(
                "Experiment claimed preregistration without verifiable external commitment (preregistration_uri or preregistration_commitment_sha256 required)"
            )

    if not env_meta.get("model_id"):
        provenance_ok = False
        errors.append("Missing model_id in manifest environment metadata")

    model_digest = env_meta.get("model_digest")
    if model_digest is not None:
        if str(model_digest).lower() in KNOWN_ARCHITECTURE_STRINGS:
            provenance_ok = False
            errors.append(
                f"Model architecture name {model_digest!r} cannot be substituted for model_digest (use null if digest is unverified)"
            )
        elif not DIGEST_PATTERN.match(str(model_digest)):
            provenance_ok = False
            errors.append(f"Invalid model_digest format in manifest: {model_digest!r}")

    raw_cfg_hash = cfg_meta.get("benchmark_config_sha256")
    if not raw_cfg_hash or not SHA256_HEX_PATTERN.match(str(raw_cfg_hash)):
        provenance_ok = False
        errors.append("Missing or invalid benchmark_config_sha256 (64 hex characters required)")
    else:
        recalc_cfg_hash = compute_benchmark_config_sha256(cfg_meta)
        if recalc_cfg_hash != raw_cfg_hash:
            provenance_ok = False
            errors.append(f"Configuration fingerprint mismatch: expected {recalc_cfg_hash}, manifest recorded {raw_cfg_hash}")

    # Check contradictory inference settings
    if data_origin == DATA_ORIGIN_OBSERVED:
        if not cfg_meta.get("allow_local_inference"):
            provenance_ok = False
            errors.append(
                "Contradictory configuration: data_origin is 'observed_local' but "
                "configuration.allow_local_inference is False (observed local inference requires authorization)"
            )
        if model_digest is None:
            warnings.append(
                "Model digest is unverified (null); execution authenticated by model identifier string only"
            )

    cfg_prov = manifest.get("configuration_provenance")
    if cfg_prov is not None:
        if cfg_prov not in VALID_CONFIGURATION_PROVENANCES:
            provenance_ok = False
            errors.append(
                f"Invalid configuration_provenance: {cfg_prov!r}; expected one of {sorted(VALID_CONFIGURATION_PROVENANCES)}"
            )
        elif cfg_prov == "reconstructed_posthoc":
            warnings.append(
                "Configuration was reconstructed post-hoc from CLI invocation parameters; does not independently prove contemporaneous runtime registration"
            )

    checks["check_provenance_metadata"] = provenance_ok

    if manifest.get("tokenpilot_dirty_working_tree"):
        warnings.append("Bundle was generated from a dirty TokenPilot working tree")

    # Check 5: Split isolation
    splits = manifest.get("splits", {})
    train_tasks = set(splits.get("train", []))
    val_tasks = set(splits.get("validation", []))
    holdout_tasks = set(splits.get("holdout", []))
    is_sealed = splits.get("holdout_sealed", False)
    mode = splits.get("benchmark_mode", "independent_benchmark")

    split_ok = True
    total_unique = len(train_tasks | val_tasks | holdout_tasks)
    overlaps = []
    if train_tasks & val_tasks:
        overlaps.append(f"train/validation overlap {sorted(train_tasks & val_tasks)}")
    if train_tasks & holdout_tasks:
        overlaps.append(f"train/holdout overlap {sorted(train_tasks & holdout_tasks)}")
    if val_tasks & holdout_tasks:
        overlaps.append(f"validation/holdout overlap {sorted(val_tasks & holdout_tasks)}")

    if overlaps:
        if is_sealed:
            split_ok = False
            errors.append(f"Split contamination: holdout_sealed is True but splits overlap: {'; '.join(overlaps)}")
        if mode == "independent_benchmark":
            split_ok = False
            errors.append(f"Split contamination: independent_benchmark claimed with overlapping splits: {'; '.join(overlaps)}")

    if total_unique <= 1:
        if is_sealed:
            split_ok = False
            errors.append("Invalid sealed holdout: single-task run cannot be reported as sealed holdout")
        if mode == "independent_benchmark":
            split_ok = False
            errors.append("Invalid benchmark mode: single-task run cannot be reported as independent_benchmark")

    if mode == "smoke_only":
        warnings.append("Benchmark mode is smoke_only; results indicate smoke testing rather than independent generalization")
        if is_sealed:
            split_ok = False
            errors.append("Inconsistent split metadata: smoke_only mode cannot have holdout_sealed=True")
        delta_base = summary.get("tokenpilot_delta_vs_baseline", {})
        if delta_base.get("savings_eligible"):
            split_ok = False
            errors.append("Savings eligibility violation: smoke_only mode cannot claim savings_eligible=True")

    # Check 6 & Check 10 (Privacy): Parse runs.jsonl and scan all text files
    runs: list[dict[str, Any]] = []
    privacy_ok = True

    # Best-effort privacy scan across all 5 bundle files
    for fname in REQUIRED_BUNDLE_FILES:
        target_f = bundle_dir / fname
        if not target_f.is_file():
            continue
        try:
            file_text = target_f.read_text(encoding="utf-8")
            for pattern, desc in PRIVACY_SUSPICIOUS_PATTERNS:
                if pattern in file_text:
                    privacy_ok = False
                    errors.append(f"Privacy audit violation: found {desc} in {fname}")
        except OSError as err:
            errors.append(f"Failed reading {fname} for privacy audit: {err}")

    # Parse and validate runs
    try:
        with (bundle_dir / RUNS_FILENAME).open("r", encoding="utf-8") as rf:
            for line_idx, line in enumerate(rf, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    run_obj = json.loads(line)
                except json.JSONDecodeError as err:
                    errors.append(f"Malformed JSON in {RUNS_FILENAME} line {line_idx}: {err}")
                    continue

                if run_obj.get("thinking"):
                    privacy_ok = False
                    errors.append(f"Privacy audit violation: private reasoning or thinking leaked in {RUNS_FILENAME} line {line_idx}")

                for diag in run_obj.get("turn_diagnostics", []):
                    if isinstance(diag, dict) and diag.get("thinking"):
                        privacy_ok = False
                        errors.append(f"Privacy audit violation: turn diagnostic thinking leaked in {RUNS_FILENAME} line {line_idx}")

                # Split verification on individual runs
                r_split = run_obj.get("split")
                r_task = run_obj.get("task_id")
                if r_split == "holdout":
                    if r_task not in holdout_tasks:
                        split_ok = False
                        errors.append(
                            f"Holdout task/split mismatch: run {run_obj.get('attempt_id')} has task_id {r_task!r} which is not in holdout split {sorted(holdout_tasks)}"
                        )
                    if (is_sealed or mode == "independent_benchmark") and (r_task in train_tasks or r_task in val_tasks):
                        split_ok = False
                        errors.append(
                            f"Holdout split contamination: run {run_obj.get('attempt_id')} evaluates non-holdout task {r_task!r}"
                        )

                runs.append(run_obj)
    except OSError as err:
        errors.append(f"Failed to read {RUNS_FILENAME}: {err}")

    # Validate run turns against configuration.max_turns
    cfg_max_turns = cfg_meta.get("max_turns")
    if isinstance(cfg_max_turns, int) and cfg_max_turns > 0:
        for r_obj in runs:
            r_turns = r_obj.get("turns")
            if isinstance(r_turns, int) and r_turns > cfg_max_turns:
                checks["check_provenance_metadata"] = False
                errors.append(
                    f"Configuration contradiction: run {r_obj.get('attempt_id')} executed {r_turns} turns, "
                    f"exceeding configuration max_turns={cfg_max_turns}"
                )

    checks["check_privacy_audit"] = privacy_ok
    checks["check_split_isolation"] = split_ok

    # Check 6: Run completeness & attempt matrix
    runs_complete = True
    attempt_matrix = manifest.get("attempt_matrix")
    if attempt_matrix is None or not isinstance(attempt_matrix, dict) or not attempt_matrix:
        runs_complete = False
        errors.append("Missing, empty, or malformed 'attempt_matrix' in manifest.json for evidence-v1 bundle")
        attempt_matrix = {}

    matrix_conditions = attempt_matrix.get("conditions")
    if not isinstance(matrix_conditions, list) or not matrix_conditions:
        runs_complete = False
        errors.append("Invalid or empty 'conditions' in manifest.attempt_matrix")
        matrix_conditions = []

    matrix_reps = attempt_matrix.get("repetitions")
    if not isinstance(matrix_reps, int) or matrix_reps < 1:
        runs_complete = False
        errors.append(f"Invalid 'repetitions' in manifest.attempt_matrix: expected positive integer, got {matrix_reps!r}")
        matrix_reps = 0

    expected_attempts = attempt_matrix.get("expected_attempts")
    if not isinstance(expected_attempts, list) or not expected_attempts:
        runs_complete = False
        errors.append("Invalid or empty 'expected_attempts' in manifest.attempt_matrix")
        expected_attempts = []

    is_smoke_or_proto = (
        manifest.get("benchmark_mode") == "smoke_only"
        or manifest.get("splits", {}).get("benchmark_mode") == "smoke_only"
        or manifest.get("protocol") is not None
        or manifest.get("splits", {}).get("protocol_id") is not None
    )

    holdout_tasks = manifest.get("splits", {}).get("holdout", [])
    if not holdout_tasks and not is_smoke_or_proto:
        runs_complete = False
        errors.append("manifest.splits.holdout is empty; cannot establish attempt matrix expectations")

    expected_tasks = (
        list(holdout_tasks)
        if (holdout_tasks and not is_smoke_or_proto)
        else sorted({a.get("task_id") for a in expected_attempts if isinstance(a, dict) and a.get("task_id")})
    )

    expected_attempt_map: dict[str, tuple[str, str, int, str]] = {}
    if matrix_conditions and matrix_reps >= 1 and expected_tasks and expected_attempts:
        expected_total = len(matrix_conditions) * len(expected_tasks) * matrix_reps
        if len(expected_attempts) != expected_total:
            runs_complete = False
            task_desc = "holdout tasks" if (holdout_tasks and not is_smoke_or_proto) else "tasks"
            errors.append(
                f"Inconsistent attempt_matrix: expected {expected_total} attempts "
                f"({len(matrix_conditions)} conditions x {len(expected_tasks)} {task_desc} x {matrix_reps} repetitions), "
                f"got {len(expected_attempts)}"
            )

        for a in expected_attempts:
            if not isinstance(a, dict):
                runs_complete = False
                errors.append(f"Malformed attempt entry in manifest.attempt_matrix: expected dict, got {a!r}")
                continue
            aid = a.get("attempt_id")
            tid = a.get("task_id")
            cond = a.get("condition")
            rep = a.get("repetition")
            split = a.get("split")
            if not aid or not isinstance(aid, str):
                runs_complete = False
                errors.append(f"Malformed or missing attempt_id in manifest.attempt_matrix entry: {a}")
                continue
            if not tid or not isinstance(tid, str) or tid not in expected_tasks:
                runs_complete = False
                errors.append(f"Attempt matrix entry '{aid}' has invalid task_id {tid!r} (not in expected tasks {expected_tasks})")
            if not cond or not isinstance(cond, str) or cond not in matrix_conditions:
                runs_complete = False
                errors.append(f"Attempt matrix entry '{aid}' has invalid condition {cond!r} (not in {matrix_conditions})")
            if not isinstance(rep, int) or rep < 1 or rep > matrix_reps:
                runs_complete = False
                errors.append(f"Attempt matrix entry '{aid}' has invalid repetition {rep!r} (expected 1..{matrix_reps})")
            if not is_smoke_or_proto and split != "holdout":
                runs_complete = False
                errors.append(f"Attempt matrix entry '{aid}' has invalid split {split!r} (expected 'holdout')")
            exp_treatment = a.get("effective_treatment")
            if aid in expected_attempt_map:
                runs_complete = False
                errors.append(f"Duplicate attempt_id in manifest.attempt_matrix: {aid}")
            else:
                expected_attempt_map[aid] = (tid, cond, rep, split, exp_treatment)

    condition_runs: dict[str, list[dict[str, Any]]] = {}
    seen_attempt_ids: set[str] = set()
    duplicate_attempt_ids: list[str] = []

    for r in runs:
        aid = r.get("attempt_id")
        tid = r.get("task_id")
        cond = r.get("condition")
        rep = r.get("repetition")
        split = r.get("split")
        act_treatment = r.get("effective_treatment")

        if not aid or not isinstance(aid, str):
            runs_complete = False
            errors.append(f"Run record missing or invalid attempt_id: {r}")
        elif aid in seen_attempt_ids:
            duplicate_attempt_ids.append(aid)
        else:
            seen_attempt_ids.add(aid)

        if aid and aid in expected_attempt_map:
            exp_tid, exp_cond, exp_rep, exp_split, exp_treatment = expected_attempt_map[aid]
            if (tid, cond, rep, split) != (exp_tid, exp_cond, exp_rep, exp_split):
                runs_complete = False
                errors.append(
                    f"Attempt tuple mismatch for '{aid}': expected "
                    f"(task={exp_tid}, condition={exp_cond}, repetition={exp_rep}, split={exp_split}), "
                    f"recorded (task={tid}, condition={cond}, repetition={rep}, split={split})"
                )
            if (
                exp_treatment is not None
                and act_treatment is not None
                and act_treatment != exp_treatment
                and {act_treatment, exp_treatment} != {"static", "passive_static"}
            ):
                runs_complete = False
                errors.append(
                    f"Attempt treatment mismatch for '{aid}': expected effective_treatment={exp_treatment!r}, "
                    f"recorded effective_treatment={act_treatment!r}"
                )
        elif aid:
            runs_complete = False
            errors.append(f"Unexpected attempt ID '{aid}' in {RUNS_FILENAME} not declared in manifest.attempt_matrix")

        c = r.get("condition", "unknown")
        condition_runs.setdefault(c, []).append(r)

    if duplicate_attempt_ids:
        runs_complete = False
        errors.append(f"Duplicate attempt IDs found in {RUNS_FILENAME}: {duplicate_attempt_ids}")

    if expected_attempt_map:
        missing_attempts = sorted(set(expected_attempt_map.keys()) - seen_attempt_ids)
        if missing_attempts:
            runs_complete = False
            errors.append(f"Missing expected attempts from frozen attempt matrix: {missing_attempts}")

    summary_conditions = summary.get("conditions", {})
    if not summary_conditions:
        runs_complete = False
        errors.append("summary.json contains no condition summaries")

    for c_name, c_sum in summary_conditions.items():
        c_runs = condition_runs.get(c_name, [])
        expected_att = c_sum.get("tasks_attempted", 0)
        expected_pass = c_sum.get("tasks_passed", 0)

        if len(c_runs) != expected_att:
            runs_complete = False
            errors.append(
                f"Run count mismatch for condition '{c_name}': summary claims {expected_att} attempted, "
                f"{RUNS_FILENAME} contains {len(c_runs)}"
            )

        actual_pass = sum(1 for r in c_runs if r.get("success") is True)
        if actual_pass != expected_pass:
            runs_complete = False
            errors.append(
                f"Passed tasks mismatch for condition '{c_name}': summary claims {expected_pass}, "
                f"{RUNS_FILENAME} contains {actual_pass}"
            )

        actual_failed = sum(1 for r in c_runs if not r.get("success"))
        if actual_pass + actual_failed != expected_att:
            runs_complete = False
            errors.append(
                f"Attempt accounting error for '{c_name}': passed ({actual_pass}) + failed ({actual_failed}) != attempted ({expected_att})"
            )

    checks["check_run_completeness"] = runs_complete

    # Check 7: Denominators & cost per successful task
    denominators_ok = True
    for c_name, c_sum in summary_conditions.items():
        n_pass = c_sum.get("tasks_passed", 0)
        cost_per_pass = c_sum.get("cost_per_successful_task_usd")
        est_compute = c_sum.get("estimated_local_compute_usd")

        if n_pass == 0:
            if cost_per_pass is not None:
                denominators_ok = False
                errors.append(
                    f"Denominator error for '{c_name}': cost_per_successful_task_usd must be null when zero tasks passed, got {cost_per_pass!r}"
                )
            if c_sum.get("execution_only_cost_per_successful_task_usd") is not None:
                denominators_ok = False
                errors.append(
                    f"Denominator error for '{c_name}': execution_only_cost_per_successful_task_usd must be null when zero tasks passed"
                )
            if c_sum.get("fully_loaded_cost_per_successful_task_usd") is not None:
                denominators_ok = False
                errors.append(
                    f"Denominator error for '{c_name}': fully_loaded_cost_per_successful_task_usd must be null when zero tasks passed"
                )
        else:
            if cost_per_pass is None:
                denominators_ok = False
                errors.append(
                    f"Denominator error for '{c_name}': cost_per_successful_task_usd is null but {n_pass} tasks passed"
                )
            if "execution_only_cost_per_successful_task_usd" in c_sum and c_sum.get("execution_only_cost_per_successful_task_usd") is None:
                denominators_ok = False
                errors.append(
                    f"Denominator error for '{c_name}': execution_only_cost_per_successful_task_usd is null but {n_pass} tasks passed"
                )
            if "fully_loaded_cost_per_successful_task_usd" in c_sum and c_sum.get("fully_loaded_cost_per_successful_task_usd") is None:
                denominators_ok = False
                errors.append(
                    f"Denominator error for '{c_name}': fully_loaded_cost_per_successful_task_usd is null but {n_pass} tasks passed"
                )
            elif est_compute is None:
                denominators_ok = False
                errors.append(f"Missing estimated_local_compute_usd for '{c_name}'")
            else:
                try:
                    exp_cpp = Decimal(str(est_compute)) / Decimal(n_pass)
                    act_cpp = Decimal(str(cost_per_pass))
                    if abs(exp_cpp - act_cpp) > Decimal("0.000020"):
                        denominators_ok = False
                        errors.append(
                            f"Denominator calculation mismatch for '{c_name}': expected {exp_cpp:.6f}, got {act_cpp:.6f}"
                        )
                except (InvalidOperation, TypeError, ValueError) as err:
                    denominators_ok = False
                    errors.append(f"Failed parsing cost_per_successful_task_usd for '{c_name}': {err}")

    checks["check_denominators"] = denominators_ok

    # Check 8: Economic recalculation from raw runs
    recalc_ok = True
    rate_val = cfg_meta.get("local_compute_rate_usd_per_hour")
    if rate_val is None:
        recalc_ok = False
        errors.append("Missing required local_compute_rate_usd_per_hour in configuration")
        compute_rate = Decimal("2.00")
    else:
        try:
            compute_rate = Decimal(str(rate_val))
        except (InvalidOperation, TypeError, ValueError) as err:
            recalc_ok = False
            errors.append(f"Invalid local_compute_rate_usd_per_hour {rate_val!r}: {err}")
            compute_rate = Decimal("2.00")

    cond_recomputed_stats: dict[str, dict[str, Any]] = {}
    for c_name, c_sum in summary_conditions.items():
        c_runs = condition_runs.get(c_name, [])
        calc_in = sum(r.get("input_tokens", 0) for r in c_runs)
        calc_out = sum(r.get("output_tokens", 0) for r in c_runs)
        calc_tot = calc_in + calc_out
        calc_tools = sum(r.get("tool_calls", 0) for r in c_runs)
        calc_wall_ms = sum(r.get("wall_clock_ms", 0.0) for r in c_runs)
        calc_wall_sec = calc_wall_ms / 1000.0
        calc_compute = (Decimal(str(calc_wall_sec)) / Decimal(3600)) * compute_rate

        cond_recomputed_stats[c_name] = {
            "compute_cost": calc_compute,
            "input_tokens": calc_in,
            "output_tokens": calc_out,
            "total_tokens": calc_tot,
            "wall_clock_seconds": calc_wall_sec,
        }

        if calc_in != c_sum.get("total_input_tokens"):
            recalc_ok = False
            errors.append(
                f"Token recalculation mismatch for '{c_name}': input tokens sum {calc_in} != summary {c_sum.get('total_input_tokens')}"
            )
        if calc_out != c_sum.get("total_output_tokens"):
            recalc_ok = False
            errors.append(
                f"Token recalculation mismatch for '{c_name}': output tokens sum {calc_out} != summary {c_sum.get('total_output_tokens')}"
            )
        if calc_tot != c_sum.get("total_tokens"):
            recalc_ok = False
            errors.append(
                f"Total token recalculation mismatch for '{c_name}': sum {calc_tot} != summary {c_sum.get('total_tokens')}"
            )
        if calc_tools != c_sum.get("total_tool_calls"):
            recalc_ok = False
            errors.append(
                f"Tool calls recalculation mismatch for '{c_name}': sum {calc_tools} != summary {c_sum.get('total_tool_calls')}"
            )

        # Caching telemetry
        any_cache_none = any(r.get("cached_tokens") is None for r in c_runs)
        if any_cache_none:
            if c_sum.get("total_cached_tokens") is not None:
                recalc_ok = False
                errors.append(f"Cache accounting error for '{c_name}': total_cached_tokens must be null when cache telemetry is incomplete")
            if c_sum.get("cache_telemetry_complete") is not False:
                recalc_ok = False
                errors.append(f"Cache accounting error for '{c_name}': cache_telemetry_complete must be False when cached_tokens is null")
        else:
            calc_cache = sum(r.get("cached_tokens", 0) for r in c_runs)
            if calc_cache != c_sum.get("total_cached_tokens"):
                recalc_ok = False
                errors.append(f"Cached tokens mismatch for '{c_name}': sum {calc_cache} != summary {c_sum.get('total_cached_tokens')}")

        # Compute cost check
        raw_est_compute = c_sum.get("estimated_local_compute_usd")
        if raw_est_compute is None:
            recalc_ok = False
            errors.append(f"Missing estimated_local_compute_usd for '{c_name}'")
        else:
            try:
                act_compute = Decimal(str(raw_est_compute))
                if abs(calc_compute - act_compute) > Decimal("0.000020"):
                    recalc_ok = False
                    errors.append(
                        f"Compute cost recalculation mismatch for '{c_name}': calculated {calc_compute:.6f}, summary claims {act_compute:.6f}"
                    )
            except (InvalidOperation, TypeError, ValueError) as err:
                recalc_ok = False
                errors.append(f"Failed parsing compute cost for '{c_name}': {err}")

    # Recompute deltas vs baseline from raw run records
    overhead_info = summary.get("optimization_overhead", {})
    ov_tokens = overhead_info.get("overhead_total_tokens", overhead_info.get("total_overhead_tokens", 0))
    try:
        if "overhead_wall_clock_seconds" in overhead_info:
            ov_sec = Decimal(str(overhead_info["overhead_wall_clock_seconds"]))
        else:
            ov_sec = Decimal(str(overhead_info.get("total_overhead_elapsed_ms", 0))) / Decimal(1000)
        if not ov_sec.is_finite() or ov_sec < 0:
            raise ValueError("expected a finite non-negative duration")
    except (InvalidOperation, TypeError, ValueError) as err:
        recalc_ok = False
        errors.append(f"Invalid optimization overhead wall time: {err}")
        ov_sec = Decimal(0)
    ov_cost = ov_sec / Decimal(3600) * compute_rate

    raw_ov_cost = overhead_info.get("overhead_compute_cost_usd")
    if raw_ov_cost is not None:
        try:
            if abs(Decimal(str(raw_ov_cost)) - ov_cost) > Decimal("0.000020"):
                recalc_ok = False
                errors.append(
                    f"Optimization overhead cost mismatch: calculated {ov_cost:.6f}, reported {raw_ov_cost}"
                )
        except (InvalidOperation, TypeError, ValueError) as err:
            recalc_ok = False
            errors.append(f"Failed parsing overhead_compute_cost_usd: {err}")

    decision = manifest.get("selected_decision") or summary.get("selected_decision")
    if not decision:
        recalc_ok = False
        errors.append("Missing selected_decision in manifest and summary")
    elif decision not in (
        "candidate",
        "static",
        "active_static",
        "no_change",
        "adaptive_gate",
        "structured_editing",
        "structured_v2_editing",
        "adaptive_contextual_retrieval",
        "cheap_symbol_lookup",
        "minimal_error_hint",
        "reliable_tools",
        "early_stop",
        "reliable_early_stop",
        "retry_early_stop",
        "feedback_early_stop",
        "guarded_early_stop",
        "guarded_feedback_early_stop",
        "early_stop_v2",
        "guarded_early_stop_v2",
        "baseline_file_hint",
        "baseline_localizer_hint",
    ):
        recalc_ok = False
        errors.append(
            f"Unsupported selected_decision: {decision!r}; expected 'candidate', 'static', 'active_static', "
            "'no_change', 'adaptive_gate', 'structured_editing', 'structured_v2_editing', "
            "'adaptive_contextual_retrieval', 'cheap_symbol_lookup', 'minimal_error_hint', 'reliable_tools', 'early_stop', 'reliable_early_stop', 'retry_early_stop', 'feedback_early_stop', 'guarded_early_stop', 'guarded_feedback_early_stop', 'early_stop_v2', 'guarded_early_stop_v2', 'baseline_file_hint', or 'baseline_localizer_hint'"
        )

    summary_delta_base = summary.get("tokenpilot_delta_vs_baseline")
    summary_delta_static = summary.get("tokenpilot_delta_vs_static")

    base_cond = (
        "baseline"
        if "baseline" in cond_recomputed_stats
        else ("legacy_editing" if "legacy_editing" in cond_recomputed_stats else None)
    )
    if base_cond is None:
        if summary_delta_base:
            recalc_ok = False
            errors.append("Required 'baseline' or 'legacy_editing' condition missing from holdout execution records; cannot verify delta_vs_baseline")
        base_stats = None
    else:
        base_stats = cond_recomputed_stats[base_cond]

    # Determine treatment condition based on decision and available execution records
    treatment_cond: str | None = None
    tp_stats: dict[str, Any] | None = None

    explicit_treatment = "treatment_condition" in overhead_info
    if explicit_treatment:
        reported_treatment = overhead_info["treatment_condition"]
        alternatives = {
            "candidate": ("tokenpilot",),
            "adaptive_gate": ("tokenpilot",),
            "static": ("static", "static_catalog", "passive_static"),
            "no_change": ("no_change", "tokenpilot", "static_navigation_map"),
        }
        allowed = alternatives.get(decision, (decision,)) if isinstance(decision, str) else ()
        if (
            isinstance(reported_treatment, str)
            and reported_treatment in allowed
            and reported_treatment in cond_recomputed_stats
        ):
            treatment_cond = reported_treatment
            tp_stats = cond_recomputed_stats[treatment_cond]
        else:
            recalc_ok = False
            errors.append(f"Invalid treatment arm {reported_treatment!r} for decision {decision!r}")
    elif decision in ("candidate", "adaptive_gate"):
        treatment_cond = "tokenpilot"
        if "tokenpilot" in cond_recomputed_stats:
            tp_stats = cond_recomputed_stats["tokenpilot"]
        else:
            recalc_ok = False
            errors.append(f"Selected decision is {decision!r} but treatment arm 'tokenpilot' is missing from holdout execution records")
    elif decision == "active_static":
        if "active_static" in cond_recomputed_stats:
            treatment_cond = "active_static"
            tp_stats = cond_recomputed_stats["active_static"]
        else:
            recalc_ok = False
            errors.append("Selected decision is 'active_static' but treatment arm 'active_static' is missing from holdout execution records")
    elif decision == "static":
        if "static" in cond_recomputed_stats:
            treatment_cond = "static"
            tp_stats = cond_recomputed_stats["static"]
        elif "static_catalog" in cond_recomputed_stats:
            treatment_cond = "static_catalog"
            tp_stats = cond_recomputed_stats["static_catalog"]
        else:
            recalc_ok = False
            errors.append("Selected decision is 'static' but treatment arm 'static_catalog' is missing from holdout execution records")
    elif decision in (
        "structured_editing",
        "structured_v2_editing",
        "adaptive_contextual_retrieval",
        "cheap_symbol_lookup",
        "minimal_error_hint",
        "reliable_tools",
        "early_stop",
        "reliable_early_stop",
        "retry_early_stop",
        "feedback_early_stop",
        "guarded_early_stop",
        "guarded_feedback_early_stop",
        "early_stop_v2",
        "guarded_early_stop_v2",
        "baseline_file_hint",
        "baseline_localizer_hint",
    ):
        if decision in cond_recomputed_stats:
            treatment_cond = decision
            tp_stats = cond_recomputed_stats[decision]
        elif "adaptive_contextual_retrieval" in cond_recomputed_stats:
            treatment_cond = "adaptive_contextual_retrieval"
            tp_stats = cond_recomputed_stats["adaptive_contextual_retrieval"]
        elif "cheap_symbol_lookup" in cond_recomputed_stats:
            treatment_cond = "cheap_symbol_lookup"
            tp_stats = cond_recomputed_stats["cheap_symbol_lookup"]
        elif "minimal_error_hint" in cond_recomputed_stats:
            treatment_cond = "minimal_error_hint"
            tp_stats = cond_recomputed_stats["minimal_error_hint"]
        elif "structured_v2_editing" in cond_recomputed_stats:
            treatment_cond = "structured_v2_editing"
            tp_stats = cond_recomputed_stats["structured_v2_editing"]
        elif "structured_editing" in cond_recomputed_stats:
            treatment_cond = "structured_editing"
            tp_stats = cond_recomputed_stats["structured_editing"]
        else:
            recalc_ok = False
            errors.append(f"Selected decision is {decision!r} but treatment arm is missing from holdout execution records")
    elif decision == "no_change":
        if "no_change" in cond_recomputed_stats:
            treatment_cond = "no_change"
            tp_stats = cond_recomputed_stats["no_change"]
        elif "tokenpilot" in cond_recomputed_stats:
            treatment_cond = "tokenpilot"
            tp_stats = cond_recomputed_stats["tokenpilot"]
        elif base_stats is not None:
            treatment_cond = "no_change"
            tp_stats = base_stats
        else:
            recalc_ok = False
            errors.append("Selected decision is 'no_change' but no treatment arm ('no_change', 'tokenpilot', or 'baseline') exists in holdout execution records")

    incremental_ov_cost = ov_cost
    gate_in_wall_time = overhead_info.get("gate_already_included_in_wall_clock", False)
    if not isinstance(gate_in_wall_time, bool):
        recalc_ok = False
        errors.append("gate_already_included_in_wall_clock must be a boolean")
    elif gate_in_wall_time and treatment_cond in condition_runs:
        try:
            gate_ms = Decimal(0)
            for run in condition_runs[treatment_cond]:
                duration_ms = Decimal(str(run["adaptive_gate_overhead_ms"]))
                if not duration_ms.is_finite() or duration_ms < 0:
                    raise ValueError(f"Invalid gate time in run {run.get('attempt_id')!r}")
                if duration_ms > Decimal(str(run["wall_clock_ms"])):
                    raise ValueError(f"Gate time exceeds run wall time in {run.get('attempt_id')!r}")
                gate_ms += duration_ms
            gate_seconds = gate_ms / Decimal(1000)
            if gate_seconds - ov_sec > Decimal("0.0001"):
                raise ValueError("Gate time exceeds recorded optimization overhead")
            incremental_ov_cost = max(Decimal(0), ov_sec - gate_seconds) / Decimal(3600) * compute_rate
        except (InvalidOperation, KeyError, TypeError, ValueError) as err:
            recalc_ok = False
            errors.append(f"Gate overhead accounting error: {err}")

    materialization_costs = {}
    has_materialization_costs = "materialization_compute_usd_by_condition" in overhead_info
    if has_materialization_costs:
        try:
            reported = overhead_info["materialization_compute_usd_by_condition"]
            if not isinstance(reported, dict) or reported.keys() != summary_conditions.keys():
                raise ValueError("materialization costs must cover the measured conditions")
            artifacts = manifest.get("candidate_provenance", {}).get("materialized_artifacts", {})
            for condition in reported:
                elapsed_ms = Decimal(0)
                for run in condition_runs.get(condition, []):
                    key = f"{condition}:{run['task_id']}:{run.get('repetition', 1)}"
                    duration = Decimal(str(artifacts.get(key, {}).get("materialization_elapsed_ms", 0)))
                    if not duration.is_finite() or duration < 0:
                        raise ValueError(f"invalid materialization time for {key!r}")
                    elapsed_ms += duration
                cost = elapsed_ms / Decimal(3600000) * compute_rate
                materialization_costs[condition] = cost
                reported_cost = Decimal(str(reported[condition]))
                if not reported_cost.is_finite() or abs(reported_cost - cost) > Decimal("0.000020"):
                    raise ValueError(f"reported materialization cost does not match {condition!r}")
        except (AttributeError, InvalidOperation, KeyError, TypeError, ValueError) as err:
            recalc_ok = False
            errors.append(f"Artifact materialization accounting error: {err}")

    if explicit_treatment and treatment_cond is not None:
        try:
            reported_increment = Decimal(str(overhead_info["incremental_overhead_compute_usd"]))
            if (
                not reported_increment.is_finite()
                or abs(reported_increment - incremental_ov_cost) > Decimal("0.000020")
                or incremental_ov_cost + Decimal("0.000020") < materialization_costs.get(treatment_cond, 0)
            ):
                raise ValueError("reported incremental cost does not match the measured incremental cost")
        except (InvalidOperation, KeyError, TypeError, ValueError) as err:
            recalc_ok = False
            errors.append(f"Incremental overhead accounting error: {err}")

    if (explicit_treatment and treatment_cond is not None) or has_materialization_costs:
        for condition, condition_summary in summary_conditions.items():
            passes = condition_summary.get("tasks_passed", 0)
            if not passes:
                continue
            cost = cond_recomputed_stats[condition]["compute_cost"]
            if condition == treatment_cond and explicit_treatment:
                cost += incremental_ov_cost
            else:
                cost += materialization_costs.get(condition, 0)
            try:
                expected_cost = cost / Decimal(passes)
                reported_cost = Decimal(str(condition_summary["fully_loaded_cost_per_successful_task_usd"]))
                if not reported_cost.is_finite() or abs(reported_cost - expected_cost) > Decimal("0.000002"):
                    recalc_ok = False
                    errors.append(
                        f"Fully loaded cost recalculation mismatch for {condition!r}: "
                        f"expected {expected_cost:.6f}, reported {reported_cost}"
                    )
            except (InvalidOperation, KeyError, TypeError, ValueError) as err:
                recalc_ok = False
                errors.append(f"Failed parsing fully loaded cost for {condition!r}: {err}")

    recomputed_deltas: dict[str, Any] = {}

    # If summary contains delta_vs_baseline or delta_vs_static, require valid treatment stats
    if summary_delta_base and tp_stats is None:
        recalc_ok = False
        errors.append(f"Summary reports 'tokenpilot_delta_vs_baseline' but treatment arm ({treatment_cond or 'unknown'}) is missing from holdout execution records")

    if base_stats is not None and tp_stats is not None and summary_delta_base:
        in_diff_base = tp_stats["input_tokens"] - base_stats["input_tokens"]
        tot_diff_base = tp_stats["total_tokens"] - base_stats["total_tokens"]
        gross_tok_sav_base = max(0, -tot_diff_base)
        gross_comp_sav_base = max(Decimal("0.000000"), base_stats["compute_cost"] - tp_stats["compute_cost"])
        net_tok_sav_base = -tot_diff_base - ov_tokens
        net_comp_sav_base = (
            base_stats["compute_cost"] - tp_stats["compute_cost"]
            + materialization_costs.get(base_cond, 0) - incremental_ov_cost
        )

        recomputed_deltas[treatment_cond or "tokenpilot"] = {
            "gross_compute_savings_usd": gross_comp_sav_base,
            "gross_token_savings": gross_tok_sav_base,
            "input_tokens_diff": in_diff_base,
            "net_economic_savings_usd": net_comp_sav_base,
            "net_total_token_savings": net_tok_sav_base,
            "total_tokens_diff": tot_diff_base,
        }

        if summary_delta_base.get("input_tokens_diff") != in_diff_base:
            recalc_ok = False
            errors.append(
                f"Input token delta mismatch vs baseline for '{treatment_cond}': summary claims {summary_delta_base.get('input_tokens_diff')}, recalculated {in_diff_base}"
            )
        if summary_delta_base.get("total_tokens_diff") != tot_diff_base:
            recalc_ok = False
            errors.append(
                f"Total token delta mismatch vs baseline for '{treatment_cond}': summary claims {summary_delta_base.get('total_tokens_diff')}, recalculated {tot_diff_base}"
            )
        if summary_delta_base.get("net_total_token_savings") not in (net_tok_sav_base, gross_tok_sav_base - ov_tokens):
            recalc_ok = False
            errors.append(
                f"Net token savings mismatch vs baseline for '{treatment_cond}': summary claims {summary_delta_base.get('net_total_token_savings')}, recalculated {net_tok_sav_base}"
            )
        raw_net_econ = summary_delta_base.get("net_economic_savings_usd")
        if raw_net_econ is not None:
            try:
                act_net_econ = Decimal(str(raw_net_econ))
                if abs(act_net_econ - net_comp_sav_base) > Decimal("0.000050"):
                    recalc_ok = False
                    errors.append(
                        f"Net economic savings mismatch vs baseline for '{treatment_cond}': summary claims {act_net_econ:.6f}, recalculated {net_comp_sav_base:.6f}"
                    )
            except (InvalidOperation, TypeError, ValueError) as err:
                recalc_ok = False
                errors.append(f"Failed parsing net_economic_savings_usd vs baseline: {err}")

        raw_gross_econ = summary_delta_base.get("gross_economic_savings_usd")
        if raw_gross_econ is not None:
            try:
                act_gross_econ = Decimal(str(raw_gross_econ))
                if abs(act_gross_econ - gross_comp_sav_base) > Decimal("0.000050"):
                    recalc_ok = False
                    errors.append(
                        f"Gross economic savings mismatch vs baseline for '{treatment_cond}': summary claims {act_gross_econ:.6f}, recalculated {gross_comp_sav_base:.6f}"
                    )
            except (InvalidOperation, TypeError, ValueError) as err:
                recalc_ok = False
                errors.append(f"Failed parsing gross_economic_savings_usd vs baseline: {err}")

    # Recompute deltas vs static
    if summary_delta_static:
        if "static" not in cond_recomputed_stats:
            recalc_ok = False
            errors.append("Summary reports 'tokenpilot_delta_vs_static' but 'static' arm is missing from holdout execution records")
        elif tp_stats is None:
            recalc_ok = False
            errors.append(f"Summary reports 'tokenpilot_delta_vs_static' but treatment arm ({treatment_cond or 'unknown'}) is missing from holdout execution records")
        else:
            st_stats = cond_recomputed_stats["static"]
            in_diff_static = tp_stats["input_tokens"] - st_stats["input_tokens"]
            tot_diff_static = tp_stats["total_tokens"] - st_stats["total_tokens"]
            gross_tok_sav_static = max(0, -tot_diff_static)
            gross_comp_sav_static = max(Decimal("0.000000"), st_stats["compute_cost"] - tp_stats["compute_cost"])
            net_tok_sav_static = -tot_diff_static - ov_tokens
            net_comp_sav_static = (
                st_stats["compute_cost"] - tp_stats["compute_cost"]
                + materialization_costs.get("static", 0) - incremental_ov_cost
            )

            if summary_delta_static.get("input_tokens_diff") != in_diff_static:
                recalc_ok = False
                errors.append(
                    f"Input token delta mismatch vs static for '{treatment_cond}': summary claims {summary_delta_static.get('input_tokens_diff')}, recalculated {in_diff_static}"
                )
            if summary_delta_static.get("total_tokens_diff") != tot_diff_static:
                recalc_ok = False
                errors.append(
                    f"Total token delta mismatch vs static for '{treatment_cond}': summary claims {summary_delta_static.get('total_tokens_diff')}, recalculated {tot_diff_static}"
                )
            if summary_delta_static.get("net_total_token_savings") not in (net_tok_sav_static, gross_tok_sav_static - ov_tokens):
                recalc_ok = False
                errors.append(
                    f"Net token savings mismatch vs static for '{treatment_cond}': summary claims {summary_delta_static.get('net_total_token_savings')}, recalculated {net_tok_sav_static}"
                )
            raw_net_econ = summary_delta_static.get("net_economic_savings_usd")
            if raw_net_econ is not None:
                try:
                    act_net_econ = Decimal(str(raw_net_econ))
                    if abs(act_net_econ - net_comp_sav_static) > Decimal("0.000050"):
                        recalc_ok = False
                        errors.append(
                            f"Net economic savings mismatch vs static for '{treatment_cond}': summary claims {act_net_econ:.6f}, recalculated {net_comp_sav_static:.6f}"
                        )
                except (InvalidOperation, TypeError, ValueError) as err:
                    recalc_ok = False
                    errors.append(f"Failed parsing net_economic_savings_usd vs static: {err}")

            raw_gross_econ = summary_delta_static.get("gross_economic_savings_usd")
            if raw_gross_econ is not None:
                try:
                    act_gross_econ = Decimal(str(raw_gross_econ))
                    if abs(act_gross_econ - gross_comp_sav_static) > Decimal("0.000050"):
                        recalc_ok = False
                        errors.append(
                            f"Gross economic savings mismatch vs static for '{treatment_cond}': summary claims {act_gross_econ:.6f}, recalculated {gross_comp_sav_static:.6f}"
                        )
                except (InvalidOperation, TypeError, ValueError) as err:
                    recalc_ok = False
                    errors.append(f"Failed parsing gross_economic_savings_usd vs static: {err}")

    checks["check_economic_recalculation"] = recalc_ok

    # Check 9: Claim validity & fraud gates
    claims_ok = True
    delta_base = summary.get("tokenpilot_delta_vs_baseline", {})

    # Gate A: Paid API savings claim check
    for c_name, c_sum in summary_conditions.items():
        ext_billing = c_sum.get("external_api_billing_usd", "0.00")
        if ext_billing != "0.00" and not env_meta.get("paid_api_verified"):
            claims_ok = False
            errors.append(f"False billing claim for '{c_name}': recorded external_api_billing_usd {ext_billing!r} without paid provider receipts")

    # Gate B: Negative net economics / positive savings claim check
    if delta_base:
        pos_net = delta_base.get("positive_net_savings", False)
        sav_elig = delta_base.get("savings_eligible", False)

        recalc_tp = recomputed_deltas.get(treatment_cond or "tokenpilot", {})
        recalc_net_tokens = recalc_tp.get("net_total_token_savings", delta_base.get("net_total_token_savings", 0))
        recalc_net_econ = recalc_tp.get("net_economic_savings_usd")
        if recalc_net_econ is None:
            try:
                recalc_net_econ = Decimal(str(delta_base.get("net_economic_savings_usd", "0.000000")))
            except (InvalidOperation, TypeError, ValueError):
                recalc_net_econ = Decimal("0.000000")

        if pos_net and (recalc_net_tokens <= 0 or recalc_net_econ <= Decimal(0)):
            claims_ok = False
            errors.append(
                f"Fraudulent savings claim: positive_net_savings is True but recalculated net_total_token_savings is {recalc_net_tokens} "
                f"and net_economic_savings_usd is {recalc_net_econ:.6f}"
            )

        in_diff = recalc_tp.get("input_tokens_diff", delta_base.get("input_tokens_diff", 0))
        tot_diff = recalc_tp.get("total_tokens_diff", delta_base.get("total_tokens_diff", 0))

        if sav_elig and in_diff >= 0 and tot_diff >= 0:
            claims_ok = False
            errors.append(
                f"Savings eligibility violation: savings_eligible is True but tokens did not decrease (input_diff: {in_diff}, total_diff: {tot_diff})"
            )

        if sav_elig and not overhead_info.get("optimization_measured", False):
            claims_ok = False
            errors.append("Savings eligibility violation: savings_eligible is True but optimization_overhead was not measured")

        if recalc_net_tokens <= 0 or recalc_net_econ <= Decimal(0):
            warnings.append(
                f"Run demonstrates negative net economics (net tokens: {recalc_net_tokens}, net compute: ${recalc_net_econ:.6f}); honestly reported as negative"
            )

    # Gate C: Candidate provenance check
    decision = manifest.get("selected_decision") or summary.get("selected_decision")
    if decision == "candidate":
        cand = manifest.get("selected_candidate") or summary.get("selected_candidate")
        ov_info = summary.get("optimization_overhead", {})
        tot_ov_tokens = ov_info.get("total_overhead_tokens") or ov_info.get("overhead_total_tokens") or 0
        is_measured = ov_info.get("optimization_measured", False)
        if tot_ov_tokens == 0 and not is_measured:
            claims_ok = False
            errors.append(
                "Invalid optimization claim: selected_decision is 'candidate' but researcher was never executed "
                "(zero researcher calls and zero overhead tokens recorded)"
            )
        if not cand:
            claims_ok = False
            errors.append("Optimizer decision was 'candidate' but selected_candidate provenance is missing")
        else:
            c_id = cand.get("candidate_id")
            p_hash = cand.get("parent_hash")
            trans = cand.get("transform")
            params = cand.get("parameters", {})
            a_hash = cand.get("artifact_hash")
            if p_hash and trans and a_hash and c_id:
                if not SHA256_HEX_PATTERN.match(str(p_hash)):
                    claims_ok = False
                    errors.append(f"Invalid candidate parent_hash format: {p_hash!r}")
                if not SHA256_HEX_PATTERN.match(str(a_hash)):
                    claims_ok = False
                    errors.append(f"Invalid candidate artifact_hash format: {a_hash!r}")
                expected_cid = candidate_identity(p_hash, trans, params, a_hash)
                if expected_cid != c_id:
                    claims_ok = False
                    errors.append(f"Candidate identity mismatch: candidate_id {c_id!r} does not match expected identity {expected_cid!r}")
            else:
                claims_ok = False
                errors.append("Candidate provenance missing required identity fields (parent_hash, transform, parameters, artifact_hash)")

    # Gate D: Adaptive gate provenance audit (when present)
    gate_decision = manifest.get("candidate_provenance", {}).get("gate_decision")
    if gate_decision is not None:
        g_dec = gate_decision.get("decision")
        if g_dec not in ("no_change", "static", "researcher", "adaptive_gate"):
            claims_ok = False
            errors.append(f"Invalid gate decision value in candidate provenance: {g_dec!r}")
        p_ver = gate_decision.get("policy_version")
        p_hash = gate_decision.get("policy_hash")
        p_cfg = gate_decision.get("policy_config")
        if not p_ver or not p_hash or not SHA256_HEX_PATTERN.match(str(p_hash)):
            claims_ok = False
            errors.append("Invalid or missing gate policy_version or policy_hash (64 hex characters required)")
        elif not p_cfg or not isinstance(p_cfg, dict):
            claims_ok = False
            errors.append("Missing or malformed policy_config in gate_decision; cannot verify independent policy hash")
        else:
            from .optimization.gate import OptimizationBudgetPolicy

            try:
                rec_policy = OptimizationBudgetPolicy(
                    allow_researcher=bool(p_cfg.get("allow_researcher", True)),
                    allow_static=bool(p_cfg.get("allow_static", True)),
                    default_reuse_n=int(p_cfg.get("default_reuse_n", 100)),
                    estimated_baseline_tokens_per_task=int(p_cfg.get("estimated_baseline_tokens_per_task", 6000)),
                    estimated_researcher_lifecycle_tokens=int(p_cfg.get("estimated_researcher_lifecycle_tokens", 58000)),
                    estimated_researcher_token_savings_nav=int(p_cfg.get("estimated_researcher_token_savings_nav", 3000)),
                    estimated_static_construction_tokens=int(p_cfg.get("estimated_static_construction_tokens", 0)),
                    estimated_static_token_savings_nav=int(p_cfg.get("estimated_static_token_savings_nav", 1500)),
                    local_compute_usd_per_hour=Decimal(str(p_cfg.get("local_compute_usd_per_hour", "2.00"))),
                    max_candidate_evaluations=int(p_cfg.get("max_candidate_evaluations", 4)),
                    max_compute_time_seconds=float(p_cfg.get("max_compute_time_seconds", 300.0)),
                    max_optimization_cost_ratio=float(p_cfg.get("max_optimization_cost_ratio", 0.50)),
                    max_research_tokens=int(p_cfg.get("max_research_tokens", 70000)),
                    max_researcher_calls=int(p_cfg.get("max_researcher_calls", 2)),
                    min_confidence_threshold=float(p_cfg.get("min_confidence_threshold", 0.60)),
                    regression_risk_token_penalty=int(p_cfg.get("regression_risk_token_penalty", 200)),
                    version=str(p_cfg.get("version", "1.0.0")),
                )
                recomputed_hash = rec_policy.compute_policy_hash()
                if recomputed_hash != p_hash:
                    claims_ok = False
                    errors.append(
                        f"Gate policy_hash mismatch: recorded {p_hash!r}, independently recomputed {recomputed_hash!r} from policy_config"
                    )
            except (TypeError, ValueError, KeyError, AttributeError, InvalidOperation) as err:
                claims_ok = False
                errors.append(f"Failed to independently recalculate gate policy_hash from policy_config: {err}")

        reason_code = gate_decision.get("reason_code")
        if decision == "adaptive_gate" and g_dec != "adaptive_gate":
            claims_ok = False
            errors.append(
                f"Contradiction in gate provenance: manifest.selected_decision is 'adaptive_gate' "
                f"but gate_decision.decision is {g_dec!r}"
            )
        if g_dec == "adaptive_gate" and decision != "adaptive_gate":
            claims_ok = False
            errors.append(
                f"Contradiction in gate provenance: gate_decision.decision is 'adaptive_gate' "
                f"but manifest.selected_decision is {decision!r}"
            )

        if g_dec == "no_change" and decision == "candidate":
            claims_ok = False
            errors.append(
                f"Contradiction between gate decision ({g_dec!r}, reason: {reason_code!r}) and selected_decision ({decision!r})"
            )
        if reason_code == "direct_file_negative_control" and decision == "candidate":
            claims_ok = False
            errors.append(
                "Contradiction: gate identified direct_file_negative_control but selected_decision is 'candidate'"
            )

        # Audit per-task decisions, treatments, and materialized artifacts
        task_decs = gate_decision.get("task_decisions")
        task_treats = gate_decision.get("task_treatments", {})
        mat_artifacts = manifest.get("candidate_provenance", {}).get("materialized_artifacts", {})

        if task_decs is not None and isinstance(task_decs, dict):
            for t_id in holdout_tasks:
                if t_id not in task_decs:
                    claims_ok = False
                    errors.append(f"Missing task_decision for holdout task {t_id!r} in gate_decision.task_decisions")
                    continue
                t_obj = task_decs[t_id]
                if not isinstance(t_obj, dict):
                    claims_ok = False
                    errors.append(f"Malformed task_decision entry for task {t_id!r}: expected dict, got {t_obj!r}")
                    continue
                t_choice = t_obj.get("decision")
                t_reason = t_obj.get("reason_code")
                if t_choice not in ("no_change", "static", "researcher"):
                    claims_ok = False
                    errors.append(f"Invalid task decision for task {t_id!r}: {t_choice!r}")
                if t_reason == "direct_file_negative_control" and t_choice != "no_change":
                    claims_ok = False
                    errors.append(
                        f"Task {t_id!r} has reason_code 'direct_file_negative_control' but decision is {t_choice!r}"
                    )

                # Determine expected treatment in 'tokenpilot' arm
                if t_choice == "no_change":
                    expected_treat = "no_change"
                elif t_choice == "static":
                    expected_treat = "static"
                elif t_choice == "researcher":
                    if decision == "candidate":
                        expected_treat = "tokenpilot"
                    elif decision == "static":
                        expected_treat = "static"
                    else:
                        expected_treat = "no_change"
                else:
                    expected_treat = "no_change"

                # Check task_treatments mapping
                if task_treats:
                    rec_treat = task_treats.get(t_id)
                    if rec_treat != expected_treat:
                        claims_ok = False
                        errors.append(
                            f"Task {t_id!r} treatment mismatch: task_decision is {t_choice!r} "
                            f"(expected treatment {expected_treat!r}), but task_treatments records {rec_treat!r}"
                        )

                # Check runs for this task under condition 'tokenpilot'
                tp_runs = [r for r in runs if r.get("condition") == "tokenpilot" and r.get("task_id") == t_id]
                for r_tp in tp_runs:
                    actual_treat = r_tp.get("effective_treatment")
                    if actual_treat is not None and actual_treat != expected_treat:
                        claims_ok = False
                        errors.append(
                            f"Run {r_tp.get('attempt_id')} executed effective_treatment {actual_treat!r}, "
                            f"expected {expected_treat!r} from task_decision {t_choice!r}"
                        )

                    rep_num = r_tp.get("repetition", 1)
                    mat_key = f"tokenpilot:{t_id}:{rep_num}"

                    # Verify consistency with materialized artifacts
                    if expected_treat == "no_change" and mat_key in mat_artifacts:
                        claims_ok = False
                        errors.append(
                            f"Artifact materialization violation: task {t_id!r} had treatment 'no_change' "
                            f"but materialized artifact {mat_key!r} exists"
                        )
                    elif expected_treat == "static":
                        if mat_key not in mat_artifacts:
                            claims_ok = False
                            errors.append(
                                f"Artifact materialization violation: task {t_id!r} had treatment 'static' "
                                f"but no materialized artifact found at {mat_key!r}"
                            )
                        else:
                            art_meta = mat_artifacts[mat_key]
                            if (
                                art_meta.get("file_name") != "CATALOG.md"
                                or art_meta.get("artifact_type") != "metadata_catalog"
                            ):
                                claims_ok = False
                                errors.append(
                                    f"Artifact materialization violation: task {t_id!r} had treatment 'static' "
                                    f"but artifact metadata at {mat_key!r} is not a valid static metadata_catalog: {art_meta}"
                                )
                    elif expected_treat == "tokenpilot" and mat_key not in mat_artifacts:
                        claims_ok = False
                        errors.append(
                            f"Artifact materialization violation: task {t_id!r} had treatment 'tokenpilot' "
                            f"but no materialized artifact found at {mat_key!r}"
                        )

        be_analysis = gate_decision.get("break_even_analysis")
        if not be_analysis or not isinstance(be_analysis.get("scenarios"), list):
            claims_ok = False
            errors.append("Missing or invalid break_even_analysis in gate_decision")
        else:
            scenario_ns = {s.get("scenario_n") for s in be_analysis.get("scenarios", [])}
            if not {1, 10, 100, 1000}.issubset(scenario_ns):
                claims_ok = False
                errors.append(f"Gate break_even_analysis must include scenarios N in {{1, 10, 100, 1000}}, got {scenario_ns}")
        # Verify holdout split isolation:
        feat = gate_decision.get("features", {})
        if feat.get("is_holdout") is True and feat.get("trace") is not None:
            claims_ok = False
            errors.append("Split isolation violation: gate features extracted trace telemetry from a holdout task")

    # Gate E: Experiment protocol and pre-registration commitment audit (when present)
    proto_data = manifest.get("protocol")
    proto_commitment = (
        manifest.get("preregistration_commitment_sha256")
        or manifest.get("splits", {}).get("preregistration_commitment_sha256")
    )

    if proto_data is not None:
        if not isinstance(proto_data, dict):
            claims_ok = False
            errors.append("Invalid protocol format in manifest: expected dictionary")
        else:
            from .benchmark.protocol import ExperimentProtocol

            try:
                reconstructed_proto = ExperimentProtocol.from_dict(proto_data)
                recomputed_hash = reconstructed_proto.compute_protocol_hash()
                declared_hash = proto_data.get("protocol_hash")
                if declared_hash and declared_hash != recomputed_hash:
                    claims_ok = False
                    errors.append(
                        f"Protocol hash mismatch: declared {declared_hash!r}, "
                        f"independently recomputed {recomputed_hash!r}"
                    )
                if proto_commitment and proto_commitment != recomputed_hash:
                    claims_ok = False
                    errors.append(
                        f"Pre-registration commitment hash mismatch: manifest commitment {proto_commitment!r}, "
                        f"independently recomputed {recomputed_hash!r}"
                    )

                # Verify runtime configuration matches protocol
                proto_cfg = proto_data.get("runtime_config", {})
                for k, v in proto_cfg.items():
                    if k in cfg_meta and cfg_meta[k] != v:
                        claims_ok = False
                        errors.append(
                            f"Protocol configuration mismatch: parameter '{k}' declared {v!r} in protocol, "
                            f"got {cfg_meta[k]!r} in manifest configuration"
                        )

                if proto_data.get("acceptance_criteria", {}).get("readiness_only") is True and (
                    summary.get("comparison_eligible")
                    or delta_base.get("savings_eligible")
                    or delta_base.get("positive_net_savings")
                ):
                    claims_ok = False
                    errors.append("A frozen readiness pilot cannot support independent savings claims")

                private_specs = [
                    task for task in proto_data.get("tasks", [])
                    if task.get("independent_audit_sha256")
                ]
                if private_specs:
                    actual_revisions = {
                        (repo.get("name"), repo.get("commit"), repo.get("upstream_url"), repo.get("license"))
                        for repo in repo_meta.get("repositories", [repo_meta])
                    }
                    for task in private_specs:
                        expected_revision = (
                            task["repo_name"], task["repo_commit"], task.get("repo_upstream"),
                            task.get("repo_license"),
                        )
                        if expected_revision not in actual_revisions:
                            claims_ok = False
                            errors.append(f"Sealed repository provenance mismatch for {task['task_id']!r}")

                # Verify budgets
                budgets = proto_data.get("budgets", {})
                max_total_turns = budgets.get("max_total_turns")
                max_total_wall = budgets.get("max_total_wall_clock_seconds")
                max_total_tokens = budgets.get("max_total_tokens")
                max_compute_usd_val = budgets.get("max_estimated_compute_usd")

                actual_turns = sum(r.get("turns", 0) for r in runs)
                actual_wall_sec = sum(r.get("wall_clock_ms", 0.0) for r in runs) / 1000.0
                actual_tokens = sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in runs)

                if max_total_turns is not None and actual_turns > max_total_turns:
                    claims_ok = False
                    errors.append(
                        f"Protocol budget exceeded: total turns {actual_turns} exceeds max_total_turns {max_total_turns}"
                    )
                if max_total_wall is not None and actual_wall_sec > max_total_wall:
                    claims_ok = False
                    errors.append(
                        f"Protocol budget exceeded: total wall-clock duration {actual_wall_sec:.1f}s "
                        f"exceeds max_total_wall_clock_seconds {max_total_wall}s"
                    )
                context_reservation = budgets.get("max_context_tokens_per_turn")
                if context_reservation is not None:
                    if (
                        type(context_reservation) is not int
                        or type(max_total_tokens) is not int
                        or not 0 < context_reservation < max_total_tokens
                    ):
                        claims_ok = False
                        errors.append("Invalid frozen context reservation for the token budget")
                        max_total_tokens = None
                    elif any(
                        r.get("failure_reason") == "token_budget_unverified"
                        or (r.get("turns", 0) > 0 and r.get("telemetry_complete") is not True)
                        for r in runs
                    ):
                        claims_ok = False
                        errors.append("Protocol token budget is unverified for an observed provider call")
                if max_total_tokens is not None and actual_tokens > max_total_tokens:
                    claims_ok = False
                    errors.append(
                        f"Protocol budget exceeded: total tokens {actual_tokens} exceeds max_total_tokens {max_total_tokens}"
                    )
                if max_compute_usd_val is not None:
                    compute_rate_str = budgets.get("compute_rate_usd_per_hour", "2.00")
                    compute_rate = Decimal(str(compute_rate_str))
                    actual_compute_usd = (Decimal(str(actual_wall_sec)) / Decimal(3600)) * compute_rate
                    if actual_compute_usd > Decimal(str(max_compute_usd_val)):
                        claims_ok = False
                        errors.append(
                            f"Protocol budget exceeded: estimated compute cost ${actual_compute_usd:.6f} "
                            f"exceeds max_estimated_compute_usd ${Decimal(str(max_compute_usd_val)):.6f}"
                        )

                # Verify acceptance criteria
                acc_crit = proto_data.get("acceptance_criteria", {})
                if acc_crit.get("require_artifact_access_for_advantage", True):
                    # Check if static arm claimed savings
                    for cond_name, c_dict in summary.get("conditions", {}).items():
                        if cond_name in ("static", "static_catalog", "active_static", "active_static_catalog"):
                            c_accessed = c_dict.get("navigation_artifacts_accessed", 0)
                            delta_base = summary.get("tokenpilot_delta_vs_baseline", {})
                            if (
                                (delta_base.get("savings_eligible") is True or delta_base.get("positive_net_savings") is True)
                                and c_accessed == 0
                            ):
                                claims_ok = False
                                errors.append(
                                    "Protocol acceptance criteria violation: require_artifact_access_for_advantage failed; "
                                    f"{cond_name} condition claimed savings without accessing the navigation artifact"
                                )

                if acc_crit.get("forbid_cloud_billing_claims", True):
                    for cond_name, c_dict in summary.get("conditions", {}).items():
                        billing = c_dict.get("external_api_billing_usd")
                        if billing is not None and billing != "0.00":
                            claims_ok = False
                            errors.append(
                                f"Protocol acceptance criteria violation: forbid_cloud_billing_claims failed; "
                                f"condition '{cond_name}' recorded external_api_billing_usd {billing!r} for local inference"
                            )

            except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as err:
                claims_ok = False
                errors.append(f"Failed to independently verify experiment protocol in manifest: {err}")
    elif proto_commitment:
        claims_ok = False
        errors.append("Manifest declares preregistration_commitment_sha256 but omits protocol definition")

    checks["check_claim_validity"] = claims_ok

    valid = all(checks.values()) and len(errors) == 0

    summary_info = {
        "benchmark_mode": mode,
        "conditions": list(summary_conditions.keys()),
        "configuration_provenance": cfg_prov,
        "data_origin": data_origin,
        "holdout_sealed": is_sealed,
        "model_id": env_meta.get("model_id"),
        "total_runs": len(runs),
    }
    if proto_data is not None:
        summary_info["protocol_id"] = proto_data.get("protocol_id")
        summary_info["protocol_hash"] = proto_commitment or proto_data.get("protocol_hash")

    return VerificationResult(
        bundle_id=bundle_id,
        checks=checks,
        errors=tuple(errors),
        schema_version=schema_version,
        summary=summary_info,
        valid=valid,
        warnings=tuple(warnings),
    )
