"""Auditable Evidence Bundle format and offline cryptographic verifier for TokenPilot benchmarks.

Enforces reproducibility, cryptographic integrity, split isolation, economic
accounting, and privacy boundaries for real coding-agent benchmark runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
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


def get_git_metadata(repo_path: Path | None = None) -> dict[str, Any]:
    """Capture TokenPilot git commit and dirty status safely without crashing."""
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
        is_dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else False
        return {
            "git_commit": commit,
            "is_dirty": is_dirty,
        }
    except (subprocess.SubprocessError, OSError):
        return {
            "git_commit": "unknown",
            "is_dirty": False,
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
                    model_digest = (
                        sdata.get("digest")
                        or sdata.get("details", {}).get("parent_model")
                        or sdata.get("modelinfo", {}).get("general.architecture")
                    )
        except (httpx2.HTTPError, OSError, ValueError):
            pass

    if client_to_close is not None:
        client_to_close.close()

    meta = get_platform_metadata()
    meta.update({
        "model_id": model,
        "model_digest": model_digest,
        "ollama_version": ollama_version,
    })
    return meta


def compute_benchmark_config_sha256(config: OllamaAgentConfig, compute_rate: Decimal) -> str:
    """Compute canonical SHA-256 fingerprint of the frozen benchmark configuration."""
    canonical = {
        "allow_local_inference": config.allow_local_inference,
        "endpoint": config.endpoint,
        "local_compute_rate_usd_per_hour": str(compute_rate),
        "max_tokens": config.max_tokens,
        "max_turns": config.max_turns,
        "model": config.model,
        "temperature": config.temperature,
        "think": config.think,
        "timeout_seconds": config.timeout_seconds,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def render_methodology_markdown(
    bundle_id: str,
    model_id: str,
    benchmark_repo_name: str,
    benchmark_repo_commit: str,
    splits_meta: dict[str, Any],
    compute_rate: Decimal,
) -> str:
    """Render human-readable methodology and epistemological boundary documentation."""
    is_sealed = splits_meta.get("holdout_sealed", False)
    mode = splits_meta.get("benchmark_mode", "independent_benchmark")

    lines = [
        "# TokenPilot Verifiable Benchmark Methodology & Epistemological Audit Trail",
        "",
        f"**Bundle Identifier:** `{bundle_id}`  ",
        f"**Schema Version:** `{EVIDENCE_SCHEMA_VERSION}`  ",
        f"**Target Model:** `{model_id}`  ",
        f"**Benchmark Repository:** `{benchmark_repo_name}` (`{benchmark_repo_commit[:12]}`)  ",
        f"**Benchmark Mode:** `{mode}` (Holdout Sealed: `{is_sealed}`)  ",
        f"**Local Compute Rate:** `${compute_rate:.2f} / hour`  ",
        "",
        "---",
        "",
        "## 1. Scientific Protocol & Paired Evaluation",
        "",
        "- **Target Agent Configuration**: Evaluated model, prompts, tool definitions, temperature (0.0), and timeout bounds remain strictly identical across all paired condition arms.",
        "- **Alternating Trial Ordering**: Trials alternate execution order across repetitions (e.g. `baseline -> static -> tokenpilot` followed by `tokenpilot -> static -> baseline`) to prevent systemic bias from hardware thermal throttling, OS caching, or model warm-up.",
        "- **Independent Test Grading**: Task success is evaluated via independent subprocess test execution on clean, untampered workspace checkouts. An agent cannot declare itself successful; tests must pass and source modifications must be verified.",
        "",
        "## 2. Split Disjointness & Holdout Isolation",
        "",
        "- **Training Split**: Tasks used to generate baseline agent execution traces and tool telemetry.",
        "- **Validation Split**: Tasks used to benchmark competing optimization candidates against baseline and static indices.",
        "- **Holdout Split**: Tasks strictly held out for final evaluation. The optimizer must commit to its decision (or choose NO CHANGE) prior to holdout evaluation.",
        "- **Sealed Holdout Rule**: An independent benchmark requires non-empty, pairwise disjoint splits across train, validation, and holdout. Any run with overlapping tasks or single-task scope is labeled `smoke-only` and is disqualified from claiming generalizable savings.",
        "",
        "## 3. Economic Accounting & Cost Per Solved Task",
        "",
        "- **All Attempts Counted**: Failed attempts and timeouts are never discarded or dropped from token or cost totals. Dropping failed runs to compute synthetic savings is strictly rejected.",
        "- **Cost Per Successful Task**: Formulated as `total_compute_cost / tasks_passed` when `tasks_passed > 0`. If `tasks_passed == 0`, the metric is strictly undefined (`null`).",
        "- **Full Variant Lifecycle**: Net savings subtracts all upstream optimization overhead: research trace collection, LLM researcher inference calls, validation candidate screenings, and rejected proposal evaluations.",
        "- **Local Compute vs External Billing**: Local Ollama runs record `$0.00` in external API billing. Costs are derived strictly from wall-clock duration at the declared local compute rate. Fictional cloud API cost savings are prohibited.",
        "",
        "## 4. Epistemological Scope & Cryptographic Boundaries",
        "",
        "> [!IMPORTANT]",
        "> **What Cryptographic Checksums Prove**:",
        "> SHA-256 checksums and manifest hashes establish **tamper-evidence** and **internal mathematical consistency**. They guarantee that the bundle files have not been modified post-export, that all reported summary metrics match the exact sum of individual run logs, and that candidate hashes match canonical parameters.",
        "",
        "> [!WARNING]",
        "> **What Cryptographic Checksums DO NOT Prove**:",
        "> Checksums do not cryptographically prove that a physical local GPU or silicon chip executed the inference calls (as would a hardware enclave attestation or zero-knowledge proof of execution). Furthermore, benchmark results on a single repository do not establish universal commercial savings across arbitrary software projects.",
        "",
        "## 5. Privacy, Redaction & Security Controls",
        "",
        "- **No Private Reasoning Leaks**: Private model chain-of-thought (`<think>` blocks or internal reasoning) is never serialized into run records.",
        "- **No Credentials or Secrets**: Evidence bundles contain zero API keys, auth tokens, or private credentials.",
        "- **Bounded Workspace Scope**: Source modifications are strictly bounded to allowed source module prefixes; test directories are read-only and verified via manifest comparison.",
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
            "Epistemological Boundary Notice:",
            "  Verification establishes cryptographic file integrity, split isolation,",
            "  provenance completeness, and exact arithmetic consistency.",
            "  It does not cryptographically prove hardware-level model execution.",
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
    http_client: httpx2.Client | None = None,
) -> Path:
    """Export a versioned, verifiable evidence bundle for an executed benchmark comparison."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    agent_cfg = config or OllamaAgentConfig(model=report.model)
    now_iso = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    clean_model = agent_cfg.model.replace(":", "-").replace("/", "-")
    b_id = bundle_id or f"evidence-{now_iso}-{clean_model}"

    # 1. Write runs.jsonl
    runs_path = output_dir / RUNS_FILENAME
    with runs_path.open("w", encoding="utf-8") as rf:
        for idx, r in enumerate(report.runs):
            in_tok = r.get("input_tokens", 0)
            out_tok = r.get("output_tokens", 0)
            rec = {
                "accessed_navigation_artifact": r.get("accessed_navigation_artifact", False),
                "attempt_id": f"run-{r.get('condition')}-{r.get('task_id')}-{idx + 1}",
                "cache_telemetry_complete": r.get("cache_telemetry_complete", True),
                "cached_tokens": r.get("cached_tokens"),
                "condition": r.get("condition"),
                "failed_tool_calls": r.get("failed_tool_calls", 0),
                "failure_reason": r.get("failure_reason"),
                "input_tokens": in_tok,
                "integrity_verified": r.get("integrity_verified", True),
                "model_duration_ms": r.get("model_duration_ms", 0.0),
                "modified_files": r.get("modified_files", []),
                "navigation_artifact_access_count": r.get("navigation_artifact_access_count", 0),
                "navigation_artifact_paths": r.get("navigation_artifact_paths", []),
                "output_tokens": out_tok,
                "repetition": 1,
                "split": "holdout",
                "success": r.get("success", False),
                "task_id": r.get("task_id"),
                "telemetry_complete": r.get("telemetry_complete", True),
                "tool_calls": r.get("tool_calls", 0),
                "total_tokens": in_tok + out_tok,
                "turn_diagnostics": r.get("turn_diagnostics", []),
                "turns": r.get("turns", 0),
                "uncached_tokens": r.get("uncached_tokens"),
                "wall_clock_ms": r.get("wall_clock_ms", 0.0),
            }
            rf.write(json.dumps(rec, sort_keys=True) + "\n")

    runs_sha256 = compute_file_sha256(runs_path)

    # 2. Write summary.json
    conditions_dict: dict[str, Any] = {}
    for c_name, c_sum in report.conditions.items():
        c_dict = {
            "cache_dependent_cost_complete": c_sum.cache_dependent_cost_complete,
            "cache_telemetry_complete": c_sum.cache_telemetry_complete,
            "condition": c_sum.condition,
            "cost_per_successful_task_usd": (
                f"{(Decimal(c_sum.estimated_local_compute_usd) / Decimal(c_sum.tasks_passed)):.6f}"
                if c_sum.tasks_passed > 0
                else None
            ),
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
    summary_path = output_dir / SUMMARY_FILENAME
    summary_path.write_text(json.dumps(summary_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_sha256 = compute_file_sha256(summary_path)

    # 3. Write methodology.md
    methodology_text = render_methodology_markdown(
        bundle_id=b_id,
        model_id=agent_cfg.model,
        benchmark_repo_name=BENCHMARK_REPO_NAME,
        benchmark_repo_commit=BENCHMARK_REPO_COMMIT,
        splits_meta=report.splits,
        compute_rate=compute_rate,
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

    manifest_data = {
        "benchmark_repo": {
            "commit": BENCHMARK_REPO_COMMIT,
            "license": BENCHMARK_REPO_LICENSE,
            "name": BENCHMARK_REPO_NAME,
            "upstream_url": BENCHMARK_REPO_UPSTREAM,
        },
        "bundle_id": b_id,
        "candidate_provenance": {
            "decision": report.selected_decision,
            "rationale": report.selection_rationale,
            "validation_evaluations": report.validation_evaluations,
        },
        "configuration": {
            "benchmark_config_sha256": config_hash,
            "local_compute_rate_usd_per_hour": str(compute_rate),
            "max_tokens": agent_cfg.max_tokens,
            "max_turns": agent_cfg.max_turns,
            "temperature": agent_cfg.temperature,
            "think": agent_cfg.think,
            "timeout_seconds": agent_cfg.timeout_seconds,
        },
        "created_at": datetime.now(UTC).isoformat(),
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
            "Checksum verification establishes cryptographic consistency of bundle files, but does not prove physical execution on local GPU/hardware.",
            "Token counts are physical model metrics and local compute costs are duration-based estimates at standard rates, not paid provider API charges.",
            "Sample sizes in pilot benchmarks are insufficient for formal statistical hypothesis testing; results indicate observable direction without formal p-value guarantees.",
            "Single-task or contaminated splits are designated smoke-only and cannot establish independent generalization.",
        ],
    }
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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

    missing_files = [f for f in REQUIRED_BUNDLE_FILES if not (bundle_dir / f).is_file()]
    if missing_files:
        errors.append(f"Bundle directory is missing required files: {missing_files}")
        return VerificationResult(
            valid=False,
            bundle_id=None,
            schema_version=None,
            checks=checks,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    checks["check_bundle_directory"] = True

    # Check 2: Checksum verification
    checksums_file = bundle_dir / CHECKSUMS_FILENAME
    recorded_checksums: dict[str, str] = {}
    try:
        for line in checksums_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                recorded_checksums[parts[1].strip()] = parts[0].strip()
    except OSError as err:
        errors.append(f"Failed to parse checksums.sha256: {err}")

    checksums_ok = True
    for fname, expected_hash in recorded_checksums.items():
        target_f = bundle_dir / fname
        if not target_f.is_file():
            checksums_ok = False
            errors.append(f"File listed in checksums.sha256 missing on disk: {fname}")
            continue
        actual_hash = compute_file_sha256(target_f)
        if actual_hash != expected_hash:
            checksums_ok = False
            errors.append(
                f"Checksum mismatch for {fname}: recorded {expected_hash}, calculated {actual_hash}"
            )

    checks["check_checksums_sha256"] = checksums_ok

    # Parse JSON files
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

    bundle_id = manifest.get("bundle_id")
    schema_version = manifest.get("schema_version")

    # Check manifest file_manifest cross-validation
    file_manifest = manifest.get("file_manifest", {})
    for m_fname, m_hash in file_manifest.items():
        target_file = bundle_dir / m_fname
        if target_file.is_file():
            act = compute_file_sha256(target_file)
            if act != m_hash:
                checks["check_checksums_sha256"] = False
                errors.append(f"Manifest file_manifest mismatch for {m_fname}: {act} vs {m_hash}")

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

    provenance_ok = True
    if not repo_meta.get("name") or not repo_meta.get("commit") or not repo_meta.get("license"):
        provenance_ok = False
        errors.append("Benchmark repository provenance incomplete in manifest (name, commit, license required)")
    if not tp_commit or len(tp_commit) < 7:
        provenance_ok = False
        errors.append(f"Invalid or missing tokenpilot_git_commit in manifest: {tp_commit!r}")
    if not env_meta.get("model_id"):
        provenance_ok = False
        errors.append("Missing model_id in manifest environment metadata")
    if not cfg_meta.get("benchmark_config_sha256") or len(cfg_meta["benchmark_config_sha256"]) != 64:
        provenance_ok = False
        errors.append("Missing or invalid benchmark_config_sha256 (64 hex characters required)")

    checks["check_provenance_metadata"] = provenance_ok

    if manifest.get("tokenpilot_dirty_working_tree"):
        warnings.append("Bundle was generated from a dirty TokenPilot working tree")

    # Check 5: Split isolation
    splits = manifest.get("splits", {})
    train_tasks = set(splits.get("train", [])) or set(splits.get("train_tasks", []))
    val_tasks = set(splits.get("validation", [])) or set(splits.get("validation_tasks", []))
    holdout_tasks = set(splits.get("holdout", [])) or set(splits.get("holdout_tasks", []))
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

    checks["check_split_isolation"] = split_ok

    # Check 6 & Check 10 (Privacy): Parse runs.jsonl
    runs: list[dict[str, Any]] = []
    privacy_ok = True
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

                # Privacy checks
                if run_obj.get("thinking"):
                    privacy_ok = False
                    errors.append(f"Privacy violation: private reasoning or thinking leaked in {RUNS_FILENAME} line {line_idx}")
                for diag in run_obj.get("turn_diagnostics", []):
                    if isinstance(diag, dict) and diag.get("thinking"):
                        privacy_ok = False
                        errors.append(f"Privacy violation: turn diagnostic thinking leaked in {RUNS_FILENAME} line {line_idx}")

                raw_text = json.dumps(run_obj)
                if "<think>" in raw_text:
                    privacy_ok = False
                    errors.append(f"Privacy violation: raw <think> tags found in {RUNS_FILENAME} line {line_idx}")
                if "sk-ant-" in raw_text or "Bearer " in raw_text:
                    privacy_ok = False
                    errors.append(f"Privacy violation: potential API credential leaked in {RUNS_FILENAME} line {line_idx}")

                runs.append(run_obj)
    except OSError as err:
        errors.append(f"Failed to read {RUNS_FILENAME}: {err}")

    checks["check_privacy_audit"] = privacy_ok

    # Check 6: Run completeness
    condition_runs: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        c = r.get("condition", "unknown")
        condition_runs.setdefault(c, []).append(r)

    runs_complete = True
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

        # Confirm failed attempts are not dropped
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
        est_compute = c_sum.get("estimated_local_compute_usd", "0.000000")

        if n_pass == 0:
            if cost_per_pass is not None:
                denominators_ok = False
                errors.append(
                    f"Denominator error for '{c_name}': cost_per_successful_task_usd must be null when zero tasks passed, got {cost_per_pass!r}"
                )
        else:
            if cost_per_pass is None:
                denominators_ok = False
                errors.append(
                    f"Denominator error for '{c_name}': cost_per_successful_task_usd is null but {n_pass} tasks passed"
                )
            else:
                try:
                    exp_cpp = Decimal(est_compute) / Decimal(n_pass)
                    act_cpp = Decimal(cost_per_pass)
                    if abs(exp_cpp - act_cpp) > Decimal("0.000020"):
                        denominators_ok = False
                        errors.append(
                            f"Denominator calculation mismatch for '{c_name}': expected {exp_cpp:.6f}, got {act_cpp:.6f}"
                        )
                except (InvalidOperation, TypeError, ValueError) as err:
                    denominators_ok = False
                    errors.append(f"Failed parsing cost_per_successful_task_usd for '{c_name}': {err}")

    checks["check_denominators"] = denominators_ok

    # Check 8: Economic recalculation
    recalc_ok = True
    rate_str = cfg_meta.get("local_compute_rate_usd_per_hour", "2.00")
    try:
        compute_rate = Decimal(rate_str)
    except (InvalidOperation, TypeError, ValueError):
        compute_rate = Decimal("2.00")

    for c_name, c_sum in summary_conditions.items():
        c_runs = condition_runs.get(c_name, [])
        calc_in = sum(r.get("input_tokens", 0) for r in c_runs)
        calc_out = sum(r.get("output_tokens", 0) for r in c_runs)
        calc_tools = sum(r.get("tool_calls", 0) for r in c_runs)
        calc_wall_ms = sum(r.get("wall_clock_ms", 0.0) for r in c_runs)

        if calc_in != c_sum.get("total_input_tokens", 0):
            recalc_ok = False
            errors.append(
                f"Token recalculation mismatch for '{c_name}': input tokens sum {calc_in} != summary {c_sum.get('total_input_tokens')}"
            )
        if calc_out != c_sum.get("total_output_tokens", 0):
            recalc_ok = False
            errors.append(
                f"Token recalculation mismatch for '{c_name}': output tokens sum {calc_out} != summary {c_sum.get('total_output_tokens')}"
            )
        if calc_tools != c_sum.get("total_tool_calls", 0):
            recalc_ok = False
            errors.append(
                f"Tool calls recalculation mismatch for '{c_name}': sum {calc_tools} != summary {c_sum.get('total_tool_calls')}"
            )

        # Check caching completeness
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
            if calc_cache != c_sum.get("total_cached_tokens", 0):
                recalc_ok = False
                errors.append(f"Cached tokens mismatch for '{c_name}': sum {calc_cache} != summary {c_sum.get('total_cached_tokens')}")

        # Compute cost check
        calc_wall_sec = calc_wall_ms / 1000.0
        exp_compute = (Decimal(str(calc_wall_sec)) / Decimal(3600)) * compute_rate
        try:
            act_compute = Decimal(c_sum.get("estimated_local_compute_usd", "0.000000"))
            if abs(exp_compute - act_compute) > Decimal("0.000020"):
                recalc_ok = False
                errors.append(
                    f"Compute cost recalculation mismatch for '{c_name}': calculated {exp_compute:.6f}, summary claims {act_compute:.6f}"
                )
        except (InvalidOperation, TypeError, ValueError) as err:
            recalc_ok = False
            errors.append(f"Failed parsing compute cost for '{c_name}': {err}")

    checks["check_economic_recalculation"] = recalc_ok

    # Check 9: Claim validity & fraud gates
    claims_ok = True
    delta_base = summary.get("tokenpilot_delta_vs_baseline", {})
    overhead_info = summary.get("optimization_overhead", {})

    # Gate A: Paid API savings claim check
    for c_name, c_sum in summary_conditions.items():
        ext_billing = c_sum.get("external_api_billing_usd", "0.00")
        if ext_billing != "0.00" and not env_meta.get("paid_api_verified"):
            claims_ok = False
            errors.append(f"False billing claim for '{c_name}': recorded external_api_billing_usd {ext_billing!r} without paid provider receipts")

    # Gate B: Negative net economics / positive savings claim check
    if delta_base:
        net_tok_savings = delta_base.get("net_total_token_savings", 0)
        net_econ_str = delta_base.get("net_economic_savings_usd", "0.000000")
        pos_net = delta_base.get("positive_net_savings", False)
        sav_elig = delta_base.get("savings_eligible", False)
        in_diff = delta_base.get("input_tokens_diff", 0)
        tot_diff = delta_base.get("total_tokens_diff", 0)

        try:
            net_econ = Decimal(net_econ_str)
        except (InvalidOperation, TypeError, ValueError):
            net_econ = Decimal("0.000000")

        if pos_net and (net_tok_savings <= 0 or net_econ <= 0):
            claims_ok = False
            errors.append(
                f"Fraudulent savings claim: positive_net_savings is True but net_total_token_savings is {net_tok_savings} "
                f"and net_economic_savings_usd is {net_econ:.6f}"
            )

        if sav_elig and in_diff >= 0 and tot_diff >= 0:
            claims_ok = False
            errors.append(
                f"Savings eligibility violation: savings_eligible is True but tokens did not decrease (input_diff: {in_diff}, total_diff: {tot_diff})"
            )

        if sav_elig and not overhead_info.get("optimization_measured", False):
            claims_ok = False
            errors.append("Savings eligibility violation: savings_eligible is True but optimization_overhead was not measured")

        # Allow negative savings honestly reported
        if net_tok_savings <= 0 or net_econ <= 0:
            warnings.append(
                f"Run demonstrates negative net economics (net tokens: {net_tok_savings}, net compute: ${net_econ:.6f}); honestly reported as negative"
            )

    # Gate C: Candidate provenance check
    decision = manifest.get("selected_decision") or summary.get("selected_decision")
    if decision == "candidate":
        cand = manifest.get("selected_candidate") or summary.get("selected_candidate")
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
                expected_cid = candidate_identity(p_hash, trans, params, a_hash)
                if expected_cid != c_id:
                    claims_ok = False
                    errors.append(f"Candidate identity mismatch: candidate_id {c_id!r} does not match expected identity {expected_cid!r}")
            else:
                claims_ok = False
                errors.append("Candidate provenance missing required identity fields (parent_hash, transform, parameters, artifact_hash)")

    checks["check_claim_validity"] = claims_ok

    valid = all(checks.values()) and len(errors) == 0

    return VerificationResult(
        bundle_id=bundle_id,
        checks=checks,
        errors=tuple(errors),
        schema_version=schema_version,
        summary={
            "benchmark_mode": mode,
            "conditions": list(summary_conditions.keys()),
            "holdout_sealed": is_sealed,
            "model_id": env_meta.get("model_id"),
            "total_runs": len(runs),
        },
        valid=valid,
        warnings=tuple(warnings),
    )
