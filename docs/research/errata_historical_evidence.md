# TokenPilot Historical Evidence Errata & Audit Ledger

**Schema Version**: `tokenpilot-errata-v1`  
**Ledger Policy**: Append-only. Historical evidence bundles, frozen protocol files, and cryptographic commit hashes are never rewritten retroactively.

---

## Erratum E-20261119-01: Stage 7.5 Dirty Working Tree Flag

- **Affected Bundle**: `benchmarks/evidence/stage7_5_verified_repair_run/` (`bundle_id: evidence-20261118T171135Z-qwen3-4b`)
- **Reported Value**: `manifest.json -> tokenpilot_dirty_working_tree = true`
- **Observed Commit**: `748aa4e52a5636c7709765878bf0a7ef8d818fd9`
- **Root Cause Analysis**:
  `get_git_metadata()` in `src/tokenpilot/evidence.py` executed `git status --porcelain` without `-uno`. When the benchmark command executed, it wrote the output report (`benchmarks/stage7_5_verified_repair_report.json`) and created the export directory (`benchmarks/evidence/stage7_5_verified_repair_run/`) inside the repository tree *before* capturing git status. Because untracked files were present in `benchmarks/`, `is_dirty` evaluated to `True`.
- **Source Code Verification**:
  Every file in `src/`, `tests/`, and `benchmarks/protocols/` was 100% committed at `748aa4e52a5636c7709765878bf0a7ef8d818fd9`. Zero tracked source files were modified or unstaged.
- **Remediation in Stage 7.6**:
  `get_git_metadata()` was updated to invoke `git status --porcelain -uno` so that untracked benchmark outputs do not trigger false positive dirty working tree warnings. The Stage 7.6 evidence bundle records `tokenpilot_dirty_working_tree = false`.

---

## Erratum E-20261119-02: Stage 7.5 Protocol vs Evidence Creation Timestamp Inversion

- **Affected Files**:
  - `benchmarks/protocols/stage7_5_verified_repair.json` (`created_at: 2026-11-19T02:00:00Z`)
  - `benchmarks/evidence/stage7_5_verified_repair_run/manifest.json` (`created_at: 2026-11-18T17:11:35.118581+00:00`)
- **Reported Anomaly**: The protocol creation timestamp appeared approximately 9 hours later than the evidence generation timestamp.
- **Root Cause Analysis**:
  The developer workstation was operating in Korea Standard Time (`Asia/Seoul`, `UTC+09:00`). At the local wall-clock time of 02:00 AM on November 19, the protocol builder hardcoded `"2026-11-19T02:00:00Z"` with a literal `Z` (UTC) indicator rather than converting 02:00 KST to UTC (`2026-11-18T17:00:00Z`) or retaining the timezone offset (`+09:00`). Meanwhile, `manifest.json` captured true UTC via `datetime.now(UTC)` (`2026-11-18T17:11:35Z`).
- **Remediation in Stage 7.6**:
  Protocol creation timestamps are now strictly anchored to verified UTC ISO 8601 timestamps (`current_utc_iso()`). The Stage 7.6 protocol explicitly records `2026-11-18T17:35:00Z`, strictly preceding evidence bundle creation at `2026-11-18T17:43:05Z`.

---

## Erratum E-20261119-03: Tool-Call Origin Conflation (Native Ollama vs Text Envelope)

- **Affected Bundle**: `benchmarks/evidence/stage7_5_verified_repair_run/`
- **Reported Ambiguity**: The narrative report claimed "native tool calls", but turn diagnostics in `runs.jsonl` only recorded `has_tool_call: true` and `tool_names: ["apply_patch"]`, without distinguishing between native Ollama `message.tool_calls` and fallback `<tool_call>` text envelopes.
- **Root Cause Analysis**:
  `_extract_tool_calls()` parsed both native and envelope calls into identical dictionaries without tagging the channel of origin.
- **Remediation in Stage 7.6**:
  `_extract_tool_calls()` now accepts `include_origin=True` and tags each call with `"origin": "native_ollama"` or `"origin": "text_envelope"`. `TurnDiagnostic` records `tool_call_origins: tuple[str, ...]`, and `CodingAgentRun` records `native_tool_calls` and `envelope_tool_calls`. In Stage 7.6, empirical measurement confirms that 100% of tool calls across all three arms were emitted natively via Ollama (`native_tool_calls: 3, envelope_tool_calls: 0`).

---

## Erratum E-20261119-04: Cost-per-Success Metric Definition Divergence

- **Affected Files**:
  - `benchmarks/evidence/stage7_5_verified_repair_run/summary.json` (`cost_per_successful_task_usd: 0.054828`)
  - `docs/research/stage7_5_tool_dispatch_report.md` (`Net Cost / Success: $0.054849`)
- **Reported Discrepancy**: A $0.000021 difference between the summary JSON and the narrative report.
- **Root Cause Analysis**:
  `summary.json` calculated **execution-only** cost per success (`estimated_local_compute_usd / tasks_passed` = `$0.054828`). The narrative report calculated **fully loaded** cost per success by adding `$0.000021` optimization materialization overhead (`$0.054828 + $0.000021 = $0.054849`). Both calculations are mathematically correct, but their differing definitions were not explicitly distinguished in `summary.json`.
- **Remediation in Stage 7.6**:
  `summary.json` now explicitly reports three distinct cost fields for every condition:
  1. `cost_per_successful_task_usd`: Execution-only compute cost per success (preserving historical schema compatibility).
  2. `execution_only_cost_per_successful_task_usd`: Pure agent inference compute cost per success.
  3. `fully_loaded_cost_per_successful_task_usd`: Agent inference compute cost plus total optimization and materialization overhead per success.
