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

---

## Erratum E-20261119-05: False Source-Code Diagnosis for `rsa-assert-int-bool` in Stage 8B.1 Report

- **Affected Document**: `docs/research/stage8b1_structured_editing_report.md` (Sections 1, 4.1, 6)
- **Reported Anomaly**:
  The Stage 8B.1 research report claimed that `assert_int()` is defined in `rsa/common.py` and that `qwen3:4b` wrongly opened `rsa/core.py` due to a "symbol indirection / tracing deficit".
- **Source Verification & Ground Truth**:
  Direct inspection of the pinned repository snapshot (`benchmarks/repos/python_rsa/`) confirms:
  - `benchmarks/repos/python_rsa/rsa/core.py:24` directly defines:
    ```python
    def assert_int(var: int, name: str) -> None:
        if isinstance(var, int):
            return
        raise TypeError("{} should be an integer, not {}".format(name, var.__class__))
    ```
  - `benchmarks/repos/python_rsa/rsa/common.py` does **not** define `assert_int`.
  - The trusted benchmark regression test `benchmarks/repos/python_rsa/tests/test_integers.py:26` explicitly calls `rsa.core.assert_int(True, "test_param")`.
  - Therefore, the model's localization of `rsa/core.py` was **100% correct**.
- **Actual Failure Root Cause**:
  The failure of `qwen3:4b` on `rsa-assert-int-bool` under `structured_editing` was caused by:
  1. Inability of the small 4B model to accurately copy the 64-character lowercase hexadecimal `expected_file_sha256` digest returned by `read_file`.
  2. Hallucination of line numbers (targeting lines 12–15 instead of lines 24–28).
  The executor correctly failed closed on the digest mismatch, but the narrative report misattributed the failure to incorrect file selection.
- **Remediation in Stage 8B.2**:
  - Automated task provenance verification (`validate_task_target_provenance()`) added to `src/tokenpilot/benchmark/tasks.py` verifying that every task's declared `target_file` defines the tested symbol in the pinned repo snapshot.
  - Development of `replace_lines_v2` with session-scoped, easy-to-copy `file_ref` tokens to eliminate 64-character hash copying failures for small models.

---

## Erratum E-20261119-06: Stage 8B.1 Prompt and Tool Schema Asymmetry in Control Arm (`legacy_editing`)

- **Affected Protocol**: `benchmarks/protocols/stage8b1_structured_editing.json` (`hash: f133b27e048f49a53e2f1cf278779bd04766ffb0605b0dbd3c43d546916f4b0b`)
- **Reported Anomaly**:
  In Stage 8B.1, protocol-level `system_prompt` was configured to `STAGE8B1_STRUCTURED_SYSTEM_PROMPT` (which instructed the agent to call `replace_lines`). When `BenchmarkRunner._run_ablation_benchmark` executed `legacy_editing`, it passed this structured prompt to the agent. However, `legacy_editing` only exposed `apply_patch` in its tool schema.
- **Root Cause Analysis**:
  `ExperimentProtocol` used a single top-level `system_prompt` field in `canonical_prompts` that overrode condition-specific defaults in `OllamaTargetAgent`. The control arm was instructed to invoke a tool (`replace_lines`) that did not exist in its advertised tools payload, violating experimental control integrity.
- **Remediation in Stage 8B.2**:
  - Implemented immutable per-arm prompt definitions (`arm_prompts` in `canonical_prompts`) binding each condition to its own matching system prompt, user prompt, and advertised tool schema.
  - Implemented preflight validation in `validate_prompt_integrity` and `OllamaTargetAgent.run_task` that strictly rejects any arm whose prompt references a tool absent from its advertised tool schema (`ProtocolToolPromptMismatchError`).

---

## Erratum E-20261119-07: Stage 8B.2 Diagnostic Inconsistency (`tests_failed` on Unmodified Workspace) & Split Metadata

- **Affected Evidence Run**: `benchmarks/evidence/stage8b2_small_model_reliability_run/` (`bundle_id: evidence-20261119T114004Z-qwen3-4b`, attempt `run-structured_v2_editing-rsa-assert-int-bool-1`)
- **Reported Diagnostic Discrepancy**:
  In `runs.jsonl`:
  - `failure_reason = "tests_failed"`
  - `execution_phase = "PATCH_REJECTED"`
  - `patch_applied_count = 0`
  - `modified_files = []`
  - Agent `run_tests` invocations: `0`
- **Root Cause Analysis (Failure Reason)**:
  During attempt `run-structured_v2_editing-rsa-assert-int-bool-1`, the agent called `replace_lines_v2` with an out-of-bounds line range, which was rejected by the executor (`failure_category="INVALID_LINE_RANGE"`). The turn loop terminated when the agent exhausted its turn budget without applying an edit. The post-run grading harness then ran the independent test command `test_command` against the workspace. Because the workspace was completely unmodified (`modified_files = []`), the pre-existing repository bug caused the independent test suite to exit non-zero. Because `failure_reason` was `None`, line 2601 of `src/tokenpilot/ollama_agent.py` defaulted to `"tests_failed"`. This conflated an edit rejection (`edit_rejected` on an unpatched repo) with an independent test failure on a submitted repair (`tests_failed`).
- **Root Cause Analysis (Split Metadata)**:
  In `manifest.json`, `splits.holdout_unsealed_reason` was recorded as `"single_task_run: train, validation, and holdout cannot be scientifically isolated on a single task"` despite evaluating two tasks (`rsa-assert-int-bool` and `rsa-int2bytes-fill-size`). In `runner.py:975`, the condition `elif len(protocol_holdout_ids) <= 1:` triggered because both tasks were configured on the `training` split (`len(protocol_holdout_ids) == 0`). The code unconditionally assigned the `single_task_run` message whenever holdout task count was $\le 1$, misattributing a training-only multi-task run to a single-task run.
- **Remediation in Stage 9A**:
  1. **Refined Failure Taxonomy in `OllamaTargetAgent`**:
     - `edit_rejected`: Agent attempted an edit (`apply_patch`, `replace_lines`, `replace_lines_v2`), but the edit was rejected and no valid patch was applied (`len(modified_files) == 0`).
     - `agent_tests_failed`: Agent called `run_tests` during turn execution, but tests failed and no valid fix was completed before termination (`len(modified_files) == 0`).
     - `turn_limit_reached`: Agent exhausted the turn budget without applying a fix or concluding (`len(modified_files) == 0`).
     - `no_repair_submitted`: Agent concluded without attempting an edit or running tests (`len(modified_files) == 0`).
     - `tests_failed`: Independent test suite failed on a modified workspace (`len(modified_files) > 0`).
  2. **Accurate Split Isolation Reasons in `BenchmarkRunner`**:
     - `no_holdout_tasks_evaluated`: Run evaluated training/development tasks only (`len(protocol_holdout_ids) == 0`).
     - `single_task_run`: Exactly one task was evaluated across all splits (`len(protocol.tasks) <= 1`).
     - `incomplete_holdout_split`: Holdout split contains fewer than 2 tasks (`len(protocol_holdout_ids) == 1`).

---

## Erratum E-20261120-08: Stage 9A.1 False Model Comparison & Cross-Model Optimization Misattribution

- **Affected Documents**:
  - `docs/research/stage9a1_stronger_model_baseline.md` (Sections 1, 5, and Executive Summary)
  - `docs/research/stage9a_stronger_coding_model.md`
- **Reported Anomalies**:
  1. **False Historical Baseline Success Claim**: The Stage 9A.1 research report asserted that `qwen3:4b` achieved 0/2 repairs in Stage 8B.2 and claimed that `qwen2.5-coder:7b` delivered a +50.0 percentage point repair success rate improvement. However, in Stage 8B.2, `qwen3:4b` under the `legacy_editing` control arm achieved **1/2 repairs (50.0%)**:
     - `rsa-assert-int-bool`: Passed (turns: 3, tokens: 4,460, wall-clock: 21.05s, compute: $0.011696)
     - `rsa-int2bytes-fill-size`: Failed (turns: 6, tokens: 21,763, wall-clock: 107.47s, compute: $0.059705)
     - Total `legacy_editing` compute: 26,223 tokens, 128.52s, $0.071401 ($0.071401 per successful repair).
     In Stage 9A.1, `qwen2.5-coder:7b` under `baseline` also achieved **1/2 repairs (50.0%)**:
     - `rsa-assert-int-bool`: Passed (turns: 3, tokens: 2,872, wall-clock: 2.15s, compute: $0.001192)
     - `rsa-int2bytes-fill-size`: Failed (turns: 3, tokens: 3,733, wall-clock: 2.31s, compute: $0.001284)
     - Total `baseline` compute: 6,605 tokens, 4.46s, $0.002476 ($0.002476 per successful repair).
     The true baseline repair success rate between the two models on the training benchmark tasks is **identical (50.0%)**.
  2. **Cross-Model Optimization Misattribution**: The report juxtaposed the token reduction (-82.7%) and wall-clock reduction (-98.5%) as potential efficiency gains. These differences stem entirely from model weights, architectural tool-calling behavior, and hardware acceleration on Apple Silicon Metal GPU, not TokenPilot optimization.
  3. **Tool-Call Provenance Attribution Conflation**: Unadorned JSON objects emitted inside `message.content` were classified as `"native_ollama"`. Ollama's native tool-calling protocol delivers structured calls in `message.tool_calls`. Classifying raw JSON in `content` as native tool calls masked whether the local engine invoked the OpenAI-compatible function-calling protocol or parsed raw JSON text from the model's textual output stream.
- **Formal Scientific Disclaimers**:
  - TokenPilot explicitly disclaims any claim of a 50-percentage-point repair success improvement between Stage 8B.2 and Stage 9A.1.
  - TokenPilot explicitly disclaims attribution of cross-model token, latency, or compute-cost differences to TokenPilot harness optimizations. Causal claims require controlled ablation across experimental arms on the same model and hardware.
- **Remediation in Stage 9B**:
  1. Ledger erratum recorded in `errata_historical_evidence.md`.
  2. Implementation of a strict three-tier tool-call provenance tracking schema across `ollama_agent.py`, `evidence.py`, and `runner.py`:
     - `native_ollama`: Parsed strictly from `message.tool_calls`.
     - `content_json`: Valid unadorned JSON dictionary in `message.content`.
     - `text_envelope`: Delimited `<tool_call>` tags or ```tool_call code blocks.
  3. Execution of a controlled 5-arm within-model navigation pilot (`baseline`, `passive_static`, `active_static`, `prompt_control`, `search_first_control`) on `qwen2.5-coder:7b` to establish valid causal attribution.

---

## Erratum E-20261120-09: Stage 9B Scope Qualification & Overgeneralization Boundary Note

- **Affected Document**: `docs/research/stage9b_navigation_cost_pilot.md` (Sections 1, 5, 8)
- **Reported Overgeneralization & Epistemological Boundaries**:
  1. **Exploratory Sample Size ($N=2$ Tasks per Arm)**: The Stage 9B five-arm evaluation evaluated 2 tasks across 5 conditions (10 attempts total). As recorded in `summary.json` (`significance_note: insufficient sample size (N < 30) for statistical hypothesis testing`), $N=2$ is an exploratory sample size. Claims stating that static navigation indexing is "fundamentally flawed" or "dead as a cost reduction technique" are overgeneralized. The result is strictly a negative exploratory finding for the specific static catalog implementation tested under this model and task configuration.
  2. **Development / Training Split Boundary**: Both evaluated tasks (`rsa-assert-int-bool` and `rsa-int2bytes-fill-size`) belong to the `training` split. Sealed holdout tasks were not evaluated; therefore, these findings reflect exposed development debugging, not generalized benchmark evaluation.
  3. **Execution Order & Hardware Warm-up Confounding**: Conditions ran in fixed order (`baseline` $\to$ `passive_static` $\to$ `active_static` $\to$ `prompt_control` $\to$ `search_first_control`) rather than a fully counterbalanced Latin square design. In `baseline`, Task 0 took 6.06 seconds during initial Apple Silicon Metal GPU JIT kernel compilation and model weight warmup. In `passive_static`, Task 0 ran in 3.63 seconds under already warmed-up runtime conditions. Because `CATALOG.md` was accessed 0 times in `passive_static` and token consumption was 100.0% identical (6,605 tokens), the compute cost difference ($0.003903 baseline vs. $0.002537 passive static) was an artifact of hardware warmup, NOT a TokenPilot optimization benefit.
  4. **Policy-Specific Search Traps**: The catastrophic search failure of `search_first_control` (0/2 passed) applies specifically to the exact wording of `STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE` interacting with `qwen2.5-coder:7b`, not to all search-first policies or all coding agents.
- **Scientific Re-alignment**:
  - Stage 9B is formally categorized as a **negative exploratory result** for the specific static catalog treatments tested.
  - Future optimization research in Stage 10 will investigate adaptive, triggered recovery mechanisms rather than assuming static catalogs are universally invalid or that searching cannot be made bounded and effective.

---

## Erratum E-20261120-10: Stage 10B Dirty Working Tree Provenance & Holdout Split Mixing

- **Affected Artifacts**:
  - `benchmarks/evidence/stage10b_development_run/manifest.json` (`tokenpilot_dirty_working_tree = true`, `tokenpilot_git_commit = "46080e588738fb43d43b03b8a7cad274f84405e4"`)
  - `benchmarks/protocols/stage10b_holdout_evaluation.json` (`protocol_id: protocol-stage10b-holdout-evaluation-rsa-byte-size-negative-tinydb-storage-readonly-write-rep1`)
  - `docs/research/stage10b_generalization_readiness.md`
- **Reported Anomalies**:
  1. **Uncommitted Working Tree at Execution Time**:
     The Stage 10B live development benchmark (16 runs) was executed from a working tree containing uncommitted implementation changes (conservative token bounds, clean candidate omission, refined search loop triggers, cheap symbol lookup arm, runner gate overhead tracking, and the new 4-task development protocol). Because these code edits were committed post-run in commit `acd1fb2`, the evidence manifest recorded commit `46080e5` (the Stage 10A HEAD commit) with `tokenpilot_dirty_working_tree = true`. Because the exact working tree diff was not independently snapshotted at execution time, Stage 10B cannot be claimed as strictly commit-reproducible from `46080e5`.
  2. **Holdout Protocol Split Mixing**:
     The frozen protocol `benchmarks/protocols/stage10b_holdout_evaluation.json` was titled "holdout evaluation", but its constituent task specifications belong to two distinct splits:
     - `rsa-byte-size-negative`: formally assigned to the `validation` split in `src/tokenpilot/benchmark/tasks.py`.
     - `tinydb-storage-readonly-write`: formally assigned to the `holdout` split in `src/tokenpilot/benchmark/tasks.py`.
     Labeling the entire protocol as a "sealed holdout evaluation" was a split-naming inconsistency.
  3. **Development Scope Boundary**:
     While Stage 10B demonstrated a -20.4% reduction in fully loaded cost per successful repair ($0.012260 vs $0.015407) across its 4 development tasks, total execution cost increased by +59.1% ($0.024519 vs $0.015407) and total tokens increased by +2.74% (39,926 vs 38,861) due to Baseline failing early and unproductively on `rsa-int2bytes-fill-size` (giving up at Turn 2). In accordance with TokenPilot evidence schemas, net economic savings are negative (-$0.009112) and `comparison_eligible = false`. The development pilot is promising but does not constitute validated commercial generalization.
- **Formal Scientific Policy**:
  - In accordance with ledger immutability rules, historical frozen evidence in `stage10b_development_run/` is preserved unchanged.
  - Stage 10B is formally designated as an exploratory development pilot, not an independent generalization benchmark.
  - In accordance with pre-registration integrity commitments, `stage10b_holdout_evaluation.json` was **never executed** during Stage 10B. It is classified as an exploratory mixed protocol.
- **Remediation in Stage 10C**:
  1. **Fail-Closed Clean Git Tree Enforcement**:
     An explicit execution gate (`--require-clean-tree`) was introduced into `src/tokenpilot/cli.py`. Benchmark runs evaluating holdout tasks or designated scientific presets automatically fail closed before model inference if `git status --porcelain -uno` detects uncommitted modifications.
  2. **Explicit Operator Authorization Gate**:
     Holdout evaluation requires an explicit, separate CLI flag (`--authorize-holdout-evaluation`). Without this flag, the runner halts with a `PermissionError`.
  3. **Dry-Run Preflight Command**:
     Implemented `tokenpilot benchmark --preflight-only` to verify protocol hashes, ground-truth test SHA-256 digests, prompt schemas, tool schemas, Ollama model digests, and git tree cleanliness without triggering any LLM inference, paid API billing, or workspace mutations.
  4. **Holdout Split Purity & Prospective Planning**:
     A comprehensive holdout isolation audit and formal prospective benchmark specification were authored in `docs/research/stage10c_independent_evaluation_readiness.md`.

## Erratum E-20261125-11 for Stage 10D exposure and Stage 10B compute accounting

The Stage 10D description of `tinydb-queries-matches-flags` as unexposed conflicts with four Stage 10B development attempts. The current task registry records the exposure and rejects holdout classification. Both archived protocols can still be inspected as historical records. [Stage 10B runs](../../benchmarks/evidence/stage10b_development_run/runs.jsonl)

The Stage 10B evidence marks gate runtime as included in treatment wall time. The previous verifier counted that time a second time when recomputing the net compute delta. The revised verifier uses raw gate telemetry for the adjustment. At the configured rate, Stage 10B still spent about $0.00911 more compute on the adaptive arm and achieved two successful repairs versus one for baseline. [Stage 10B summary](../../benchmarks/evidence/stage10b_development_run/summary.json)
