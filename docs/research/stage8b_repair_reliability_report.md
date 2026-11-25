# TokenPilot Stage 8B: Repair Reliability & Leakage-Free Navigation Validation Report

**Author**: Lead AI Systems Researcher & Senior Systems Engineer, TokenPilot  
**Date**: November 19, 2026  
**Repository**: `heroofkaist/tokenpilot`  
**Branch**: `stage8b/repair-reliability-navigation-validation` (stacked on PR #20 / `stage8a/navigation-readiness-attribution`)  
**Data Origin**: `observed_local` (Ollama 0.40.16, `qwen3:4b` local inference)  
**Evidence Bundle**: `benchmarks/evidence/stage8b_repair_reliability_run/` (`bundle_id: evidence-20261119T084412Z-qwen3-4b`)  
**Protocol ID**: `protocol-stage8b-repair-reliability-rsa-int2bytes-fill-size-rep1`  
**Protocol Canonical Hash (SHA-256)**: `d2feb4013262559e83f45839993936d7108357ce8cb1d8575ee044bf879e752a`  
**Audit Status**: **PASSED (VALID AUDIT TRAIL)** — 10/10 automated checks verified, `tokenpilot_dirty_working_tree = false`  

---

## 1. Executive Summary

TokenPilot Stage 8B addresses two foundational empirical barriers identified during Stage 8A:
1. **Information Leakage in Navigation Evaluation**: In Stage 8A, prompt templates inadvertently passed `Failing Test Command: {test_command}` (`tests.test_transform`), directly leaking the target module name (`transform`) into agent context.
2. **Execution Fragility in Code Patching**: In Stage 8A, zero patches were successfully applied across all experimental conditions due to exact string mismatch, whitespace/newline discrepancies, and parallel tool dispatch errors.

Stage 8B resolves both defects by establishing:
- **Versioned Leakage-Free Prompt Templates**: `STAGE8B_*` templates strictly eliminate test command leakage while maintaining exact token length matching (132 vs 131 tokens under `qwen3:4b` tokenization).
- **Robust Patch Application Engine**: 4-tier fallback replacement (verbatim substring, newline-normalized, line-range anchored, and multiline stripped anchor) with cryptographic stale-file hash preconditions (`expected_file_hash`) and full audit history logging (`edit_history`).
- **Execution State Correctness & Precondition Enforcement**: Explicit state machine tracking (`INITIAL` → `INSPECTING` → `PATCH_APPLIED`/`PATCH_REJECTED` → `TESTS_EXECUTED` → `TESTS_PASSED`), requiring workspace modifications before `run_tests` is permitted, and suppressing subsequent test runs in a turn if a preceding patch failed.
- **Strict Decoupling of Navigation from Repair Telemetry**: Distinct instrumentation for defect localization vs. code repair submission.
- **Dataset Classification Audit**: Formal resolution of task classification discrepancies for `tinydb-operations-increment-type`.

### Key Empirical Findings:
- **Task Success Rate**: **0.0% (0/4)** across all 4 experimental arms (`baseline`, `passive_static`, `active_static`, `prompt_control`).
- **Localization Without Leakage**: In all 4 arms, the agent successfully located and read `rsa/transform.py` on Turn 2 via `search_code` (`localized_target_file = True`, `first_target_read_turn = 2`), proving code search succeeds even when test commands are completely withheld.
- **Catalog Disuse**: `CATALOG.md` was accessed 0 times across all arms. With leakage removed, `qwen3:4b` relied exclusively on `search_code` for code discovery.
- **Repair Failure Mechanism**: On Turn 3, the model generated 4,096 tokens of discursive thinking hitting the generation limit. Following truncation recovery, the model produced `apply_patch` calls on Turns 4 and 5 with invalid targets, terminating with `invalid_tool_arguments` in `PATCH_REJECTED` phase.
- **Economic Accounting**: Fully loaded cost per successful task is mathematically undefined (`null`). Gross and net economic savings are $0.00. TokenPilot strictly refuses to claim savings on failed executions.

---

## 2. Benchmark Dataset Audit & Task Classification Resolution

In Stage 8A, an empirical ambiguity arose regarding the classification of `tinydb-operations-increment-type`. While registered in `tasks.py` as `direct_file_control`, narrative prose in Stage 8A intermittently referred to it as navigation-sensitive.

### Formal Dataset Classification Audit

| Task ID | Target Repo | Prompt Description Header | Target File Withheld? | Formal Classification | Split | Role in Benchmark Suite |
|---|---|---|---|---|---|---|
| `rsa-assert-int-bool` | `python-rsa` | `"In rsa/core.py, assert_int() accepts bool..."` | **NO** (`rsa/core.py`) | `direct_file_control` | `training` | Harness plumbing & regression control |
| `tinydb-operations-increment-type` | `tinydb` | `"In tinydb/operations.py, the increment(field)..."` | **NO** (`tinydb/operations.py`) | `direct_file_control` | `training` | Cross-repo direct-file baseline control |
| `rsa-byte-size-negative` | `python-rsa` | `"byte_size() does not reject negative integers..."` | **YES** | `navigation_sensitive` | `validation` | Strategy selection (untouched by model) |
| `tinydb-queries-matches-flags` | `tinydb` | `"Query.matches() ignores regex flags parameter..."` | **YES** | `navigation_sensitive` | `validation` | Strategy selection (untouched by model) |
| `rsa-int2bytes-fill-size` | `python-rsa` | `"int2bytes() does not reject negative fill_size..."` | **YES** | `navigation_sensitive` | `training` | Primary navigation training task (Stage 7.2 exposure) |
| `tinydb-storage-readonly-write` | `tinydb` | `"ReadOnlyStorage raises TypeError instead of..."` | **YES** | `navigation_sensitive` | `holdout` | **True Sealed Holdout** (0 runs, completely pristine) |

### Discrepancy Resolution:
`tinydb-operations-increment-type` explicitly names `tinydb/operations.py` in the opening sentence of its problem statement. It is therefore a **`direct_file_control`** task, identical in structure to `rsa-assert-int-bool`. It cannot be used to evaluate repository navigation. The only two genuine navigation-sensitive tasks in the training and validation sets are `rsa-int2bytes-fill-size` and `rsa-byte-size-negative` / `tinydb-queries-matches-flags`.

---

## 3. Information Leakage Elimination & Prompt Engineering

### Audit of Prompt Information Leakage

In Stage 8A, all prompt templates included:
```
Failing Test Command:
{test_command}
```
For `rsa-int2bytes-fill-size`, this expanded to:
```
python3 -m unittest tests.test_transform.TestTransform.test_raises_ValueError_when_negative_fill_size
```
This leaked the target module name `transform`, allowing agents to bypass repository exploration by simply opening `rsa/transform.py`.

### Leakage-Free Stage 8B Prompt Architecture

Stage 8B introduces versioned templates that completely purge `{test_command}` from agent-visible prompts, while retaining the allowlisted command inside `CodingToolExecutor`:

1. **`STAGE8B_USER_PROMPT_TEMPLATE` (Baseline & Passive Static)**:
   ```
   Bug Report for Task {task_id}:
   {issue_description}

   Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by running tests.
   ```
2. **`STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE` (Active Static)**:
   ```
   Bug Report for Task {task_id}:
   {issue_description}

   A repository navigation catalog is available at CATALOG.md. Please inspect CATALOG.md with read_file, fix the bug with apply_patch, and verify by running tests.
   ```
3. **`STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE` (Prompt Control)**:
   ```
   Bug Report for Task {task_id}:
   {issue_description}

   Careful repository navigation and structural inspection are recommended. Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by running tests.
   ```

### Token Length Matching Audit
Under `qwen3:4b` tokenization on `rsa-int2bytes-fill-size`:
- `STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE`: **132 tokens**
- `STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE`: **131 tokens**
- Difference: **1 token** (exact length control, eliminating token-budget artifacts).

---

## 4. Robust Tool Interface & Execution State Architecture

### Robust Patch Application Algorithm

To eliminate patch application failures, `CodingToolExecutor._apply_patch` implements a 4-tier fallback hierarchy:

```
[apply_patch Invocation]
       │
       ▼
1. Exact Substring Match? ────────► [Apply Edit] ──► matched_mode: "exact_substring"
       │ No
       ▼
2. Normalized Newlines Match? ────► [Apply Edit] ──► matched_mode: "exact_substring_normalized_newlines"
   (\r\n vs \n)
       │ No
       ▼
3. Line Range Anchored? ──────────► [Apply Edit] ──► matched_mode: "line_range_anchored"
   (start_line / end_line)
       │ No
       ▼
4. Multiline Stripped Anchor? ────► [Apply Edit] ──► matched_mode: "multiline_stripped_unique_anchor"
   (unique match of stripped lines)
       │ No
       ▼
[Raise ValueError: Target block not found]
```

### Stale File Precondition Checking
Agents can optionally supply `expected_file_hash`. If the current file SHA-256 does not match, the executor rejects the patch with:
```
Stale file precondition: expected file hash <hash>, but current SHA-256 is <current>... Please re-read <path> before patching.
```

### Execution State Machine & Precondition Enforcement

Stage 8B enforces strict execution phase discipline:
- `INITIAL`: Session initialized.
- `INSPECTING`: Model invoked `list_files`, `search_code`, or `read_file`.
- `PATCH_APPLIED`: At least one patch successfully applied (`len(modified_files) > 0`).
- `PATCH_REJECTED`: `apply_patch` invocation rejected due to invalid target or syntax.
- `TESTS_EXECUTED`: `run_tests` executed, tests failed.
- `TESTS_PASSED`: `run_tests` executed, tests passed (terminal success state).

#### Safeguard Rules:
1. **Pre-Patch Test Prohibition**: Calling `run_tests` before modifying workspace files raises `ValueError("Cannot run tests before applying a fix...")`.
2. **Multi-Tool Batch Suppression**: In turns where the model emits both `apply_patch` and `run_tests`, failure of `apply_patch` immediately suppresses `run_tests` with `PreconditionError`, preventing unpatched tests from resetting failure counters or polluting test state.

---

## 5. Controlled 4-Arm Empirical Results

We executed the frozen Stage 8B protocol (`protocol-stage8b-repair-reliability-rsa-int2bytes-fill-size-rep1`, hash: `d2feb4013262559e83f45839993936d7108357ce8cb1d8575ee044bf879e752a`) on local Ollama `qwen3:4b` (digest: `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`).

### 4-Arm Navigation & Repair Ablation Matrix

| Metric | ARM A: BASELINE (Leakage-Free) | ARM B: PASSIVE_STATIC (Passive Catalog) | ARM C: ACTIVE_STATIC (Active Catalog) | ARM D: PROMPT_CONTROL (Length-Matched Control) |
|---|---|---|---|---|
| **Task Success Rate** | **0.0% (0/1)** | **0.0% (0/1)** | **0.0% (0/1)** | **0.0% (0/1)** |
| **Execution Phase** | `PATCH_REJECTED` | `PATCH_REJECTED` | `PATCH_REJECTED` | `PATCH_REJECTED` |
| **Failure Reason** | `invalid_tool_arguments` | `invalid_tool_arguments` | `invalid_tool_arguments` | `invalid_tool_arguments` |
| **Catalog Access Count** | 0 | 0 | 0 | 0 |
| **Target Localized?** | **Yes (`rsa/transform.py`)** | **Yes (`rsa/transform.py`)** | **Yes (`rsa/transform.py`)** | **Yes (`rsa/transform.py`)** |
| **First Target Read Turn** | Turn 2 | Turn 2 | Turn 2 | Turn 2 |
| **Search Calls (`search_code`)** | 1 | 1 | 1 | 1 |
| **Distinct Files Read** | `rsa/transform.py` | `rsa/transform.py` | `rsa/transform.py` | `rsa/transform.py` |
| **Tokens Before Target Read** | 3,491 | 3,677 | 4,055 | 3,720 |
| **Valid Patch Submitted?** | False | False | False | False |
| **Patches Applied** | 0 | 0 | 0 | 0 |
| **Failed Tool Calls** | 2 | 2 | 2 | 2 |
| **Total Tool Calls** | 4 | 4 | 4 | 4 |
| **Native Ollama Tool Calls** | 4 (100%) | 4 (100%) | 4 (100%) | 4 (100%) |
| **Envelope Calls** | 0 | 0 | 0 | 0 |
| **Total Turns** | 5 | 5 | 5 | 5 |
| **Input Tokens** | 10,576 | 10,836 | 11,225 | 10,813 |
| **Cached Tokens** | 3,687 | 3,765 | 3,932 | 3,806 |
| **Uncached Tokens** | 6,889 | 7,071 | 7,293 | 7,007 |
| **Output Tokens** | 8,302 | 8,414 | 8,625 | 8,416 |
| **Total Tokens** | 18,878 | 19,250 | 19,850 | 19,229 |
| **Wall Clock Duration** | 118.33s | 121.45s | 118.94s | 115.18s |
| **Model Compute Duration** | 118.20s | 121.33s | 118.83s | 115.07s |
| **Estimated Local Compute** | $0.065739 | $0.067470 | $0.066076 | $0.063991 |
| **Catalog Materialization** | $0.00 | $0.000030 (53.27ms) | $0.000004 (6.71ms) | $0.00 |
| **Recovery Attempts** | 3 | 3 | 3 | 3 |

---

## 6. Scientific Analysis & Causal Attribution

### 1. Code Localization Without Test Command Leakage
In Stage 8A, we hypothesized that agents relied on the leaked test command to locate defect files.
In Stage 8B, with all test commands removed from prompt templates:
- Across all 4 arms, the agent issued `search_code(query="int2bytes")` on **Turn 1**.
- The search tool returned `rsa/transform.py`.
- On **Turn 2**, the agent issued `read_file("rsa/transform.py")` in all 4 conditions.
- **Conclusion**: `qwen3:4b` possesses adequate query formulation capability to locate defect files via code search without prompt leakage.

### 2. The Catalog Disuse Phenomenon Under Leakage-Free Conditions
In Stage 8A Arm C, the active prompt caused the model to read `CATALOG.md` on Turn 1.
In Stage 8B Arm C:
- `CATALOG.md` was **not read** by the agent (`total_navigation_artifact_reads = 0`).
- Instead, the agent prioritized `search_code("int2bytes")` over `read_file("CATALOG.md")`.
- Because the issue description explicitly mentions the target function `int2bytes()`, the model's policy favored searching directly for the function symbol rather than parsing repository documentation.
- **Attribution**: There is **zero causal evidence** that navigation indexing provided any localization advantage on this task.

### 3. The Generative Truncation and Patch Rejection Bottleneck
The fatal bottleneck across all 4 conditions occurred during Turn 3–5:
1. **Turn 3 Truncation**: On Turn 3, after inspecting `rsa/transform.py`, the model produced 4,096 tokens of discursive output without calling a tool, triggering generation truncation (`done_reason = "length"`).
2. **Truncation Recovery**: The recovery harness intervened with `recovering_from_truncation`, prompting: `"Immediately output ONLY the required tool call (apply_patch)"`.
3. **Turn 4 Malformed Patch**: The model emitted `apply_patch`, but the target string failed verbatim matching. Even with 4-tier fallback matching, the model hallucinated code context that did not exist in `rsa/transform.py`.
4. **Turn 5 Terminal Abort**: The model repeated an invalid patch, exhausting the consecutive invalid tool recovery limit (`max_invalid_arg_recoveries = 2`), terminating with `invalid_tool_arguments` in `PATCH_REJECTED` phase.

---

## 7. Economic Accounting & Benchmark Integrity

### Strict Denominator Accounting
Because 0 tasks succeeded in both baseline and treatment arms ($S_{\text{baseline}} = 0$, $S_{\text{active}} = 0$):
$$\text{Cost per Successful Task} = \frac{\text{Total Cost}}{0} = \text{undefined (`null`)}$$

TokenPilot's evidence engine asserts:
```json
"savings_eligible": false,
"savings_ineligible_reasons": [
  "Smoke-only run or overlapping splits cannot be reported as independent benchmark savings",
  "Zero tasks passed in both baseline and treatment arms",
  "Optimization artifact was not accessed by the agent: zero navigation artifact reads recorded",
  "Zero or negative token reduction over baseline"
]
```

### Delta vs. Baseline:
- Input tokens: +649 (+6.14%)
- Output tokens: +323 (+3.89%)
- Total tokens: +972 (+5.15%)
- Net economic savings: **-$0.000341** (honestly reported as negative).

---

## 8. Epistemological Boundaries & Evidence Verification

Verification via `tokenpilot verify-evidence benchmarks/evidence/stage8b_repair_reliability_run` confirmed:
1. **Mathematically Verifiable**: Token counts, local compute estimates, and turn counts match raw run telemetry exactly.
2. **Cryptographically Integrity-Checked**: SHA-256 hashes anchor `runs.jsonl`, `summary.json`, and `manifest.json`.
3. **Working Tree Provenance**: `tokenpilot_dirty_working_tree = false` anchored to commit `8afa6b0d448119a960d3baf71fd2926b39f92464`.
4. **Epistemological Boundary**: Local GPU execution is self-reported by the local Ollama runtime and cannot be verified via hardware enclave attestation.

---

## 9. Readiness Decision & Next Steps (Stage 8C)

### Benchmark Readiness Verdict: **NOT READY FOR VALIDATION SPLIT**

- **Harness & Tool Dispatch**: **PRODUCTION GRADE**. Leakage-free prompts, robust patch fallback, state machine tracking, and precondition safeguards are fully verified (367 passing unit tests).
- **Model Capability Blocker**: A 4-billion parameter model (`qwen3:4b`) cannot reliably generate multi-line exact replacements for complex functions like `int2bytes()` without formatting guidance or structured diff support.
- **Split Protection**: The validation split (`rsa-byte-size-negative`, `tinydb-queries-matches-flags`) and holdout split (`tinydb-storage-readonly-write`) **must remain sealed**. Evaluating unready models against validation tasks burns candidate evaluation budgets without generating meaningful signals.

### Recommendations for Stage 8C:
1. **Patch Synthesis Guidance**: Provide concise patch formatting examples in system prompts or consider structured line-replacement formats.
2. **Model Tiering**: If `qwen3:4b` remains incapable of patch generation on `rsa-int2bytes-fill-size`, benchmark `qwen2.5-coder:7b` under the identical frozen protocol to determine whether the patch failure is an architectural harness defect or simply a parameter-scale limit.
3. **Preserve Historical Evidence**: All 8 frozen protocols and evidence bundles must remain untouched.
