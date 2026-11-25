# TokenPilot Stage 10C Research Report
## Independent Holdout Readiness, Reproducibility & Commercial Decision Gate

**Date:** 2026-11-20  
**Repository:** `heroofkaist/tokenpilot` (Private)  
**Author:** Principal Research Scientist & Senior AI Systems Engineer  
**Stage:** Stage 10C (Branch: `stage10c/independent-evaluation-readiness`)  
**Base:** Stage 10B, PR #28 (`stage10b/generalization-readiness`)  
**Target Model:** Local `qwen2.5-coder:7b` (pinned digest: `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`)  
**Pre-Registered Development Protocol:** [stage10b_development_pilot.json](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/benchmarks/protocols/stage10b_development_pilot.json) (hash: `df1d846a02df9da05af02ea0d3722a87e00a18e93480fbc21be24dd349d1b586`)  
**Historical Exploratory Holdout Protocol:** [stage10b_holdout_evaluation.json](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/benchmarks/protocols/stage10b_holdout_evaluation.json) (hash: `5c119c040038d06595099c6727c32c8ff9560afc351e6c57171f329579b18522`)  
**Stage 10B Evidence Bundle:** [benchmarks/evidence/stage10b_development_run/](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/benchmarks/evidence/stage10b_development_run/) (Bundle ID: `evidence-20261120T060853Z-qwen2.5-coder-7b`)

---

## 1. Executive Summary & Decision Gate Summary

TokenPilot is an optimization layer for existing AI coding agents designed to reduce the fully loaded compute cost per independently successful software repair task without compromising task correctness or introducing unsafe modifications.

Stage 10C constitutes a formal **Scientific and Commercial Decision Gate** prior to any execution of sealed holdout benchmarks. In accordance with strict experimental integrity guidelines:
- **No live holdout inference was executed** in this stage.
- **Zero paid API requests** were made.
- **Zero model downloads** were performed.
- **Holdout task files were not inspected** to tune or modify the optimizer.

### Core Decision Gate Outcome:
1. **Decision on Commercial Generalization Claim: BLOCKED / NO-GO**
   - The current local benchmark task registry possesses only **one true holdout task** (`tinydb-storage-readonly-write`) and **one unexposed validation task** (`rsa-byte-size-negative`).
   - An evaluation of $N=2$ tasks across two conditions is an exploratory technical probe, **not an independent generalization benchmark**. Claiming commercial readiness or statistically validated cost savings from $N=2$ would violate basic scientific standards.
2. **Decision on Engineering Readiness for One-Shot Exploratory Holdout Probe: GO (Pending Operator Authorization)**
   - All mandatory engineering prerequisites are complete:
     - Strict byte-level conservative token bounding with clean candidate omission.
     - Search loop precision distinguishing exploration from failure.
     - Benchmark metadata isolation with full multi-package discovery.
     - Fail-closed execution gate enforcing a clean git working tree.
     - Explicit CLI flag requirement (`--authorize-holdout-evaluation`).
     - Fully automated offline preflight check (`--preflight-only`).

---

## 2. Stage 10B Raw Evidence Verification & Economic Interpretation

Stage 10B empirical evidence ([benchmarks/evidence/stage10b_development_run/summary.json](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/benchmarks/evidence/stage10b_development_run/summary.json)) was independently verified across all 16 recorded runs:

### A. Verified Development Metrics (16 Runs, 4 Tasks $\times$ 4 Arms):

| Condition Arm | Strategy | Tasks Passed / Attempted | Success Rate | Total Tokens | Wall Clock | Compute Cost (USD) | Fully Loaded Cost / Success | Target Localization Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (Baseline)** | Gate Disabled | 1 / 4 | 25.0% | 38,861 | 27.73s | $0.015407 | **$0.015407** | 50.0% (2/4) |
| **Arm B (Minimal Hint)** | Nearby Package Files | 1 / 4 | 25.0% | 50,270 | 42.76s | $0.023758 | **$0.023758** | 75.0% (3/4) |
| **Arm C (Cheap Lookup)** | Literal Substring Matching | 1 / 4 | 25.0% | 54,541 | 54.92s | $0.030513 | **$0.030513** | 75.0% (3/4) |
| **Arm D (Adaptive Retrieval)** | Contextual AST Ranking | **2 / 4** | **50.0%** | 39,926 | 44.13s | $0.024519 | **$0.012260** | **100.0% (4/4)** |

### B. Honest Economic Disambiguation:
- **Cost per Successful Repair**: Decreased by **20.4%** under Adaptive Contextual Retrieval ($0.012260 vs $0.015407 for Baseline).
- **Total Compute Expenditure**: Increased by **59.1%** ($0.024519 vs $0.015407).
- **Total Token Consumption**: Increased by **2.74%** (39,926 vs 38,861 tokens).
- **Net Economic Savings**: In `summary.json`, `tokenpilot_delta_vs_baseline.net_economic_savings_usd` is **-$0.009112** (negative net savings), and `comparison_eligible = false`.
- **Root Cause of Divergence**: On `rsa-int2bytes-fill-size`, Baseline failed fast and unproductively, giving up at Turn 2 with only 1,826 tokens ($0.0005 compute) and producing 0 successes. Adaptive Retrieval actively diagnosed the defect, guided the agent to read `rsa/transform.py` on Turn 2, and achieved an independent test pass over 4 turns (5,716 tokens, $0.0022 compute).
- **Scientific Takeaway**: A failed agent that crashes early costs less in raw execution compute, but yields an infinite cost per success on that task. TokenPilot's value proposition is lowering the cost *per successful fix*. However, this development result is **promising but inconclusive**, and must not be described as proven generalized token or cost savings.

---

## 3. P0 Investigation: Dirty Working Tree Provenance & Erratum E-20261120-10

### A. Provenance Audit
In `benchmarks/evidence/stage10b_development_run/manifest.json`:
- `tokenpilot_dirty_working_tree = true`
- `tokenpilot_git_commit = "46080e588738fb43d43b03b8a7cad274f84405e4"` (Stage 10A HEAD commit)

### B. Uncommitted Working Tree Diff Analysis
At the moment the Stage 10B live pilot executed, the following modifications were present in the working tree uncommitted (later committed in `acd1fb2`):
1. **Modified Tracked Implementation Files**:
   - `src/tokenpilot/optimization/adaptive_navigation.py`: Conservative token estimator, clean item omission, search loop precision, cheap symbol lookup.
   - `src/tokenpilot/optimization/__init__.py`: Export sorting and symbols.
   - `src/tokenpilot/ollama_agent.py`: Gate initialization with multi-package full discovery.
   - `src/tokenpilot/benchmark/protocol.py`: Stage 10B development and holdout protocol factories.
   - `src/tokenpilot/benchmark/runner.py`: Gate CPU runtime overhead tracking.
   - `src/tokenpilot/cli.py`: Stage 10B preset registrations.
   - `src/tokenpilot/evidence.py`: Support for adaptive retrieval decisions.
   - `tests/test_adaptive_navigation_gate.py`: 8 new hardened unit tests.
2. **Untracked Protocol & Output Files**:
   - `benchmarks/protocols/stage10b_development_pilot.json`
   - `benchmarks/protocols/stage10b_holdout_evaluation.json`
   - `benchmarks/stage10b_development_report.json`
   - `benchmarks/evidence/stage10b_development_run/`
3. **Reproducibility Status**:
   Because the uncommitted diff was not snapshotted as a separate patch artifact prior to benchmark execution, Stage 10B is formally classified as **not strictly commit-reproducible from commit `46080e5`**.
4. **Historical Ledger Integrity**:
   In accordance with TokenPilot ledger policies, historical evidence is preserved unchanged without rewriting historical hashes. This finding has been permanently recorded in [docs/research/errata_historical_evidence.md](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/docs/research/errata_historical_evidence.md) under **Erratum E-20261120-10**.

---

## 4. P0 Audit: Holdout Split Integrity & Metadata Isolation

### A. Holdout Split Inconsistency
Direct inspection of [benchmarks/protocols/stage10b_holdout_evaluation.json](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/benchmarks/protocols/stage10b_holdout_evaluation.json) reveals:
```json
{
  "task_id": "rsa-byte-size-negative",
  "split": "validation",
  "repo_name": "python-rsa"
},
{
  "task_id": "tinydb-storage-readonly-write",
  "split": "holdout",
  "repo_name": "tinydb"
}
```
- **Finding**: The Stage 10B holdout protocol mixed a task from the `validation` split (`rsa-byte-size-negative`) with a task from the `holdout` split (`tinydb-storage-readonly-write`).
- **Policy**: TokenPilot explicitly disclaims that both tasks are sealed holdout tasks. `rsa-byte-size-negative` is a validation task. The protocol is an exploratory mixed probe.
- **Preservation**: The protocol was **NOT executed** in Stage 10B and remains unexecuted.

### B. Threat Model & Metadata Exposure Audit

| Potential Leakage Vector | Evaluated Mechanism | Threat Level | Empirical Audit Finding |
| :--- | :--- | :---: | :--- |
| **`AdaptiveNavigationGate` Inputs** | Passed via Python constructor | **ZERO** | Constructor strictly accepts `(workspace_root, strategy, task_description)`. Has zero access to `target_file`, `failing_test_name`, `test_command`, or reference fixes. |
| **Agent Prompt Injection** | System & user prompt templates | **ZERO** | Prompts are identical across arms. No target paths or test file hints are injected. |
| **Harness Telemetry** | `target_file` in `agent.run_task` | **ISOLATED** | Used strictly post-hoc in Python harness logic (`localized_target_file = True`, `first_target_read_turn = turn`) when the agent emits `read_file` or `apply_patch`. Never visible to the LLM. |
| **Workspace File System** | Temporary repository clones | **ISOLATED** | Benchmark test files exist in `tests/`, but `_get_candidate_source_files` strictly excludes `tests/` and `test_*.py` from suggestion pools. |
| **Protocol & Task Registry** | Checked-in JSON and Python code | **INFRASTRUCTURE ONLY** | Stored on developer filesystem; model inference runs via local Ollama HTTP API with zero access to TokenPilot codebase. |

---

## 5. Prospective Multi-Repository Evaluation Plan

To advance beyond exploratory pilots to a commercially valid generalization claim, TokenPilot establishes the following formal evaluation specification:

### A. Documented Task Selection Procedure
Tasks for independent generalization benchmarking must be selected under pre-registered criteria:
1. **Repository Diversity**: Minimum of 4 distinct open-source repositories spanning different architectural patterns (e.g. flat single-package, nested multi-package, re-exported facades, namespace packages).
2. **Category Balance (Target $N \ge 20$ Tasks)**:
   - **Category 1: Direct-File Repair (20%)**: Target file disclosed in prompt; validates zero gate invasiveness and zero false-positive penalty.
   - **Category 2: Multi-File Navigation (25%)**: Defect requires tracing caller/callee across module boundaries.
   - **Category 3: Re-exported Facades (15%)**: Public API re-exported in `__init__.py` while implementation lives in internal submodules.
   - **Category 4: Ambiguous Identifiers (15%)**: Function names repeated across multiple modules (e.g. `validate`, `load`, `dump`); tests AST context discrimination.
   - **Category 5: Misleading Search Results (15%)**: Keyword matches heavily dominated by comments or test files.
   - **Category 6: Recovery-Infeasible / Misleading Traps (10%)**: Complex algorithmic bugs where navigation is trivial, or deprecated fallback modules where retrieval could misguide.
3. **Contamination Exclusion**:
   - All 4 development tasks (`rsa-assert-int-bool`, `rsa-int2bytes-fill-size`, `tinydb-operations-increment-type`, `tinydb-queries-matches-flags`) are **permanently excluded** from holdout claims.

### B. Current Repository Status & Commercial Decision:
- **Current State**: Only `python-rsa` and `tinydb` are integrated into the local test harness, providing only 1 unexposed holdout task and 1 unexposed validation task.
- **Decision Gate**: **BLOCKED FOR COMMERCIAL GENERALIZATION CLAIMS**. TokenPilot refuses to fabricate synthetic tasks or claim that $N=2$ constitutes commercial proof.

---

## 6. Experimental Design for Bounded Holdout Probe

For the upcoming operator-authorized one-shot evaluation of the two unexposed tasks:

### A. Experimental Matrix (2 Tasks $\times$ 2 Primary Arms = 4 Runs)
- **Primary Conditions**:
  - Arm A: `baseline` (unassisted)
  - Arm B: `adaptive_contextual_retrieval` (AST-ranked recovery)
- **Secondary Control (Optional Ablation)**: `cheap_symbol_lookup`
- **Execution Order (Counterbalanced Latin Square)**:
  1. `rsa-byte-size-negative` $\times$ `baseline` (Rep 1)
  2. `tinydb-storage-readonly-write` $\times$ `adaptive_contextual_retrieval` (Rep 1)
  3. `tinydb-storage-readonly-write` $\times$ `baseline` (Rep 1)
  4. `rsa-byte-size-negative` $\times$ `adaptive_contextual_retrieval` (Rep 1)
- **Model**: Pinned `qwen2.5-coder:7b` (digest: `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`)
- **Budgets**: 8 turns per attempt, 180s turn timeout, max 1,800s wall clock, 150,000 tokens, $1.00 compute limit.

### B. Evaluation Metrics
- **Primary Metric**: Fully loaded compute cost per independently successful repair ($/success).
- **Co-Primary Quality Gate**: No reduction in repair success rate; zero invalid patches applied.
- **Secondary Telemetry**: Target localization turn, false-positive trigger rate, gate runtime CPU overhead (ms), tokens before target read.

---

## 7. Implementation of the Stage 10C Execution Gate

To guarantee reproducibility and prevent premature execution, `src/tokenpilot/cli.py` has been hardened with a three-layer execution gate:

```
[CLI Invocation]
       │
       ▼
 [Preflight Only?] ──(YES)──> Validate Hashes, Tests, Prompts, Model Tags ──> Print JSON ──> [EXIT 0]
       │
      (NO)
       ▼
[Holdout Protocol?]
       │
      (YES)
       │
       ├── Clean Tree Check ──(DIRTY)──> [RAISE RuntimeError: Working tree has uncommitted modifications]
       │
       └── Operator Auth Check ──(MISSING)──> [RAISE PermissionError: Missing --authorize-holdout-evaluation]
       │
      (PASS)
       ▼
[Live Inference Execution]
```

### Verified Preflight Output (`--preflight-only`):
```json
{
  "status": "PREFLIGHT_PASSED",
  "protocol_id": "protocol-stage10b-holdout-evaluation-rsa-byte-size-negative-tinydb-storage-readonly-write-rep1",
  "protocol_hash": "5c119c040038d06595099c6727c32c8ff9560afc351e6c57171f329579b18522",
  "protocol_hash_valid": true,
  "git_commit": "acd1fb2a53c7e00da78e1c405bbee8a889334848",
  "working_tree_clean": true,
  "require_clean_tree": true,
  "target_model": "qwen2.5-coder:7b",
  "model_accessible": true,
  "model_digest_matches": true,
  "observed_model_digest": "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
  "config_valid": true,
  "tests_valid": true,
  "prompts_valid": true,
  "is_holdout_protocol": true,
  "operator_authorized": false
}
```

---

## 8. Exact Operator Launch Command & Execution Budget

When the operator decides to authorize the bounded holdout probe:

### Launch Command:
```bash
python3 -m tokenpilot.cli benchmark \
  --preset stage10b-holdout-evaluation \
  --allow-local-inference \
  --require-clean-tree \
  --authorize-holdout-evaluation \
  --output benchmarks/stage10c_holdout_report.json \
  --export-evidence benchmarks/evidence/stage10c_holdout_run
```

### Resource & Execution Budget Bounds:
- **Maximum Wall-Clock Duration**: 1,800.0 seconds (30.0 minutes)
- **Maximum Token Expenditure**: 150,000 tokens
- **Maximum Estimated Compute Cost**: $1.00 USD (at $2.00/hour local rate)
- **External Paid API Billing**: $0.00 USD (strictly local Ollama inference)
- **Total Attempt Count**: 8 runs (or 4 runs under 2-arm primary comparison)

---

## 9. Recommendation & Stop Condition

### Primary Scientific Recommendation:
1. **Holdout Evaluation Readiness**: The engineering harness, fail-closed security gates, preflight verifications, and deterministic AST retrieval mechanisms are **100% verified and operational**.
2. **Commercial Advancement Rule**:
   - If the operator authorizes the exploratory holdout probe and `adaptive_contextual_retrieval` fails to demonstrate cost-per-success reduction on the unexposed tasks, **terminate navigation-specific optimization research**.
   - Do not engage in endless heuristic tuning.
   - Transition TokenPilot's core product strategy directly to **existing coding agent optimization layers (Claude Code, Cursor, Aider)**, focusing on context compaction, tool dispatch caching, and multi-turn prompt caching economics.
3. **Execution Stop**:
   - In accordance with Stage 10C mission constraints, execution is now **HALTED**.
   - No holdout model inference has been performed.
   - We await explicit operator authorization before initiating any holdout evaluation.
