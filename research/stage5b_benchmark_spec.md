# Stage 5B Evaluation and Benchmark Specification

## 1. Objectives and Scope

Stage 5B transitions TokenPilot from offline mocked proposal generation (Stage 5A) to live,
controlled LLM researcher experimentation and rigorous evaluation on realistic coding tasks.

The primary objective is to evaluate whether an LLM researcher analyzing execution traces can
propose environment-level optimizations (such as navigation indexes, metadata catalogs, and
retrieval structures) that reduce downstream agent token consumption and inference cost while
preserving or improving task success rates.

This specification establishes the evaluation methodology, benchmark requirements, statistical
controls, cost-accounting standards, and safety invariants for Stage 5B.

---

## 2. Benchmark Architecture and Task Curation

### 2.1 Task Provenance and Selection Criteria
- **Ground-Truth Source:** Realistic software engineering repositories and bug-fix/feature-addition tasks
  (e.g., curated SWE-bench / SWE-bench Lite tasks, or internal multi-file Python repository tasks).
- **Independent Task Validation:** Every benchmark task must possess an independent, deterministic test harness
  (unit tests, integration tests, or golden output comparisons) executed in an isolated sandbox.
- **Task Categorization:** Tasks are categorized by:
  1. Scope (single-file fix, multi-file refactor, dependency resolution).
  2. Search footprint (narrow vs. wide exploratory retrieval across repositories).
  3. Ground-truth diff size and token complexity.

### 2.2 Disjoint Split Design
To prevent data contamination and benchmark overfitting, all evaluations use strictly disjoint splits:
1. **Training Set ($D_{\text{train}}$):** Used by the optimizer to generate execution traces, diagnose tool-use
   inefficiencies, and screen candidate environment transformations.
2. **Validation Set ($D_{\text{val}}$):** Evaluated independently during the candidate acceptance gate. A candidate
   is accepted only if it satisfies the validation quality threshold ($Q \ge Q_{\text{min}}$) and improves
   the net objective function.
3. **Holdout Test Set ($D_{\text{holdout}}$):** Strictly isolated and evaluated **exactly once** on the final
   selected candidate environment. The optimizer and researcher have zero visibility into holdout tasks, traces,
   or metrics during search.

---

## 3. Strict Experimental Invariants

### 3.1 Frozen Agent and Fixed Harness
- The target agent code, system prompt, tool definitions, model identifier, temperature, and generation parameters
  remain strictly frozen throughout all benchmark runs.
- **Environment-Only Optimizations:** All proposed transformations modify environment artifacts only (e.g.,
  `.tokenpilot/catalog.json`, `.tokenpilot/nav_map.json`).
- **No Harness Drift:** The researcher and optimizer cannot modify agent code, prompt templates, tool schemas,
  grader logic, or test fixtures.

### 3.2 Prompt Injection Resistance and Sandboxing
- Trace evidence presented to the researcher is sanitized and abstracted into opaque identifiers.
- Untrusted rationales returned by LLM researchers are never executed, interpreted as code, or used to bypass
  validation checks.
- All candidate transformations are instantiated via deterministic, allowlisted, registered local builders.

---

## 4. Cost Accounting and Metrics

### 4.1 Complete Overhead Accounting
Evaluation must account for the full economic cost of optimization, not just final token reductions:
$$\text{Cost}_{\text{total}} = \text{Cost}_{\text{researcher}} + \text{Cost}_{\text{eval\_train}} + \text{Cost}_{\text{eval\_val}} + \text{Cost}_{\text{eval\_holdout}} + \text{Cost}_{\text{local\_compute}}$$

- **Researcher Cost ($\text{Cost}_{\text{researcher}}$):** Preflight token-count requests and Messages API calls,
  calculated using official provider price cards.
- **Evaluation Cost ($\text{Cost}_{\text{eval}}$):** All agent turns across accepted, rejected, and aborted candidate
  evaluations on training and validation tasks.
- **Local Compute Cost ($\text{Cost}_{\text{local\_compute}}$):** Wall-clock CPU/GPU indexing and candidate generation
  time billed at a configurable hourly rate (e.g., \$2.00/hour).

### 4.2 Cache-Aware Cost Model
Provider-reported token usage must be normalized across cache categories:
- Uncached input tokens.
- Cache creation (read-write) input tokens, broken down by TTL (5-minute, 1-hour).
- Cache read input tokens.
- Output tokens.

Estimated API costs are calculated with explicit, versioned price cards. Token proxies (word/punctuation heuristics)
must never be conflated with billed provider tokens.

### 4.3 Amortization and Net Savings
Environment improvements pay dividends across repeated agent runs on the optimized repository.
Net savings as a function of downstream runs $N \in [1, 100]$:
$$\text{Net Savings}(N) = N \times \left(\overline{\text{Cost}}_{\text{baseline}} - \overline{\text{Cost}}_{\text{optimized}}\right) - \text{Cost}_{\text{overhead}}$$

Key milestone metrics:
- **Break-Even Run Count ($N^* = \lceil\text{Cost}_{\text{overhead}} / \Delta\text{Cost}_{\text{run}}\rceil$):** The number of runs required to recover optimization overhead.
- **Cost per Successful Task:** Mean dollar cost divided by pass rate on the holdout split.
- **Efficiency Gain:** Percentage reduction in token consumption and tool call turns per task.

---

## 5. Statistical Rigor and Reproducibility

### 5.1 Repeated Trials and Variance Reporting
- Because LLM generation and agent tool execution exhibit non-determinism, all benchmark experiments require
  repeated trials ($k \ge 3$ or $k \ge 5$) with distinct random seeds.
- Report mean, median, standard deviation, and 95% bootstrap confidence intervals for:
  - Task resolution success rate.
  - Total tokens per task (input, output, cached).
  - Wall-clock latency per task.
  - Net cost per run.

### 5.2 Baselines for Comparison
Every benchmark comparison must evaluate against:
1. **Unoptimized Baseline:** Raw repository without auxiliary metadata or navigation structures.
2. **Deterministic Optimizer (Stage 4 Baseline):** Rule-based candidate generation without LLM researcher calls.
3. **Full LLM Researcher (Stage 5B):** Multi-iteration trace-driven research proposals with automated acceptance/rejection.

---

## 6. Live Execution Safety Guards (Stage 5B Prerequisite)

Before live provider calls are enabled in Stage 5B:
1. **Explicit Paid Confirmation:** Mandatory `--confirm-paid` CLI flag and runtime assertion.
2. **Experiment-Wide Hard Budget:** Unified `ExperimentBudgetGuard` capping total HTTP requests, input tokens,
   output tokens, duration, and maximum financial exposure (USD).
3. **Zero SDK Retries:** SDK automatic retries disabled (`max_retries=0`); application-level monotonic deadline enforcement.
4. **Unknown Billing Fails Closed:** Any ambiguous timeout or partial response permanently pauses provider requests.
5. **Auditable Run Logs:** All token-count requests, messages requests, reservations, and settlements persisted to
   reproducible JSON artifacts.
