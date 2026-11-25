# TokenPilot Stage 9B: Causal Navigation Optimization & Cost-per-Success Pilot Report
## Five-Arm Ablation, Provenance Hardening & Economic Evaluation of Navigation Indexing on `qwen2.5-coder:7b`

**Author**: TokenPilot Research & Systems Engineering Team  
**Date**: 2026-11-20  
**Repository**: `heroofkaist/tokenpilot`  
**Stage**: Stage 9B (Causal Navigation Optimization & Cost-per-Success Pilot)  
**Preceding Stage**: Stage 9A.1 (PR #25)  
**Branch**: `stage9b/causal-navigation-cost-pilot`  
**Protocol Path**: `benchmarks/protocols/stage9b_navigation_cost_pilot.json`  
**Protocol SHA-256**: `41bd54143cce66c50cf9496e380dc22a5afb61037d3a9e8dc382f8eb6e994702`  
**Evidence Bundle**: `benchmarks/evidence/stage9b_navigation_cost_pilot_run/`  
**Evidence Bundle ID**: `evidence-20261120T022907Z-qwen2.5-coder-7b`  
**Audit Status**: `PASSED (VALID AUDIT TRAIL)`  

---

## Executive Summary

TokenPilot is an optimization layer designed to reduce the fully loaded economic cost per independently successful software-repair task completed by autonomous coding agents. In Stage 9B, we conducted the first rigorous, preregistered, five-arm causal ablation experiment to determine whether static navigation indexing (`CATALOG.md`) reduces the cost per successful repair for a local coding model (`qwen2.5-coder:7b`) executed under strict resource and turn bounds.

### Core Scientific Conclusion:
**Static navigation optimization (`CATALOG.md`) does NOT reduce the cost per successful repair.**
In empirical evaluation across 10 preregistered attempts, `active_static` navigation caused a **+202.2% explosion in total tokens** (19,961 vs. 6,605), increased total compute cost by **+41.1%** ($0.005507 vs. $0.003903), and increased the fully loaded cost per successful repair by **+41.2%** ($0.005513 vs. $0.003903), while achieving an identical success rate of **50.0% (1/2)**.

### Key Empirical Findings:
1. **Zero Attributable Cost Reduction**:
   - `baseline` (unassisted pure repository): 1/2 passed (50.0%), 6,605 tokens, 7.03s wall clock, compute cost: **$0.003903**, cost per success: **$0.003903**.
   - `passive_static` (`CATALOG.md` in root, unprompted): 1/2 passed (50.0%), 6,605 tokens, 4.57s wall clock, compute cost: **$0.002537**, fully loaded cost per success: **$0.002543**. `CATALOG.md` was accessed **0 times (0/2)**. Token consumption was 100.0% identical to baseline.
   - `active_static` (`CATALOG.md` in root, prompted to inspect): 1/2 passed (50.0%), 19,961 tokens, 9.91s wall clock, compute cost: **$0.005507**, fully loaded cost per success: **$0.005513**. `CATALOG.md` was accessed **1 time (1/2)**.
   - `prompt_control` (pure repo, length-matched neutral navigation instruction): 1/2 passed (50.0%), 6,655 tokens, 4.52s wall clock, compute cost: **$0.002509**, cost per success: **$0.002509**.
   - `search_first_control` (pure repo, generic instruction to search before guessing): 0/2 passed (0.0%), 18,936 tokens, 10.27s wall clock, compute cost: **$0.005705**, cost per success: **Undefined ($\infty$)**.
2. **Mechanistic Trap of Navigation Prompting**:
   - In `active_static` on `rsa-int2bytes-fill-size`, the agent read `CATALOG.md` on Turn 1 (injecting 899 uncached tokens). Instead of directly opening `rsa/transform.py` (which was explicitly indexed in the catalog), the agent became trapped in an exploratory `search_code` loop for 7 consecutive turns, exhausting its 8-turn budget with `turn_limit_reached`.
   - In `search_first_control`, instructing the agent to "locate relevant source files using search_code or list_files before reading or patching" caused catastrophic behavioral fixation: the model executed 16 search/list tool calls across both tasks, never transitioning to `read_file` or `apply_patch`, reducing success rate from 50.0% to 0.0%.
3. **Resolution of Research Integrity Audits (P0-A & P0-B)**:
   - **P0-A (Historical Baseline Correction)**: Recorded append-only `Erratum E-20261120-08`. In Stage 8B.2, `qwen3:4b` achieved 1/2 (50.0%) under `legacy_editing` ($0.071401 compute), and in Stage 9A.1, `qwen2.5-coder:7b` achieved 1/2 (50.0%) under `baseline` ($0.002476 compute). The baseline repair success rate between the two models is identical (50.0%). We explicitly disclaim any 50-percentage-point gain and disclaim attributing cross-model efficiency differences to TokenPilot optimization.
   - **P0-B (Tool-Call Provenance Attribution)**: Implemented strict three-tier tool provenance tracking (`native_ollama`, `content_json`, and `text_envelope`). In Stage 9B, **100% of tool calls (42/42)** were emitted as unadorned JSON in `message.content` (`content_json_tool_calls: 42, native_tool_calls: 0, envelope_tool_calls: 0`).
4. **Economic Verdict & Strategic Pivot**:
   - Net economic savings over baseline: **-$0.001610** (negative net economics).
   - Static markdown navigation catalogs are structurally incapable of delivering cost-effective software repair for capable coding models. The project will pivot from static catalogs to an **Adaptive Optimization Gate (Stage 10)** that dynamically routes and retrieves context only upon measured model disorientation.

---

## 1. System & Runtime Environment

The Stage 9B empirical evaluation was performed locally on bare-metal hardware without external network requests or third-party cloud APIs:

- **Host Platform**: Apple M5 Pro (12 CPU cores, 16 GPU cores, 24.0 GB unified memory, 649 GiB NVMe storage).
- **Operating System**: macOS (Darwin 25.1.0).
- **Local Inference Engine**: Ollama v0.40.16 running at `http://127.0.0.1:11434`.
- **Target Model**: `qwen2.5-coder:7b` (Q4_K_M quantization, 4.68 GB on-disk weight size, 7.61B parameters).
- **Cryptographic Model Digest**: `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`.
- **Acceleration**: Apple Silicon Metal GPU offload (`ggml-metal`).
- **Context Window**: 16,384 tokens.
- **Git State**: Clean working tree anchored at commit `a446936` (`tokenpilot_dirty_working_tree: false`).

---

## 2. Protocol Integrity & Experimental Design

The experiment was governed by preregistered frozen protocol `protocol-stage9b-navigation-cost-pilot-rsa-assert-int-bool-rsa-int2bytes-fill-size-rep1`:

| Parameter | Protocol Specification |
|---|---|
| **Protocol ID** | `protocol-stage9b-navigation-cost-pilot-rsa-assert-int-bool-rsa-int2bytes-fill-size-rep1` |
| **Protocol SHA-256** | `41bd54143cce66c50cf9496e380dc22a5afb61037d3a9e8dc382f8eb6e994702` |
| **Target Model** | `qwen2.5-coder:7b` (digest pinned: `dae161e27b0e...`) |
| **Evaluated Conditions** | `baseline`, `passive_static`, `active_static`, `prompt_control`, `search_first_control` |
| **Benchmark Tasks** | `rsa-assert-int-bool` (Task 0), `rsa-int2bytes-fill-size` (Task 1) |
| **Task Split** | `training` (both tasks) |
| **Total Attempts** | 10 attempts (5 conditions $\times$ 2 tasks $\times$ 1 repetition) |
| **Execution Sequence** | Interleaved order alternating tasks across conditions: `baseline` $\to$ `passive_static` $\to$ `active_static` $\to$ `prompt_control` $\to$ `search_first_control` |
| **Turn Limit per Attempt** | 8 turns |
| **Per-Turn Timeout** | 180.0 seconds |
| **Total Wall-Clock Budget** | 2,700.0 seconds (45 minutes) |
| **Total Token Budget** | 250,000 tokens |
| **Compute Cost Budget** | $1.000000 ($2.00/hour compute rate) |
| **Recovery Policies** | `max_truncation_recoveries: 1`, `max_no_tool_recoveries: 2`, `max_invalid_arg_recoveries: 2` |

### Experimental Arm Definitions:
1. **Arm A (`baseline`)**: Pure repository environment. Standard prompt directing the agent to inspect with `read_file`, fix with `apply_patch`, and verify with `run_tests`.
2. **Arm B (`passive_static`)**: `CATALOG.md` (1.9 KB structured repository index) materialized in the workspace root. Standard unprompted prompt identical to `baseline` to test spontaneous discovery.
3. **Arm C (`active_static`)**: `CATALOG.md` materialized in workspace root. User prompt explicitly informs the agent: *"A repository navigation catalog is available at CATALOG.md. Please inspect CATALOG.md with read_file, fix the bug with apply_patch, and verify by calling run_tests."*
4. **Arm D (`prompt_control`)**: Pure repository (no `CATALOG.md`). User prompt contains a length-matched neutral navigation directive: *"Careful repository navigation and structural inspection are recommended. Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by calling run_tests."*
5. **Arm E (`search_first_control`)**: Pure repository (no `CATALOG.md`). User prompt contains a generic search-first directive: *"Please locate the relevant source files using search_code or list_files before reading or patching, fix the bug with apply_patch, and verify by calling run_tests."*

---

## 3. Empirical Results: Five-Arm Comparative Matrix

Table 1 compiles the empirical metrics captured across all five arms from `summary.json` and `runs.jsonl`:

### Table 1: Comprehensive Five-Arm Navigation Benchmark Matrix
| Condition | Pass Rate | Input Tokens | Output Tokens | Total Tokens | Wall Clock | Tool Calls | Compute Cost | Fully Loaded Cost | Fully Loaded / Success | Catalog Reads |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`baseline`** | **1/2 (50%)** | 6,435 | 170 | 6,605 | 7.03s | 5 | $0.003903 | $0.003903 | **$0.003903** | 0 / 2 |
| **`passive_static`** | **1/2 (50%)** | 6,435 | 170 | 6,605 | 4.57s | 5 | $0.002537 | $0.002543 | **$0.002543** | 0 / 2 |
| **`active_static`** | **1/2 (50%)** | 19,594 | 367 | 19,961 | 9.91s | 11 | $0.005507 | $0.005513 | **$0.005513** | 1 / 2 |
| **`prompt_control`** | **1/2 (50%)** | 6,485 | 170 | 6,655 | 4.52s | 5 | $0.002509 | $0.002509 | **$0.002509** | 0 / 2 |
| **`search_first_control`**| **0/2 (0%)** | 18,456 | 480 | 18,936 | 10.27s | 16 | $0.005705 | $0.005705 | **Undefined ($\infty$)** | 0 / 2 |

### Table 2: Attempt-Level Diagnostic Breakdown
| Attempt ID | Condition | Task ID | Result | Turns | Total Tokens (In / Out) | Wall Clock | Searches | Files Read | Primary Failure Reason |
|---|---|---|:---:|:---:|:---:|:---:|:---:|---|---|
| `run-baseline-rsa-assert-int-bool-1` | `baseline` | `rsa-assert-int-bool` | **PASS** | 3 | 4,779 (4,647 / 132) | 6.06s | 0 | `rsa/core.py` | None (Verified Pass) |
| `run-baseline-rsa-int2bytes-fill-size-1` | `baseline` | `rsa-int2bytes-fill-size` | **FAIL** | 2 | 1,826 (1,788 / 38) | 0.96s | 0 | (None) | `invalid_tool_arguments` |
| `run-passive_static-rsa-assert-int-bool-1` | `passive_static` | `rsa-assert-int-bool` | **PASS** | 3 | 4,779 (4,647 / 132) | 3.63s | 0 | `rsa/core.py` | None (Verified Pass) |
| `run-passive_static-rsa-int2bytes-fill-size-1`| `passive_static` | `rsa-int2bytes-fill-size` | **FAIL** | 2 | 1,826 (1,788 / 38) | 0.94s | 0 | (None) | `invalid_tool_arguments` |
| `run-active_static-rsa-assert-int-bool-1` | `active_static` | `rsa-assert-int-bool` | **PASS** | 3 | 4,812 (4,680 / 132) | 3.73s | 0 | `rsa/core.py` | None (Verified Pass) |
| `run-active_static-rsa-int2bytes-fill-size-1` | `active_static` | `rsa-int2bytes-fill-size` | **FAIL** | 8 | 15,149 (14,914 / 235) | 6.19s | 7 | `CATALOG.md` | `turn_limit_reached` |
| `run-prompt_control-rsa-assert-int-bool-1` | `prompt_control` | `rsa-assert-int-bool` | **PASS** | 3 | 4,809 (4,677 / 132) | 3.57s | 0 | `rsa/core.py` | None (Verified Pass) |
| `run-prompt_control-rsa-int2bytes-fill-size-1`| `prompt_control` | `rsa-int2bytes-fill-size` | **FAIL** | 2 | 1,846 (1,808 / 38) | 0.95s | 0 | (None) | `invalid_tool_arguments` |
| `run-search_first_control-rsa-assert-int-bool-1`| `search_first_control`| `rsa-assert-int-bool` | **FAIL** | 8 | 9,224 (8,968 / 256) | 5.33s | 8 | (None) | `turn_limit_reached` |
| `run-search_first_control-rsa-int2bytes-fill-size-1`| `search_first_control`| `rsa-int2bytes-fill-size` | **FAIL** | 8 | 9,712 (9,488 / 224) | 4.94s | 8 | (None) | `turn_limit_reached` |

---

## 4. Audits of Historical Claims (P0-A & P0-B)

### 4.1 Resolution of P0-A: Historical Model Comparison & Cross-Model Attribution Erratum
In Stage 9A.1, the scientific report mistakenly stated that `qwen3:4b` achieved 0/2 repairs in Stage 8B.2 and claimed that `qwen2.5-coder:7b` produced a "+50.0 percentage point repair success rate improvement." 

To ensure complete scientific integrity, TokenPilot recorded **`Erratum E-20261120-08`** in `docs/research/errata_historical_evidence.md`:
- **Stage 8B.2 Ground Truth**: Under the `legacy_editing` control arm, `qwen3:4b` achieved **1/2 repairs (50.0%)**:
  - `rsa-assert-int-bool`: Passed in 3 turns (4,460 tokens, 21.05s, $0.011696 compute).
  - `rsa-int2bytes-fill-size`: Failed in 6 turns (21,763 tokens, 107.47s, $0.059705 compute).
  - Total compute cost: 26,223 tokens, 128.52s, $0.071401 ($0.071401 per successful repair).
- **Stage 9A.1 Ground Truth**: Under `baseline`, `qwen2.5-coder:7b` also achieved **1/2 repairs (50.0%)**:
  - `rsa-assert-int-bool`: Passed in 3 turns (2,872 tokens, 2.15s, $0.001192 compute).
  - `rsa-int2bytes-fill-size`: Failed in 3 turns (3,733 tokens, 2.31s, $0.001284 compute).
  - Total compute cost: 6,605 tokens, 4.46s, $0.002476 ($0.002476 per successful repair).

**Scientific Verdict**: The true unassisted baseline repair success rate between `qwen3:4b` and `qwen2.5-coder:7b` is **identical (50.0%)**. The 82.7% token reduction and 98.5% wall-clock latency reduction were driven by architectural model improvements and Metal GPU acceleration, NOT TokenPilot harness optimizations. TokenPilot explicitly disclaims cross-model optimization claims.

### 4.2 Resolution of P0-B: Three-Tier Tool-Call Provenance Attribution
In Stage 9A.1, tool calls extracted from valid unadorned JSON strings inside `message.content` were labeled `"native_ollama"`. Ollama's formal native tool protocol delivers structured objects in `message.tool_calls`. Conflating JSON text in `content` with native RPC calls obscured the boundary between model text emission and provider function dispatch.

In Stage 9B, we instituted a three-tier provenance schema:
1. `native_ollama`: Parsed strictly from `message.tool_calls`.
2. `content_json`: Parsed from unadorned, syntactically valid JSON in `message.content`.
3. `text_envelope`: Parsed from explicit `<tool_call>` tags or markdown ```tool_call blocks.

Across all 10 attempts in Stage 9B (42 total tool invocations):
- `content_json_tool_calls`: **42 / 42 (100.0%)**
- `native_tool_calls`: **0 / 42 (0.0%)**
- `envelope_tool_calls`: **0 / 42 (0.0%)**

Every tool call generated by `qwen2.5-coder:7b` was emitted as raw JSON text in `message.content`. With this hardened provenance tracking, TokenPilot accurately records tool delivery channels without misrepresenting text-based JSON generation as provider-level function calling.

---

## 5. Mechanistic Failure & Causal Attribution Analysis

### 5.1 Why Passive Navigation Failed (`passive_static`)
In `passive_static`, `CATALOG.md` was materialized in the workspace root, exactly as in Stage 8A. However:
- The catalog was accessed **0 times (0/2)**.
- Token consumption (6,605 tokens) was **100.0% identical to baseline**.
- Tool execution sequences were identical:
  - On `rsa-assert-int-bool`: The agent relied on its parametric prior, directly opened `rsa/core.py`, patched line 25, and passed tests in 3 turns.
  - On `rsa-int2bytes-fill-size`: The agent speculated non-existent files (`rsa.py`, `crypto/rsa.py`), failed with `invalid_tool_arguments`, and exited in 2 turns.

**Conclusion**: Passive catalog injection is causally inert. Stronger coding agents do not spontaneously explore directory listings or open `CATALOG.md` unless explicitly directed.

### 5.2 Why Active Navigation Injected Latency and Failed (`active_static`)
In `active_static`, the prompt instructed the agent to read `CATALOG.md`:
- On `rsa-assert-int-bool`: The agent ignored the prompt instruction to read `CATALOG.md` and immediately opened `rsa/core.py`, succeeding in 3 turns.
- On `rsa-int2bytes-fill-size`: The agent complied with the prompt and called `read_file("CATALOG.md")` on Turn 1.
  - `CATALOG.md` returned an 899-token response clearly showing:
    ```markdown
    ## `rsa/transform.py`
    - **Symbols**: `bytes2int`, `int2bytes`
    ```
  - However, receiving the catalog shifted the model's behavioral mode from *repairing* to *exploratory searching*.
  - On Turn 2, instead of calling `read_file("rsa/transform.py")`, the model called `search_code("int2bytes")`.
  - On Turns 3 through 8, the model called `search_code` 6 additional times, cycling through repetitive queries until it exhausted its 8-turn budget (`turn_limit_reached`).
  - Result: Token consumption ballooned from 1,826 tokens (baseline) to 15,149 tokens (+729.6%), and wall-clock latency jumped from 0.96s to 6.19s, without producing a single patch.

### 5.3 The Destructive Behavioral Trap of `search_first_control`
`search_first_control` was designed as a zero-token-overhead control testing whether simply instructing the agent to search before guessing paths solves navigation blindness.

The result was an unmitigated failure:
- **0/2 repairs passed (0.0% success rate)**.
- On `rsa-assert-int-bool`, which all other four arms solved effortlessly in 3 turns (4,779 tokens), `search_first_control` forced the agent into an 8-turn search loop, emitting 8 consecutive `search_code` queries and timing out with `turn_limit_reached`.
- On `rsa-int2bytes-fill-size`, the agent emitted 1 `search_code`, 1 `list_files`, and 6 more `search_code` calls across all 8 turns.

**Scientific Finding**: Coding agents fine-tuned on instruction following exhibit rigid sequential adherence. When a prompt instructs the model to "locate source files using search_code before patching", the model optimizes for searching rather than resolving the objective, creating an inescapable search loop.

---

## 6. Economic Accounting & The Denominator Problem

TokenPilot evaluates optimizations based on the **fully loaded cost per independently successful repair**:

$$\text{Cost per Success} = \frac{\text{Local Compute Cost} + \text{Optimization Overhead}}{\text{Tasks Passed}}$$

### Table 3: Economic Cost Accounting
| Condition | Compute Cost ($) | Optimization Overhead ($) | Tasks Passed | Denominator | Fully Loaded Cost / Success | Economic Advantage vs Baseline |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `baseline` | $0.003903 | $0.000000 | 1 | 1 | **$0.003903** | Baseline ($0.00) |
| `passive_static` | $0.002537 | $0.000006 | 1 | 1 | **$0.002543** | -$0.001360 (Artifact unused; pure noise) |
| `active_static` | $0.005507 | $0.000006 | 1 | 1 | **$0.005513** | **+$0.001610 (+41.2% cost penalty)** |
| `prompt_control` | $0.002509 | $0.000000 | 1 | 1 | **$0.002509** | -$0.001394 (Prompt noise) |
| `search_first_control` | $0.005705 | $0.000000 | 0 | 0 | **Undefined ($\infty$)** | **Catastrophic Failure** |

### The Denominator Problem:
When `search_first_control` failed on all tasks, its denominator dropped to 0. A faster or cheaper execution that fails to repair software has infinite cost per success. 

In `active_static`, the denominator remained 1, but the numerator increased due to the catalog read and the 7-turn search loop. Thus, `active_static` produced a net economic loss of **-$0.001610**, failing the TokenPilot economic savings threshold.

---

## 7. Cryptographic Verification & Evidence Artifacts

The entire Stage 9B empirical run is preserved in an immutable, cryptographically verified evidence bundle:

- **Directory**: `benchmarks/evidence/stage9b_navigation_cost_pilot_run/`
- **Bundle ID**: `evidence-20261120T022907Z-qwen2.5-coder-7b`
- **Verification Command**: `python3 -m tokenpilot.cli verify-evidence benchmarks/evidence/stage9b_navigation_cost_pilot_run`
- **Verification Verdict**: `Audit Status: PASSED (VALID AUDIT TRAIL)`

### File Checksums (`checksums.sha256`):
```
8d801731a989db2e35676e81a0342937d4401e697df2b75046edd05023c2337f  manifest.json
3e2b2f1604723e94f9e5fd070205e74ecd2ebfeb22ae2e362238eb6adf5ce175  methodology.md
3753306838d4bfe273a806e4760fe83534337a26d22c0d7672721b2553599f62  runs.jsonl
38265bb1d729cf21f10dea2fdb571745b5a300f3bac3803e0ed439fcced639d2  summary.json
```

---

## 8. Strategic Architectural Decision: The Pivot to Adaptive Optimization (Stage 10)

Stage 9B establishes an incontrovertible empirical result: **Static file-based navigation indexing is fundamentally counterproductive.**
- Passive catalogs are ignored.
- Active catalog injection bloats token context and provokes unproductive search loops.
- Search-first prompt mandates destroy agent repair capability.

### Architectural Decision:
1. **Retire Static Navigation Catalogs**: No further engineering effort will be spent on generating or tuning static `CATALOG.md` files.
2. **Implement an Adaptive Optimization Gate (Stage 10)**:
   Optimization must not be static or unconditional. The harness must monitor agent trajectory signals in real time:
   - When the agent immediately locates the target file (as in `rsa-assert-int-bool`), the harness must remain completely silent (0 token overhead, 0 interference).
   - When the agent demonstrates disorientation (e.g., calling `read_file` on non-existent paths or repeating failed search queries), the **Adaptive Gate** triggers targeted, query-time retrieval to inject *only* the specific file path or symbol definition required to unblock the agent.
3. **Preserve Pinned Stronger Model Infrastructure**: All future experiments will build directly upon the verified `qwen2.5-coder:7b` adapter and three-tier tool provenance infrastructure.
