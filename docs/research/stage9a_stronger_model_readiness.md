# TokenPilot Stage 9A: Stronger Coding Model Integration & Reliable Baseline Readiness

**Author**: Principal AI Systems Engineer & Research Lead, TokenPilot  
**Date**: November 19, 2026  
**Repository**: `heroofkaist/tokenpilot` (Private)  
**Base Branch**: `stage8b2/small-model-reliability-audit` (PR #23)  
**Current Branch**: `stage9/stronger-model-baseline`  
**Preregistered Protocol**: `benchmarks/protocols/stage9a_stronger_model_baseline.json`  
**Protocol SHA-256**: `f776245ed9c9d258a255b7e08daa7490478e03d8784c9696ae4b8268d45ac4af`  

---

## Executive Summary

TokenPilot Stage 9A completes the transition from bounded small-model reliability engineering on `qwen3:4b` to a fully model-agnostic evaluation and integration architecture. In accordance with strict experimental protocols, this stage establishes the necessary adapter infrastructure, resolves historical diagnostic inconsistencies, audits local system hardware capabilities, validates deterministic multi-turn tool calling, and preregisters a frozen baseline protocol for a stronger coding model (`qwen2.5-coder:7b`).

Crucially, because only `qwen3:4b` is currently installed on the host system and the research charter strictly forbids unauthorized automatic model downloads or paid API consumption, **offline integration and contract verification have been completed, and live inference is cleanly staged pending operator authorization to install the model.**

---

## 1. GitHub State, PR Ancestry & Stacked Lineage

TokenPilot maintains a linear, stacked research PR lineage without automatic merges:

| Stage | Pull Request | Head Branch | Base Branch | Status | Primary Contribution |
|---|---|---|---|---|---|
| **Stage 7.3** | [PR #16](https://github.com/heroofkaist/tokenpilot/pull/16) | `stage7/coding-agent-reliability` | `main` | Open | Fail-closed tool extraction & offline evidence verification |
| **Stage 7.4** | [PR #17](https://github.com/heroofkaist/tokenpilot/pull/17) | `stage7/real-agent-cost-benchmark` | PR #16 | Open | Real coding agent reliability and local compute cost tracking |
| **Stage 7.5** | [PR #18](https://github.com/heroofkaist/tokenpilot/pull/18) | `stage7/native-tool-dispatch-reliability` | PR #17 | Open | Native Ollama tool dispatch & first verified software repair |
| **Stage 7.6** | [PR #19](https://github.com/heroofkaist/tokenpilot/pull/19) | `stage7/reliability-ablation` | PR #18 | Open | Causal ablation & timestamp/clean-tree hardening |
| **Stage 8A** | [PR #20](https://github.com/heroofkaist/tokenpilot/pull/20) | `stage8a/navigation-readiness` | PR #19 | Open | Multi-arm navigation readiness benchmark |
| **Stage 8B** | [PR #21](https://github.com/heroofkaist/tokenpilot/pull/21) | `stage8b/repair-reliability-navigation` | PR #20 | Open | 4-arm navigation ablation & output token limit diagnosis |
| **Stage 8B.1** | [PR #22](https://github.com/heroofkaist/tokenpilot/pull/22) | `stage8b1/structured-editing-reliability` | PR #21 | Open | Structured line editing (`replace_lines`, 64-char sha256) |
| **Stage 8B.2** | [PR #23](https://github.com/heroofkaist/tokenpilot/pull/23) | `stage8b2/small-model-reliability-audit` | PR #22 | Open | Target provenance audit, prompt symmetry & `replace_lines_v2` |
| **Stage 9A** | *Current* | `stage9/stronger-model-baseline` | PR #23 | Active | Stronger model adapter architecture & baseline readiness |

---

## 2. Erratum E-20261119-07: Diagnostic Inconsistency Correction

During Stage 8B.2, attempt `run-structured_v2_editing-rsa-assert-int-bool-1` exhibited contradictory diagnostic telemetry:
- `failure_reason = "tests_failed"`
- `execution_phase = "PATCH_REJECTED"`
- `patch_applied_count = 0`
- `modified_files = []`
- `run_tests` tool calls = 0

### Root Cause Analysis
1. **Unmodified Workspace Test Conflation**: The small model's edit was rejected on Turn 4 due to invalid line numbering. On Turn 5, it exhausted its turn budget without modifying code (`len(modified_files) == 0`). At run completion, the harness evaluated independent tests against the workspace. Because the baseline repo naturally contained the unpatched bug, the test command exited non-zero. The harness defaulted to `failure_reason = "tests_failed"`, falsely suggesting the agent applied a patch that broke the test suite, rather than reporting an edit rejection on an unpatched repository.
2. **Split Metadata Artifact**: In `manifest.json`, `holdout_unsealed_reason` reported `"single_task_run: train, validation, and holdout cannot be scientifically isolated on a single task"` despite evaluating two tasks. `runner.py:975` checked `elif len(protocol_holdout_ids) <= 1:`, triggering on any run where holdout task count was 0 (as in pure training benchmarks), mislabeling multi-task training benchmarks as single-task runs.

### Remediation in Stage 9A
1. **Refined Failure Taxonomy in `OllamaTargetAgent`**:
   - `edit_rejected`: Agent attempted an edit (`apply_patch`, `replace_lines`, `replace_lines_v2`), but it was rejected by the executor and the workspace remained unmodified (`len(modified_files) == 0`).
   - `agent_tests_failed`: Agent called `run_tests` during turn execution, but tests failed and no valid fix was completed before termination (`len(modified_files) == 0`).
   - `turn_limit_reached`: Agent exhausted the turn budget without applying a fix or concluding (`len(modified_files) == 0`).
   - `no_repair_submitted`: Agent concluded without attempting an edit or running tests (`len(modified_files) == 0`).
   - `tests_failed`: Independent test suite failed on a modified workspace (`len(modified_files) > 0`).
2. **Accurate Split Isolation Reasons in `BenchmarkRunner`**:
   - Differentiates `no_holdout_tasks_evaluated` (`len(protocol_holdout_ids) == 0`) from `single_task_run` (`len(protocol.tasks) <= 1`) and `incomplete_holdout_split` (`len(protocol_holdout_ids) == 1`).

Documented in the append-only ledger [`docs/research/errata_historical_evidence.md`](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/docs/research/errata_historical_evidence.md).

---

## 3. Local Hardware & Model Inventory

A complete physical inventory of the local environment was conducted on November 19, 2026:

```bash
$ ollama --version
ollama version is 0.40.16

$ sysctl -n machdep.cpu.brand_string && sysctl -n hw.memsize
Apple M5 Pro
25769803776 bytes (24.0 GB Unified Memory)

$ df -h .
Filesystem     Size   Used  Avail Capacity  Mounted on
/dev/disk3s5  926Gi  238Gi  649Gi    27%    /System/Volumes/Data

$ ollama list
NAME        ID              SIZE      MODIFIED   
qwen3:4b    359d7dd4bcda    2.5 GB    4 days ago
```

### Resource Assessment:
- **Processor & GPU Acceleration**: Apple M5 Pro with Metal unified memory architecture.
- **Unified RAM**: 24.0 GB total. System idle usage is ~5.8 GB, leaving ~18.2 GB available for model weights and KV cache.
- **Disk Storage**: 649 GiB available SSD capacity.
- **Installed Models**: Strictly `qwen3:4b` (`359d7dd4bcda`, 2.5 GB). No stronger coding model is currently installed.

---

## 4. Stronger Model Candidate Evaluation & Justification

| Candidate Model | Quantization | Download Size | Runtime RAM (8k-16k Context) | M5 Pro Compatibility | Coding Capability & Tool Reliability |
|---|---|---|---|---|---|
| **`qwen2.5-coder:7b`** *(Recommended)* | Q4_K_M | ~4.7 GB | ~5.8 – 6.8 GB | **Optimal** (~17 GB headroom, fast ~50 tok/s) | High HumanEval/MBPP score; proven native tool calling; robust syntax adherence |
| **`qwen2.5-coder:14b`** | Q4_K_M | ~9.0 GB | ~11.0 – 12.5 GB | **Viable** (~11 GB headroom, ~25-30 tok/s) | Superior multi-file reasoning; slightly slower token rate |
| **`qwen3-coder:30b`** | Q4_K_M | ~19.5 GB | ~22.0 – 24.0 GB | **High Risk** (Memory pressure, risks macOS swap) | Frontier-tier capability, but excessive memory footprint for 24GB unified RAM |

### Selected Recommendation: `qwen2.5-coder:7b`
1. **Fit**: Consumes ~6 GB of unified RAM, ensuring zero swap disk thrashing while running parallel benchmark suites and subprocess compilers.
2. **Specialization**: Trained specifically on source code and tool-calling trajectories. Eliminates small-model arithmetic/numbering failures while executing within local compute budgets.
3. **Execution Command**:
   ```bash
   ollama pull qwen2.5-coder:7b
   ```
*(Note: As mandated by Section 4 of the Stage 9A charter, TokenPilot stopped before downloading).*

---

## 5. Model-Agnostic Adapter Architecture

To prevent hardcoded model coupling, TokenPilot Stage 9A introduces `ModelSpec`, `KNOWN_MODEL_SPECS`, `resolve_model_spec`, and `CodingAgentModelAdapter` in [`src/tokenpilot/ollama_agent.py`](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/src/tokenpilot/ollama_agent.py).

```mermaid
classDiagram
    class ModelSpec {
        +str model_id
        +str family
        +str digest
        +int context_window
        +int max_tokens
        +float temperature
        +str tool_call_interface
        +str recovery_policy_version
        +to_dict() dict
    }

    class OllamaAgentConfig {
        +str model
        +ModelSpec model_spec
        +str pinned_digest
        +from_model_spec(spec) OllamaAgentConfig
    }

    class CodingAgentModelAdapter {
        +ModelSpec spec
        +verify_runtime_environment() dict
        +chat(messages, tools, timeout) ModelResponse
    }

    class OllamaTargetAgent {
        +CodingAgentModelAdapter adapter
        +run_task(task_id, ...) CodingAgentRun
    }

    ModelSpec --> OllamaAgentConfig : configures
    OllamaAgentConfig --> CodingAgentModelAdapter : injects
    CodingAgentModelAdapter --> OllamaTargetAgent : mediates communication
```

### Decoupling Invariants
1. **Model Capability vs. Optimization Strategy**: Navigation catalog generation (`CATALOG.md`), context compaction, and optimization gates are strictly decoupled from model names.
2. **Pinned Digest Verification**: `CodingAgentModelAdapter.verify_runtime_environment()` queries `/api/tags` and `/api/version`. If `pinned_digest` is specified, it verifies cryptographic digest equality, failing closed with `ModelDigestMismatchError` if the weights differ.
3. **Fail-Closed Arm Integrity**: `validate_arm_prompt_consistency()` inspects system and user prompts to ensure that no prompt requests or references an editing tool not present in that arm's advertised tool schema (`ProtocolToolPromptMismatchError`).

---

## 6. Deterministic Adapter Contract Verification

A dedicated test suite [`tests/test_model_adapter.py`](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/tests/test_model_adapter.py) was implemented, establishing 19 deterministic contract tests verifying:
- Model spec registration and dynamic resolution for custom models.
- Missing model detection (`ModelNotInstalledError`).
- Pinned digest verification and mismatch rejection (`ModelDigestMismatchError`).
- Single-turn chat telemetry parsing (`prompt_eval_count`, `prompt_eval_cached_count`, `eval_count`, `total_duration`, `done_reason`).
- Multi-turn simulated repair lifecycle with `qwen2.5-coder:7b` mock fixtures (`read_file` -> `apply_patch` -> `run_tests`).
- Diagnostic failure separation (`edit_rejected` vs `tests_failed` vs `turn_limit_reached` vs `agent_tests_failed`).
- Full preflight prompt and tool-schema integrity for Stage 9A.

All 19 tests pass in 0.20s.

---

## 7. Preregistered Stage 9A Frozen Protocol

Protocol Specification: [`benchmarks/protocols/stage9a_stronger_model_baseline.json`](file:///Users/heroofhumanity/Projects%20VS%20code/tokenpilot-starter/benchmarks/protocols/stage9a_stronger_model_baseline.json)  
Protocol SHA-256: `f776245ed9c9d258a255b7e08daa7490478e03d8784c9696ae4b8268d45ac4af`  

### Protocol Parameters:
- **Target Model**: `qwen2.5-coder:7b` (endpoint: `http://127.0.0.1:11434`)
- **Conditions**: `baseline` (pure repo environment, no CATALOG.md, unoptimized)
- **Active Editing Tool**: `apply_patch` (secure search-and-replace)
- **Tasks**:
  1. `rsa-assert-int-bool` (training split, target: `rsa/core.py`)
  2. `rsa-int2bytes-fill-size` (training split, target: `rsa/transform.py`)
- **Budgets**: `max_turns: 8`, `timeout: 180.0s`, `max_total_wall_clock_seconds: 540.0s`, `max_total_tokens: 100,000`, `compute_rate: $2.00/hr`.
- **Preflight Integrity**: 0 configuration mismatches, 0 prompt violations, 0 test violations. Validated against all 11 frozen protocols in the repository.

---

## 8. Stage 9B Experimental Plan: Causal Navigation Optimization

Once the operator pulls `qwen2.5-coder:7b` and executes the baseline protocol, Stage 9B will evaluate whether TokenPilot's navigation indexing produces genuine cost and quality advantages.

### Experimental Design (4 Counterbalanced Arms on Identical Stronger Model):

| Arm Condition | Repository State | Prompt Guidance | Hypothesized Effect |
|---|---|---|---|
| **Arm A: Baseline** | Pure repository (no catalog) | Standard task instruction | Unassisted agent search trajectory |
| **Arm B: Passive Static** | `CATALOG.md` present in workspace | Neutral prompt (does not mention catalog) | Tests whether agent autonomously discovers and benefits from navigation metadata |
| **Arm C: Active Static** | `CATALOG.md` present in workspace | Explicit instruction directing agent to read `CATALOG.md` | Tests guided navigation speedup vs. prompt overhead |
| **Arm D: Prompt Control** | Pure repository (no catalog) | Length-matched neutral guidance ("Careful repository navigation...") | Controls for prompt length and token pacing effects |

### Task Difficulty & Navigation Leakage Audit
- **Current Observation**: In small tasks (`rsa-assert-int-bool`, `rsa-int2bytes-fill-size`), distinctive symbol names (`assert_int`, `int2bytes`) allow agents to locate target files with a single `search_code` call. This limits the potential headroom for navigation indexing.
- **Stage 9B Expansion**:
  1. Track navigation-specific metrics: `first_target_read_turn`, `tokens_before_first_target_read`, `distinct_files_read`, `accessed_navigation_artifact`.
  2. Evaluate multi-file architectural tasks where bug reproduction requires tracing symbols across 3+ modules without unique function name disclosures in the issue description.

---

## 9. Comprehensive Verification Status

| Verification Category | Command Executed | Result |
|---|---|---|
| **Full Unit Test Suite** | `python3 -m unittest discover -s tests -p "test_*.py"` | **402 / 402 tests passing** (12.41s) |
| **Model Adapter Contract Tests** | `python3 -m unittest tests/test_model_adapter.py` | **19 / 19 tests passing** (0.21s) |
| **Ruff Linter** | `python3 -m ruff check src tests` | **Clean** (0 errors) |
| **Protocol Preflight Validation** | `python3 -m tokenpilot.cli protocol validate <11 protocols>` | **11 / 11 valid** (0 errors) |
| **Historical Evidence Bundles** | `python3 -m tokenpilot.cli verify-evidence <10 bundles>` | **10 / 10 passing** (all 10 checks) |
| **Cloud Billing / External APIs** | Codebase audit | **$0.00 spent** (0 paid API requests) |

---

## 10. Readiness Decision & Operator Instructions

The adapter, diagnostic taxonomy, test harness, and preregistered protocol are **fully verified and ready**.

### Next Operator Action:
To run the live baseline experiment with `qwen2.5-coder:7b`:
```bash
# 1. Download the verified model (approx. 4.7 GB)
ollama pull qwen2.5-coder:7b

# 2. Execute the frozen Stage 9A.1 baseline protocol
python3 -m tokenpilot.cli benchmark --protocol-preset stage9a1-stronger-model-baseline \
  --allow-local-inference \
  --output benchmarks/stage9a1_stronger_model_baseline_report.json \
  --export-evidence benchmarks/evidence/stage9a1_stronger_model_baseline_run
```
TokenPilot is now fully equipped to establish a reliable, high-capability coding baseline.
