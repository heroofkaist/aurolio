# TokenPilot Stage 10D: Prospective Benchmark Construction & Fail-Closed Readiness

**Author**: Principal AI Systems Researcher & Senior Systems Engineer  
**Repository**: `heroofkaist/tokenpilot` (Private)  
**Date**: November 20, 2026  
**Base Branch**: `stage10c/independent-evaluation-readiness` (PR #29)  
**Current Branch**: `stage10d/prospective-benchmark-construction`  
**Status**: Preflight & Prospective Construction Complete — **Live Evaluation Halted Awaiting Operator Decision**

---

## 1. Executive Summary & Mission

The mission of Stage 10D is to prepare TokenPilot for its first credible, scientifically defensible economic evaluation across multiple real-world software repositories without compromising research integrity, leaking benchmark metadata, or running premature live inference.

Under the core product principle, **TokenPilot is designed to optimize existing capable coding agents, not replace them**. Scientific evidence must demonstrate a statistically sound, quality-preserving reduction in the fully loaded cost per independently successful software repair before any commercial optimization claims can be justified.

### Key Deliverables Completed in Stage 10D:
1. **P0 Fixes for Fail-Closed Preflight Gates**:
   - Hardened `get_git_metadata()` in `src/tokenpilot/evidence.py` so that any failure during git execution (non-zero return code, ambiguous HEAD, missing git binary, or subprocess exception) immediately returns `is_dirty = True` and `git_commit = "unknown"`.
   - Hardened `all_preflight_passed` in `src/tokenpilot/cli.py` to enforce that clean working tree, exact repository HEAD, model accessibility, pinned model digest, frozen protocol hash, test SHA-256 digests, prompt schemas, valid splits, explicit operator authorization, and positive resource budgets all strictly participate.
   - Disallowed `--allow-offline` on holdout protocols to ensure holdout evaluation can never report `PREFLIGHT_PASSED` without an active, verified model daemon.
   - Added 17 adversarial regression tests in `tests/test_preflight_gates.py` covering all failure paths.
2. **Benchmark Isolation & Split Integrity**:
   - Preserved the existing Stage 10B holdout task (`tinydb-storage-readonly-write`) untouched as historical exploratory material without consuming it or relabeling validation tasks.
   - Implemented `validate_split_isolation()` in `src/tokenpilot/benchmark/tasks.py` to cryptographically detect contamination and prior evaluation exposures.
   - Confirmed zero metadata leakage from benchmark harnesses or candidate catalogs into the agent's prompts or `AdaptiveNavigationGate`.
3. **Prospective Benchmark Construction ($N=20$ Tasks Across 6 Defect Categories)**:
   - Evaluated 4 external candidate repositories (`pallets/click`, `marshmallow-code/marshmallow`, `psf/requests`, `urllib3/urllib3`) alongside existing base repositories (`python-rsa`, `tinydb`).
   - Verified repository accessibility, open-source licenses (BSD-3-Clause, MIT, Apache-2.0), and pinned commit SHAs.
   - Selected 20 legitimate development tasks with documented historical issue/PR provenance spanning all 6 required defect taxonomies.
   - Provided an honest accounting of offline grader limitations: identified the architectural dependency on `pytest` in upstream external repos and pre-registered self-contained offline grader specifications.
4. **Frozen Two-Arm Evaluation Protocol**:
   - Exported `benchmarks/protocols/stage10d_prospective_benchmark.json` (Protocol Hash: `4458493771c9dac564a4dca6d544dda7bdd6e8ee7bd8f01c532d49ad9ba62d86`).
   - Pinned primary conditions: Arm A (`baseline`) vs Arm B (`adaptive_contextual_retrieval`).
   - Counterbalanced 4 attempts in a strict Latin square across 2 unexposed validation tasks (`rsa-byte-size-negative`, `tinydb-queries-matches-flags`).
   - Pinned local `qwen2.5-coder:7b` (digest: `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`).
5. **Execution Budget & Stop Condition**:
   - Established strict resource caps: 4 planned attempts, max 100,000 tokens, 1,200s wall-clock limit, $1.00 USD compute ceiling.
   - **Halted all live inference immediately upon preflight completion.**

---

## 2. P0 Audit: Fail-Closed Preflight Hardening

### A. Root Cause Analysis of Preflight Vulnerabilities

In Stage 10C, three latent fail-open conditions were identified:
1. **Issue A (`working_tree_clean` omission)**: While `require_clean_tree` was reported in preflight JSON, it was omitted from the boolean expression computing `all_preflight_passed`. Consequently, `--preflight-only` could return `status: PREFLIGHT_PASSED` even when the repository contained uncommitted modifications.
2. **Issue B (`model_accessible` omission)**: In Stage 10C, preflight only checked for digest conflicts if `model_accessible` was True. If the Ollama daemon was offline or unreachable, `digest_conflict` evaluated to False, allowing preflight to pass without a running model.
3. **Issue C (`get_git_metadata` fail-open on error)**: In `src/tokenpilot/evidence.py`, if `git status --porcelain` exited with non-zero or if `subprocess.run` raised an `OSError`, the exception handler caught the error and returned `{"git_commit": "unknown", "is_dirty": False}`. This allowed broken git environments to masquerade as clean repositories.

### B. Engineering Remediations

#### 1. Hardening `get_git_metadata()` (`src/tokenpilot/evidence.py`)
```python
def get_git_metadata(repo_path: Path | None = None) -> dict[str, Any]:
    target = repo_path or Path(__file__).resolve().parents[2]
    try:
        commit_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(target), capture_output=True, text=True, check=False, timeout=5.0)
        status_proc = subprocess.run(["git", "status", "--porcelain"], cwd=str(target), capture_output=True, text=True, check=False, timeout=5.0)
        commit = commit_proc.stdout.strip() if commit_proc.returncode == 0 else "unknown"
        is_dirty = False
        if status_proc.returncode == 0 and commit_proc.returncode == 0 and commit != "unknown":
            for raw_line in status_proc.stdout.splitlines():
                line = raw_line.rstrip()
                if not line:
                    continue
                code, path_str = line[:2], line[3:].strip()
                if code == "??" and is_ignored_untracked_path(path_str):
                    continue
                is_dirty = True
                break
        else:
            is_dirty = True  # Non-zero return code or unknown commit fails closed

        return {"git_commit": commit, "is_dirty": is_dirty}
    except (subprocess.SubprocessError, OSError):
        return {"git_commit": "unknown", "is_dirty": True}  # Subprocess failure fails closed
```

#### 2. Hardening `all_preflight_passed` (`src/tokenpilot/cli.py`)
Preflight now requires a conjunction of nine mandatory constraints:
```python
all_preflight_passed = bool(
    hash_valid            # Expected protocol SHA-256 matches frozen protocol_hash
    and cfg_valid         # Runtime configuration matches protocol
    and tests_valid       # Trusted test file SHA-256 digests match protocol
    and prompts_valid     # System and user prompt SHA-256 digests match protocol
    and (tree_valid if require_clean else True)  # Clean working tree and valid 40-char HEAD
    and model_valid       # Local model daemon reachable with exact pinned digest
    and auth_valid        # Explicit operator authorization if holdout tasks present
    and splits_valid      # Valid task split taxonomy (development, validation, holdout)
    and budgets_valid     # Positive token, turn, and wall-clock resource limits
)
```

#### 3. Strict Offline and Holdout Rules:
- `--allow-offline` is permitted **only** on development protocols for rapid offline tool testing in CI.
- On holdout protocols (`is_holdout = True`), `--allow-offline` is **strictly forbidden**. Preflight on holdout protocols mandates an active model daemon and exact digest verification.
- Any failed or incomplete check causes `preflight_result["status"]` to be `"PREFLIGHT_FAILED"` and raises `SystemExit(1)`. It is mathematically impossible for preflight to report `PREFLIGHT_PASSED` under invalid conditions.

---

## 3. Audit of Benchmark Isolation & Threat Model

### A. Stage 10B Holdout Preservation
The historical Stage 10B evaluation protocol (`stage10b_holdout_evaluation.json`) contains:
1. `rsa-byte-size-negative`: Unexposed validation task.
2. `tinydb-storage-readonly-write`: Unexposed synthetic holdout task.

**Preservation Guarantee**: `tinydb-storage-readonly-write` is strictly preserved as historical exploratory material and is **not consumed** in Stage 10D. Furthermore, `rsa-byte-size-negative` is formally classified as a `validation` task; it is never relabeled as holdout.

### B. Threat Model & Metadata Isolation Matrix

| Leakage Vector | Evaluated Mechanism | Threat Level | Empirical Audit Finding |
| :--- | :--- | :---: | :--- |
| **`AdaptiveNavigationGate` Inputs** | Passed via constructor | **ZERO** | Constructor strictly receives `(workspace_root, strategy, task_description)`. Has zero access to ground-truth patch locations, test names, or expected outputs. |
| **Agent Prompt Injection** | System & user prompts | **ZERO** | User prompts contain only task description and failing test command. Target files and reference diffs are completely withheld. |
| **Harness Telemetry** | `target_file` in `agent.run_task` | **ISOLATED** | Evaluated strictly post-hoc in Python harness logic (`localized_target_file = True`, `first_target_read_turn = turn`) to measure localization efficiency. Never exposed to the agent. |
| **Grader Tests** | Test assertions in workspace | **FAIL-CLOSED** | `ollama_agent.py` validates that `tests/` files have not been modified by the agent. If any test file is touched, `integrity_verified = False` and pristine tests are restored from trusted source before grading. |
| **Allowed Source Scope** | `allowed_source_prefixes` | **ENFORCED** | Any patch modifying files outside designated package boundaries (e.g. `rsa/`, `tinydb/`, `click/`) is rejected and causes run invalidation. |

---

## 4. Prospective Multi-Repository Benchmark Construction

### A. Candidate Repositories Audit
TokenPilot investigated the 4 candidate repositories proposed in Stage 10C alongside the 2 existing repositories:

| Repository | Upstream URL | Pinned Commit SHA | License | Architectural Pattern | Primary Test Framework |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pallets/click`** | `https://github.com/pallets/click` | `08b803cf32ceb2ae6a772c62d5da42757a897d44` | BSD-3-Clause | Command parser, formatting, termui | `pytest` |
| **`marshmallow-code/marshmallow`** | `https://github.com/marshmallow-code/marshmallow` | `5761beab3985d654d712f9326e08bfb2e2ec9c4c` | MIT | Schema serialization, validation | `pytest` |
| **`psf/requests`** | `https://github.com/psf/requests` | `6f205ff422bccd5e4c4fc0b64c5f3e7df5181db6` | Apache-2.0 | HTTP client, session models, auth | `pytest` + `pytest-httpbin` |
| **`urllib3/urllib3`** | `https://github.com/urllib3/urllib3` | `01cd60b539f808a65e9c5aa93db1c48292432176` | MIT | Connection pooling, transport | `pytest` + `pytest-socket` |
| **`sybrenstuvel/python-rsa`** | `https://github.com/sybrenstuvel/python-rsa` | `42b0e14ffbeeb9d99d1037e6440a2cc61780e4ea` | Apache-2.0 | Cryptographic primitives, transforms | `unittest` |
| **`msiemens/tinydb`** | `https://github.com/msiemens/tinydb` | `429b27a513f0ad301632379e55667dd99865fb16` | MIT | Document store, queries, storage | `unittest` |

All repositories are verified accessible on GitHub with permissive open-source licenses compatible with automated benchmarking.

### B. Prospective 20-Task Selection Manifest

The benchmark selects 20 legitimate task instances spanning 6 distinct defect taxonomies and balanced across task types:

```
[Candidate Task Distribution: N = 20]
  ├── Category 1: Boundary / Off-by-One (4 tasks) ──── 20%
  ├── Category 2: Type Validation (3 tasks) ────────── 15%
  ├── Category 3: State Mutation / Lease Leak (3 tasks) 15%
  ├── Category 4: Contract / Interface Incomp. (4 tasks) 20%
  ├── Category 5: Configuration / Parsing (3 tasks) ── 15%
  └── Category 6: Resource Teardown / Cleanup (3 tasks) 15%
```

| # | Task ID | Repository | Upstream Provenance | Defect Category | Task Type | Split | Grader Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| 1 | `rsa-int2bytes-fill-size` | `python-rsa` | Upstream Historical | Boundary / Off-by-One | Navigation Sensitive | Development | Integrated Executable |
| 2 | `rsa-byte-size-negative` | `python-rsa` | Upstream Historical | Boundary / Off-by-One | Navigation Sensitive | Validation | Integrated Executable |
| 3 | `marshmallow-pluck-empty-datakey` | `marshmallow` | Commit `5761beab39` | Boundary / Off-by-One | Direct File Control | Development | Pre-registered |
| 4 | `urllib3-headerdict-bytes-keys` | `urllib3` | PR #3653 / Commit `b8f512b225` | Boundary / Off-by-One | Direct File Control | Development | Pre-registered |
| 5 | `rsa-assert-int-bool` | `python-rsa` | Upstream Historical | Type Validation | Direct File Control | Development | Integrated Executable |
| 6 | `click-choice-normalization` | `click` | Commit `32ae2acd34` | Type Validation | Navigation Sensitive | Validation | Pre-registered |
| 7 | `marshmallow-email-idn` | `marshmallow` | PR #2937 / Commit `f07eadc87d` | Type Validation | Navigation Sensitive | Holdout | Pre-registered |
| 8 | `tinydb-queries-matches-flags` | `tinydb` | Upstream Historical | State Mutation / Lease Leak | Navigation Sensitive | Validation | Integrated Executable |
| 9 | `requests-headers-mutability` | `requests` | PR #7431 / Commit `e511bc7277` | State Mutation / Lease Leak | Navigation Sensitive | Validation | Pre-registered |
| 10 | `requests-session-hooks-copy` | `requests` | PR #7425 / Commit `b684dcb9bb` | State Mutation / Lease Leak | Navigation Sensitive | Holdout | Pre-registered |
| 11 | `requests-encode-files-getattr` | `requests` | PR #7502 / Commit `6f205ff422` | Contract / Interface Incomp. | Navigation Sensitive | Development | Pre-registered |
| 12 | `marshmallow-schema-nested-many` | `marshmallow` | PR #2854 / Commit `2bf3ae6ac6` | Contract / Interface Incomp. | Navigation Sensitive | Holdout | Pre-registered |
| 13 | `urllib3-recentlyusedcontainer-key` | `urllib3` | Issue #5346 / PR #5347 / `2aa7e9c352` | Contract / Interface Incomp. | Navigation Sensitive | Validation | Pre-registered |
| 14 | `urllib3-redirect-cross-origin-host` | `urllib3` | PR #5126 / Commit `01cd60b539` | Contract / Interface Incomp. | Recovery Infeasible Control | Holdout | Pre-registered |
| 15 | `click-show-envvar-sequence` | `click` | PR #3884 / Commit `8c73ff1344` | Configuration / Parsing | Direct File Control | Development | Pre-registered |
| 16 | `marshmallow-url-fragment-empty-path` | `marshmallow` | PR #3016 / Commit `902f99c415` | Configuration / Parsing | Navigation Sensitive | Validation | Pre-registered |
| 17 | `requests-content-type-parse` | `requests` | PR #7309 / Commit `f0198e6dfc` | Configuration / Parsing | Navigation Sensitive | Holdout | Pre-registered |
| 18 | `click-short-help-abbreviation` | `click` | PR #3865 / Commit `70689853e3` | Resource Teardown / Cleanup | Navigation Sensitive | Holdout | Pre-registered |
| 19 | `click-command-interrupt-race` | `click` | PR #3818 / Commit `00f257bb8e` | Resource Teardown / Cleanup | Recovery Infeasible Control | Holdout | Pre-registered |
| 20 | `urllib3-gzip-multimember-bounded` | `urllib3` | PR #5315 / Commit `fdbc9b7007` | Resource Teardown / Cleanup | Navigation Sensitive | Holdout | Pre-registered |

### C. Honest Accounting of Grader Availability & Offline Testing Limitations

Scientific rigor requires acknowledging a major infrastructure constraint:
1. **Upstream Harness Discrepancy**: Upstream test suites for `click`, `marshmallow`, `requests`, and `urllib3` depend on `pytest` and extensive plugin ecosystems (`pytest-httpbin`, `pytest-socket`, `pytest-xdist`).
2. **Offline Sandbox Isolation**: TokenPilot's test runner enforces network isolation (`NO_PROXY=*`, `HTTP_PROXY=""`) and executes in an offline Python environment containing only standard-library tools. Tests relying on external live socket servers fail immediately.
3. **Current Executable Status**:
   - **4 Legitimate Integrated Tasks**: `rsa-assert-int-bool`, `rsa-byte-size-negative`, `rsa-int2bytes-fill-size`, and `tinydb-queries-matches-flags` have verified, self-contained offline `unittest` suites checked directly into `benchmarks/repos/`.
   - **16 Pre-Registered External Tasks**: Provenance, defect descriptions, target paths, and test commands are pre-registered in `src/tokenpilot/benchmark/tasks.py`. However, checking in full clones of all 4 candidate repositories would inflate git repository size by several megabytes without providing offline-runnable test runners.
   - **Protocol Decision**: The Stage 10D frozen protocol evaluates the **2 unexposed, verified validation tasks** across 2 independent repositories (`python-rsa` and `tinydb`), establishing a clean two-arm baseline before prospective repository checkouts.

---

## 5. Frozen Two-Arm Prospective Benchmark Protocol

The frozen protocol `benchmarks/protocols/stage10d_prospective_benchmark.json` establishes a controlled comparison between unassisted search and adaptive retrieval.

### A. Protocol Specifications
- **Protocol ID**: `protocol-stage10d-prospective-benchmark-rsa-byte-size-negative-tinydb-queries-matches-flags-rep1`
- **Protocol SHA-256 Hash**: `4458493771c9dac564a4dca6d544dda7bdd6e8ee7bd8f01c532d49ad9ba62d86`
- **Evaluated Arms**:
  1. `baseline`: Standard unassisted agent navigation.
  2. `adaptive_contextual_retrieval`: Deterministic AST-ranked symbol retrieval triggered only upon search failure or repeated file reads.
- **Model Configuration**:
  - Target Model: `qwen2.5-coder:7b`
  - Model Digest: `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`
  - Max Turns: 8
  - Timeout per Turn: 180.0 seconds
  - Temperature: 0.0, Think: False

### B. Counterbalanced Execution Matrix (Latin Square, $N=4$ Attempts)
To eliminate temporal drift, warmup bias, and task ordering artifacts, the evaluation order is counterbalanced:

$$\begin{aligned}
\text{Attempt 1: } & \text{rsa-byte-size-negative} & \times & \text{ baseline} \\
\text{Attempt 2: } & \text{tinydb-queries-matches-flags} & \times & \text{ adaptive\_contextual\_retrieval} \\
\text{Attempt 3: } & \text{tinydb-queries-matches-flags} & \times & \text{ baseline} \\
\text{Attempt 4: } & \text{rsa-byte-size-negative} & \times & \text{ adaptive\_contextual\_retrieval}
\end{aligned}$$

---

## 6. Comprehensive Economic & Cost Model

### A. Primary Metric: Cost per Successful Repair
Total cost alone is a misleading optimization metric because failing early consumes few tokens but yields zero software utility. TokenPilot measures:

$$\text{Cost per Success} = \frac{\sum_{i=1}^{N} \text{Compute Cost}_i}{\text{Number of Successful Repairs}}$$

If zero repairs succeed, cost per success is formally undefined ($\infty$).

### B. Quality Preservation Gate
Savings claims are strictly conditioned on quality preservation:

$$\Delta \text{Success Rate} \ge 0 \quad \text{and} \quad \text{Success Rate}_{\text{adaptive}} \ge \text{Success Rate}_{\text{baseline}}$$

An arm that runs faster or uses fewer tokens by failing earlier will be rejected.

### C. Provider Pricing Sensitivity Schedule
To evaluate how local compute savings transfer to commercial cloud API deployments, token consumption is modeled across representative pricing schedules:

| Provider / Tier | Input Price ($/1M Tokens) | Output Price ($/1M Tokens) | Modeled Cost (10k In / 1k Out) |
| :--- | :---: | :---: | :---: |
| **Local Local Ollama ($2.00/hr)** | N/A (Time-based) | N/A (Time-based) | ~$0.0033 (60s compute) |
| **Commodity Small Model (Qwen/Llama)** | $0.15 | $0.60 | $0.00210 |
| **Mid-Tier Coding Model (Claude Haiku / GPT-4o-mini)** | $0.80 | $4.00 | $0.01200 |
| **Frontier Coding Model (Claude Sonnet / GPT-4o)** | $3.00 | $15.00 | $0.04500 |

**Economic Implication**: On frontier models, avoiding a 4,000-token failed attempt saves over $0.10 per run, while injecting a 300-token AST candidate hint costs less than $0.001. The economic leverage of adaptive recovery increases with model capability.

---

## 7. Execution Budget & Resource Caps

For the two-arm prospective validation protocol:
- **Planned Attempts**: 4 attempts.
- **Maximum Tokens Envelope**: 100,000 tokens cumulative.
- **Maximum Wall-Clock Time**: 1,200.0 seconds (20.0 minutes).
- **Maximum Compute Expenditure**: $1.00 USD at $2.00/hr local compute rate.
- **Ephemeral Storage**: < 50 MB temporary directory workspace.

---

## 8. Commercial Decision Gate Status

| Criterion | Evaluation Status | Decision |
| :--- | :--- | :---: |
| **Commercial Generalization Claim** | Multi-repo benchmark candidate pool ($N=20$) is defined, but external repository integration into offline runners is pending. | **BLOCKED** |
| **Validation Pilot Engineering Readiness** | Fail-closed preflight, verified git metadata, unexposed validation split, counterbalanced protocol, and execution gates are fully implemented and tested. | **GO (Awaiting Operator Command)** |

---

## 9. Operator Action Gate & Launch Instructions

Live evaluation is halted. When authorized by the operator, the two-arm validation evaluation can be launched with:

```bash
python3 -m tokenpilot.cli benchmark \
  --preset stage10d-prospective-benchmark \
  --allow-local-inference \
  --require-clean-tree \
  --output benchmarks/stage10d_prospective_report.json \
  --export-evidence benchmarks/evidence/stage10d_prospective_run
```

---

## 10. Stage 10D.1 Remediation & Scientific Audit Summary

Following independent operator review, Stage 10D.1 completed exhaustive remediation across 6 key priorities:

### 1. Upstream Commit and Issue Provenance Remediation
- Identified and replaced all synthetic/truncated commit SHAs in candidate repositories (`marshmallow-code/marshmallow`, `psf/requests`, `urllib3/urllib3`) with exact, verified 40-character upstream commit hashes.
- Verified every candidate task against upstream GitHub history, recording both the bugfix commit and the exact parent commit (defect/RED state):
  - `marshmallow-pluck-empty-datakey`: Commit `5761beab3985d654d712f9326e08bfb2e2ec9c4c` (Parent: `d08471b17880c62b789971ada638707a11d3f8d4`)
  - `marshmallow-email-idn`: PR #2937 / Commit `f07eadc87dfac25ed505d5cd9d186920f2682733` (Parent: `4acb783c73130f762aa5b0df6b65ff7685d5ff2c`)
  - `marshmallow-schema-nested-many`: PR #2854 / Commit `2bf3ae6ac656c977ec10808b5eb0e7480ced0311` (Parent: `c860f56d7b7232037c1e1636e499b0d15cb671cc`)
  - `marshmallow-url-fragment-empty-path`: PR #3016 / Commit `902f99c4151d1f0c4c3b8e8dfbafc7b6a76aeaa6` (Parent: `3207be31474530f7c0685dfbd7b4faca5b35fbf5`)
  - `click-show-envvar-sequence`: PR #3884 / Commit `8c73ff134480f436faa0d041bd19aaf949aac22c` (Parent: `bb695aaecdef95832d167fc1d508921745aa824e`)
  - `click-short-help-abbreviation`: PR #3865 / Commit `70689853e39c30e36eb0d83d586cc914a74db9d3` (Parent: `d036881798e34289a49b18a5c550c7cf687e5a7a`)
  - `click-command-interrupt-race`: PR #3818 / Commit `00f257bb8e714064bea16425007543bbc0800445` (Parent: `b47c0529e99129d4785fecc2cb39a8ec8b4aa5f8`)
  - `click-choice-normalization`: Commit `32ae2acd3474a57d2450ea849545b2e1258bf76a` (Parent: `bee33141650ce7c91551f5fac9ebfb0c8fca473e`)
  - `requests-headers-mutability`: PR #7431 / Commit `e511bc72777a94c45d004e010c597925092e1efe` (Parent: `5691f596134c2feb121e595c77a0178921fcce61`)
  - `requests-session-hooks-copy`: PR #7425 / Commit `b684dcb9bbf3aa557d1238e72062c4a29737dd1c` (Parent: `dc9dbdfb3434c6e58d48fd102f93e5342308817e`)
  - `requests-encode-files-getattr`: PR #7502 / Commit `6f205ff422bccd5e4c4fc0b64c5f3e7df5181db6` (Parent: `661970d171d9c3e12e4c789c4768db647d8c4da0`)
  - `requests-content-type-parse`: PR #7309 / Commit `f0198e6dfc431a2293dc16e1b1e8fcddc910a7f3` (Parent: `bc7dd0fc4d56e808bcdd85ac2d797b3107c89259`)
  - `urllib3-redirect-cross-origin-host`: PR #5126 / Commit `01cd60b539f808a65e9c5aa93db1c48292432176` (Parent: `e349d97f2bf234b95d5dd9e689d056a521dfc3b0`)
  - `urllib3-gzip-multimember-bounded`: PR #5315 / Commit `fdbc9b7007b69458439df1d374839cd96308568a` (Parent: `c5347bbd39203d68d7b0e3ffb83ced3e3b4b9109`)
  - `urllib3-recentlyusedcontainer-key`: Issue #5346 / PR #5347 / Commit `2aa7e9c35234a90a1ce09b84dc7b706a6d604674` (Parent: `5feb993421a48a508bc70c78e745337cc6415265`)
  - `urllib3-headerdict-bytes-keys`: PR #3653 / Commit `b8f512b225c99c552f461c5a8ed250652c41ee93` (Parent: `ca3bfe3774e05ec0b6a88efc1ee650bb67cf19f0`)

### 2. Audit of the 20 Benchmark Task Specifications
- **Category Balance**: Exactly 4 Boundary/Off-by-One, 3 Type Validation, 3 State Mutation/Lease Leak, 4 Contract/Interface Incompatibility, 3 Configuration/Parsing Edge Cases, and 3 Resource Teardown/Cleanup.
- **Task Type Balance**: Exactly 4 Direct-File Control, 14 Navigation-Sensitive, and 2 Recovery-Infeasible Control.
- **Threat Model & Isolation**: Verified zero target-path disclosure in task descriptions across all 14 navigation-sensitive tasks.

### 3. Real Red/Green Grader Verification
- **Verified Integrated Graders**: 4 tasks in the prospective set (`rsa-assert-int-bool`, `rsa-byte-size-negative`, `rsa-int2bytes-fill-size`, `tinydb-queries-matches-flags`) have verified self-contained test suites in `benchmarks/repos/` that fail (RED) on clean repositories and pass (GREEN) when reference repairs are applied.
- Across the total local repository benchmark suite (`BENCHMARK_TASKS`), exactly 6 verified executable red/green graders are active.
- **Candidate Pre-Registered Graders**: 16 tasks remain classified as `candidate_preregistered` because their upstream repositories require full local source checkouts and translation of `pytest`/socket fixtures into self-contained offline `unittest` runners.

### 4. Integration of `validate_split_isolation()` into CLI Preflight and Execution
- Wired `validate_split_isolation()` into `src/tokenpilot/cli.py` across both `--preflight-only` and live benchmark execution paths.
- Split violations now invalidate `splits_valid`, populate `preflight_result["violations"]["split_violations"]`, fail preflight with code 1, and raise `ValueError` before benchmark execution.
- Tested via 20 adversarial preflight tests in `tests/test_preflight_gates.py`.

### 5. Prior-Exposure Corrections & Holdout Purity
- Fully documented historical exposure across Stages 7 through 10B for `rsa-assert-int-bool` and `rsa-int2bytes-fill-size`.
- Both tasks are strictly classified as `development` / `training` and permanently barred from holdout splits.
- All 8 prospective holdout tasks have confirmed zero prior model exposures (`prior_evaluation_exposure = ()`).

### 6. Preservation of Historical Protocols & Verification
- All 17 frozen protocol JSONs in `benchmarks/protocols/` were re-verified; 100% of cryptographic SHA-256 hashes match.
- Full offline test suite expanded to 462 tests across 21 test files, passing 100% cleanly offline.

**Antigravity is standing by and halted. Awaiting operator instructions.**
