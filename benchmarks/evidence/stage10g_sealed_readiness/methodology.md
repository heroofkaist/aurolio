# TokenPilot Verifiable Benchmark Methodology & Epistemological Audit Trail

**Bundle Identifier:** `evidence-20261125T082455Z-qwen2.5-coder-7b`  
**Schema Version:** `tokenpilot-evidence-v1`  
**Data Origin Classification:** `observed_local`  
**Target Model:** `qwen2.5-coder:7b`  
**Benchmark Repository:** `multi-repo (click, marshmallow, requests, urllib3)` (`b47c0529e991`)  
**Benchmark Mode:** `independent_benchmark` (Holdout Sealed: `True`)  
**Local Compute Rate:** `$2.00 / hour`  

---

## 1. Data Origin Classification & Evidence Tiers

- `synthetic_fixture`: Deterministic simulated run logs or synthetic fixtures for schema testing and verifier validation. Does not represent actual model execution.
- `observed_local`: Local model inference executed on macOS/Linux workstation. Self-reported telemetry; does not provide cryptographic hardware attestation.
- `externally_attested`: Reserved for future schema versions with hardware enclave / independent cryptographic attestation. Rejected in schema v1.

## 2. Scientific Protocol & Paired Evaluation

- **Target Agent Configuration**: Evaluated model, prompts, tool definitions, temperature (0.0), and timeout bounds remain strictly identical across all paired condition arms.
- **Timeout Scope**: Configured `timeout_seconds` specifies the per-request HTTP timeout for each Ollama `/api/chat` call (per-request socket timeout), not a cumulative task wall-clock timeout.
- **Alternating Trial Ordering**: Trials alternate execution order across repetitions (e.g. `baseline -> static -> tokenpilot` followed by `tokenpilot -> static -> baseline`) to prevent systemic bias from hardware thermal throttling, OS caching, or model warm-up.
- **Independent Test Grading**: Task success is evaluated via independent subprocess test execution on clean, untampered workspace checkouts. An agent cannot declare itself successful; tests must pass and source modifications must be verified.

## 3. Split Disjointness & Holdout Isolation

- **Training Split**: Tasks used to generate baseline agent execution traces and tool telemetry.
- **Validation Split**: Tasks used to benchmark competing optimization candidates against baseline and static indices.
- **Holdout Split**: Tasks strictly held out for final evaluation. The optimizer must commit to its decision (or choose NO CHANGE) prior to holdout evaluation.
- **Sealed Holdout Rule**: An independent benchmark requires non-empty, pairwise disjoint splits across train, validation, and holdout. Any run with overlapping tasks or single-task scope is labeled `smoke_only` and is disqualified from claiming generalizable savings.

## 4. Benchmark Task & Test Provenance

- **Upstream Baseline**: multi-repo (click, marshmallow, requests, urllib3) upstream commit `b47c0529e991`.
- **Evaluation Test Scope**: Benchmark evaluation tests contain targeted regression assertions and defect reproductions that may extend or differ from the raw upstream checkout to ensure automated, reproducible grading.

## 5. Economic Accounting & Denominator Integrity

- **All Attempts Counted**: Failed attempts and timeouts are never discarded or dropped from token or cost totals. Dropping failed runs to compute synthetic savings is strictly rejected.
- **Cost Per Successful Task**: Formulated as `total_compute_cost / tasks_passed` when `tasks_passed > 0`. If `tasks_passed == 0`, the metric is strictly undefined (`null`).
- **Full Variant Lifecycle**: Net savings subtracts all upstream optimization overhead: research trace collection, LLM researcher inference calls, validation candidate screenings, and rejected proposal evaluations.
- **Local Compute vs External Billing**: Local Ollama runs record `$0.00` in external API billing. Costs are derived strictly from wall-clock duration at the declared local compute rate. Fictional cloud API cost savings are prohibited.

## 6. Epistemological Scope & Cryptographic Boundaries

> [!IMPORTANT]
> **What Cryptographic Checksums Prove**:
> SHA-256 checksums and manifest hashes establish **tamper-evidence** and **internal mathematical consistency**. They guarantee that the bundle files have not been modified post-export, that all reported summary metrics match the exact sum of individual run logs, that candidate hashes match canonical parameters, and that no scheduled attempt was omitted.

> [!WARNING]
> **What Cryptographic Checksums DO NOT Prove**:
> Checksums do not cryptographically prove that a physical local GPU or silicon chip executed the inference calls (as would a hardware enclave attestation or zero-knowledge proof of execution).
> Furthermore, completeness relative to a frozen attempt matrix proves that no scheduled run in this declared execution was omitted, but does NOT prove that the author disclosed every separate preliminary probe, failed heuristic attempt, or exploratory iteration ever performed (publication / survivorship bias).
> A declared attempt matrix in the manifest is NOT a genuine preregistration unless the experiment plan was frozen before execution and has a verifiable external commitment.

## 7. Privacy, Redaction & Secret Scanning Scope

- **No Private Reasoning Leaks**: Private model chain-of-thought (internal thinking blocks or private reasoning) is never serialized into run records.
- **Best-Effort Secret Detection**: Automated audits scan bundle text files for known credential formats and private key headers. This scanning constitutes best-effort pattern detection rather than a mathematical guarantee that no proprietary or confidential information exists within natural language fields.
- **Bounded Workspace Scope**: Source modifications are strictly bounded to allowed source module prefixes; test directories are read-only and verified via manifest comparison.

## 8. Process Isolation & Workstation Execution Boundaries

- **macOS Process Isolation Limitations**: On macOS and uncontainerized local workstations, agent tool execution operates under standard POSIX process boundaries without Linux kernel cgroups, seccomp filters, or container virtualization.
- **Application-Level Confinement**: Directory confinement is enforced by `CodingToolExecutor`: strict path canonicalization (`resolve()`), directory root prefix containment, symlink rejection, and allowlisted source directory prefixes (`allowed_source_prefixes`).
- **Test Integrity & Immutable Grading**: Test directories are verified against trusted source fixtures or restored prior to grading to prevent agent modification from falsifying results.
- **Production Hardening Guidance**: In untrusted multi-tenant or production environments, evaluation must execute inside ephemeral containerized sandboxes or microVMs with read-only root filesystems and restricted outbound networking.

---
*Generated automatically by TokenPilot Evidence Exporter.*
