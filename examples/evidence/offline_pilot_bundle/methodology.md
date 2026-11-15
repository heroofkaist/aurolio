# TokenPilot Verifiable Benchmark Methodology & Epistemological Audit Trail

**Bundle Identifier:** `offline-pilot-qwen3-4b-rsa-holdout`  
**Schema Version:** `tokenpilot-evidence-v1`  
**Target Model:** `qwen3:4b`  
**Benchmark Repository:** `python-rsa` (`42b0e14ffbee`)  
**Benchmark Mode:** `independent_benchmark` (Holdout Sealed: `True`)  
**Local Compute Rate:** `$2.00 / hour`  

---

## 1. Scientific Protocol & Paired Evaluation

- **Target Agent Configuration**: Evaluated model, prompts, tool definitions, temperature (0.0), and timeout bounds remain strictly identical across all paired condition arms.
- **Alternating Trial Ordering**: Trials alternate execution order across repetitions (e.g. `baseline -> static -> tokenpilot` followed by `tokenpilot -> static -> baseline`) to prevent systemic bias from hardware thermal throttling, OS caching, or model warm-up.
- **Independent Test Grading**: Task success is evaluated via independent subprocess test execution on clean, untampered workspace checkouts. An agent cannot declare itself successful; tests must pass and source modifications must be verified.

## 2. Split Disjointness & Holdout Isolation

- **Training Split**: Tasks used to generate baseline agent execution traces and tool telemetry.
- **Validation Split**: Tasks used to benchmark competing optimization candidates against baseline and static indices.
- **Holdout Split**: Tasks strictly held out for final evaluation. The optimizer must commit to its decision (or choose NO CHANGE) prior to holdout evaluation.
- **Sealed Holdout Rule**: An independent benchmark requires non-empty, pairwise disjoint splits across train, validation, and holdout. Any run with overlapping tasks or single-task scope is labeled `smoke-only` and is disqualified from claiming generalizable savings.

## 3. Economic Accounting & Cost Per Solved Task

- **All Attempts Counted**: Failed attempts and timeouts are never discarded or dropped from token or cost totals. Dropping failed runs to compute synthetic savings is strictly rejected.
- **Cost Per Successful Task**: Formulated as `total_compute_cost / tasks_passed` when `tasks_passed > 0`. If `tasks_passed == 0`, the metric is strictly undefined (`null`).
- **Full Variant Lifecycle**: Net savings subtracts all upstream optimization overhead: research trace collection, LLM researcher inference calls, validation candidate screenings, and rejected proposal evaluations.
- **Local Compute vs External Billing**: Local Ollama runs record `$0.00` in external API billing. Costs are derived strictly from wall-clock duration at the declared local compute rate. Fictional cloud API cost savings are prohibited.

## 4. Epistemological Scope & Cryptographic Boundaries

> [!IMPORTANT]
> **What Cryptographic Checksums Prove**:
> SHA-256 checksums and manifest hashes establish **tamper-evidence** and **internal mathematical consistency**. They guarantee that the bundle files have not been modified post-export, that all reported summary metrics match the exact sum of individual run logs, and that candidate hashes match canonical parameters.

> [!WARNING]
> **What Cryptographic Checksums DO NOT Prove**:
> Checksums do not cryptographically prove that a physical local GPU or silicon chip executed the inference calls (as would a hardware enclave attestation or zero-knowledge proof of execution). Furthermore, benchmark results on a single repository do not establish universal commercial savings across arbitrary software projects.

## 5. Privacy, Redaction & Security Controls

- **No Private Reasoning Leaks**: Private model chain-of-thought (`<think>` blocks or internal reasoning) is never serialized into run records.
- **No Credentials or Secrets**: Evidence bundles contain zero API keys, auth tokens, or private credentials.
- **Bounded Workspace Scope**: Source modifications are strictly bounded to allowed source module prefixes; test directories are read-only and verified via manifest comparison.

---
*Generated automatically by TokenPilot Evidence Exporter.*
