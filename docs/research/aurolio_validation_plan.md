# Aurolio research-to-product validation plan

Research plan. This plan inherits the original TokenPilot research hypothesis; it is not a declaration of novelty, a successful replication, or a production savings claim.

## Research lineage and claims

The original internal research notes identify environment evolution (EnvOpt), harness/context optimization (Agency), experience adaptation (Evolver), evidence-linked memory (WikiTrace), and harness optimization baselines (Airbnb PRISM/BetterHarness). These are research leads, not reproduced results. Bibliographic metadata was checked on 2026-12-01 and attribution is now public in [research_foundation.md](research_foundation.md) and [method_provenance.md](method_provenance.md). Licenses, experimental protocols, baseline implementations, and effect sizes must still be independently checked before replication. No third-party implementation is claimed to be incorporated by this plan. Keep paper results out of promotional copy and never present them as Aurolio results.

## Hypothesis and economics

Aurolio optimizes existing agents rather than training a replacement model. The current narrow hypothesis is that triggered, deterministic, bounded navigation recovery can improve cost per successful repair on otherwise equivalent agents. The broader hypothesis is that a workload-dependent gate can choose among no change, cheap retrieval, context/environment optimization and validated learned experience. Neither hypothesis is established.

For N tasks, compare all costs: setup, indexing, training, storage, optimizer calls, cache writes/reads, uncached input/output, tool charges, runtime, retries, failures and recovery. Report total cost, success rate, cost per success (undefined when no tasks succeed), latency and amortization sensitivity separately. Local compute estimates must not be called API invoices.

## Release gates

1. Stage 10E: freeze the source commit, verify all upstream commit/parent pairs against upstream repositories, integrate the remaining 16 candidate graders with isolated dependencies, and demonstrate RED assertion failure and GREEN success plus relevant regression checks. The initial catalog had four executable tasks and 16 registered candidates. See the current status below.
2. Use development and validation tasks only for algorithm changes. Preserve all prior exposure records. Keep the prospective holdout tasks sealed until all graders and protocol are verified, and never tune using sealed results.
3. Compare paired identical-agent conditions: baseline, minimal error hint, cheap lexical retrieval, contextual retrieval and (if faithfully implemented) literature baselines. Include clean-navigation negative controls and tasks where recovery cannot help. Fix the tool schema and prompt parity. Predefine seeds, repetition counts, time and spending budgets, exclusions and analysis rules before execution.
4. Measure paired task outcomes, total cost and cost per success; include failed runs and overhead. Report confidence intervals via task-level paired resampling, stratify by repository and defect class, and report absolute numbers. No claims from a small development pilot or synthetic fixtures. Evaluate cheap retrieval against AST retrieval; remove expensive complexity that does not improve quality-adjusted cost.
5. Validate model generalization with at least one stronger coding agent and provider-reported usage, separately authorized by the operator. Compare cache-aware costs under documented rates; subscription quotas are not equivalent to cash savings.
6. Productize only after evidence: stable event/adapter interfaces, bounded repository index, safe isolation, reproducible install and CLI, and a small consenting pilot. The product remains private; do not auto-publish, merge, spend API credits, download models or run holdout inference without authorization.

## Evidence boundaries

Historical protocols, evidence schemas, paths and hashes are immutable. The distribution and new CLI use Aurolio; legacy Python imports and entry point remain to keep the historical artifacts reproducible. New behavior requires new protocol versions. Stage 10B's four-task development pilot is exploratory and comparison-ineligible; it is not a claim of net savings. Stage 10D's frozen executable protocol covers two validation tasks, not the full prospective set.

The release decision is based on measured quality-preserving net benefit, not number of tests or features. A proposed target is at least 15% lower cost per success with a defensible non-inferiority criterion for success rate and uncertainty bounds, to be finalized before holdout execution.

## Progress assessment on November 25, 2026

Aurolio has a working research prototype with an economic gate for workload selection and triggered navigation recovery in the Ollama coding harness. The prototype can abstain from optimization. Product validation across independent tasks, repositories, and agents remains pending.

| Local pilot | Baseline repairs | Adaptive repairs | Modeled compute per successful repair | Baseline to adaptive total tokens |
| --- | --- | --- | --- | --- |
| Stage 10A | 1/2 | 2/2 | about 15.8% lower | 6,605 to 10,453 |
| Stage 10B | 1/4 | 2/4 | about 20.4% lower | 38,861 to 39,926 |

The comparison uses each task as the unit. Recalculation from raw runs at the configured rate of $2 per hour reproduces both directional effects. Stage 10B spent about 59.1% more total modeled compute, from $0.01541 to $0.02452. The additional success in both pilots is the same repeatedly evaluated Python-RSA task. On the TinyDB query task, adaptive recovery located the target but yielded no successful repair. Stage 10B also used a dirty working tree. These experiments are exploratory and their bundles mark the comparisons ineligible for independent savings claims. [Stage 10A runs](../../benchmarks/evidence/stage10a_adaptive_recovery_run/runs.jsonl), [Stage 10B runs](../../benchmarks/evidence/stage10b_development_run/runs.jsonl), [Stage 10B manifest](../../benchmarks/evidence/stage10b_development_run/manifest.json)

## Benchmark and accounting corrections

The [prospective grader audit](stage10e_prospective_graders.md) records the two retired Requests specifications, their validation replacement, and eight verified development and validation graders. Seven holdout candidates are pending independent verification. Stage 10D's frozen two-task protocol can be used for a validation smoke run. Stage 10B exposure on its TinyDB task rules out treating that run as an untouched comparison.

The evidence verifier now removes gate runtime already recorded in treatment wall time from incremental optimization overhead. New evidence exports account for measured artifact preparation in each arm and incremental optimization overhead in the selected treatment. The runner rejects unbounded protocols before execution. A positive net savings claim requires positive modeled compute savings alongside positive net token savings. The primary release metric remains cost per independently verified success with a predefined quality non-inferiority margin.

The original objective remains open. The next evidence gate is a frozen paired comparison that includes no intervention, a cheap retrieval control, and adaptive retrieval. It needs independent tasks, repeated attempts, accounting for failures and setup costs, and uncertainty on both success rate and cost per success.

Methodological reference for the evidence appraisal. [Kassis, Agarwal, He, Patel and Brueckner, Scientific Agent Skills, 2026](https://doi.org/10.48550/arXiv.2609.00065)
