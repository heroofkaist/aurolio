# Aurolio research-to-product validation plan

Private research notes. This plan inherits the original TokenPilot research hypothesis; it is not a declaration of novelty, a successful replication, or a production savings claim.

## Research lineage and claims

The original internal research notes identify environment evolution (EnvOpt), harness/context optimization (Agency), experience adaptation (Evolver), evidence-linked memory (WikiTrace), and harness optimization baselines (Airbnb PRISM/BetterHarness). These are research leads, not automatically validated bibliographic claims or reproduced results. The exact source metadata, licenses, experimental protocols, baseline implementations, and effect sizes must be independently checked before external citation or replication. No third-party implementation is claimed to be incorporated by this plan. Keep research attribution in private research documentation, not promotional README copy.

## Hypothesis and economics

Aurolio optimizes existing agents rather than training a replacement model. The current narrow hypothesis is that triggered, deterministic, bounded navigation recovery can improve cost per successful repair on otherwise equivalent agents. The broader hypothesis is that a workload-dependent gate can choose among no change, cheap retrieval, context/environment optimization and validated learned experience. Neither hypothesis is established.

For N tasks, compare all costs: setup, indexing, training, storage, optimizer calls, cache writes/reads, uncached input/output, tool charges, runtime, retries, failures and recovery. Report total cost, success rate, cost per success (undefined when no tasks succeed), latency and amortization sensitivity separately. Local compute estimates must not be called API invoices.

## Release gates

1. Stage 10E: freeze the source commit, verify all upstream commit/parent pairs against upstream repositories, integrate the remaining 16 candidate graders with isolated dependencies, and demonstrate RED assertion failure and GREEN success plus relevant regression checks. Current prospective set: four executable tasks and 16 registered candidates; do not represent this as 20 completed benchmarks.
2. Use development and validation tasks only for algorithm changes. Preserve all prior exposure records. Keep the eight prospective holdout tasks sealed until all graders and protocol are verified, and never tune using sealed results.
3. Compare paired identical-agent conditions: baseline, minimal error hint, cheap lexical retrieval, contextual retrieval and (if faithfully implemented) literature baselines. Include clean-navigation negative controls and tasks where recovery cannot help. Fix the tool schema and prompt parity. Predefine seeds, repetition counts, time and spending budgets, exclusions and analysis rules before execution.
4. Measure paired task outcomes, total cost and cost per success; include failed runs and overhead. Report confidence intervals via task-level paired resampling, stratify by repository and defect class, and report absolute numbers. No claims from a small development pilot or synthetic fixtures. Evaluate cheap retrieval against AST retrieval; remove expensive complexity that does not improve quality-adjusted cost.
5. Validate model generalization with at least one stronger coding agent and provider-reported usage, separately authorized by the operator. Compare cache-aware costs under documented rates; subscription quotas are not equivalent to cash savings.
6. Productize only after evidence: stable event/adapter interfaces, bounded repository index, safe isolation, reproducible install and CLI, and a small consenting pilot. The product remains private; do not auto-publish, merge, spend API credits, download models or run holdout inference without authorization.

## Evidence boundaries

Historical protocols, evidence schemas, paths and hashes are immutable. The distribution and new CLI use Aurolio; legacy Python imports and entry point remain to keep the historical artifacts reproducible. New behavior requires new protocol versions. Stage 10B's four-task development pilot is exploratory and comparison-ineligible; it is not a claim of net savings. Stage 10D's frozen executable protocol covers two validation tasks, not the full prospective set.

The release decision is based on measured quality-preserving net benefit, not number of tests or features. A proposed target is at least 15% lower cost per success with a defensible non-inferiority criterion for success rate and uncertainty bounds, to be finalized before holdout execution.

## Stage 10E grader audit

The [prospective grader audit](stage10e_prospective_graders.md) verifies seven external development and validation graders on their upstream first-parent and fix revisions. It records one candidate whose registered runtime defect is unsupported by its cited fix, and preserves the eight prospective holdout tasks for independent evaluation.
