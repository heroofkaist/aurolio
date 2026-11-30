# Method and software provenance

This ledger records, for each cited work, which idea Aurolio used, what Aurolio implemented itself, which Aurolio experiments touched it, and how Aurolio's results relate to the original. Bibliographic details are in [`references.bib`](references.bib); the overview is in [`research_foundation.md`](research_foundation.md).

All Aurolio code is original. No source code from any cited research repository has been copied or imported. Runtime dependencies are listed in [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md).

_Last updated 2026-12-01. This file was previously `METHOD_PROVENANCE.md` in the repository root._

## Per-work ledger

### EnvOpt — Li, Mao, Mang, Li, Gonzalez, Dimakis (arXiv:2611.07372, 2026)

- **Idea used.** Optimize the agent's environment, not the model, through a propose, evaluate, validate, and roll back loop.
- **Implemented by Aurolio.** The Stage 4 offline optimizer (`aurolio optimize`): trace diagnosis, candidate manifests, split-isolated evaluation, validation-gated selection, rollback, and at most two iterations. The SDK `Environment` and `Navigation` strategies add caller-approved hints.
- **Aurolio experiments.** Stage 4 ran on deterministic fixtures with a simulated agent. Stage 9B tested a static navigation index on a real local model (2 tasks); it roughly tripled tokens with no gain in success. Stages 10A–10G tested triggered navigation recovery and retrieval aids on small coding pilots.
- **Relation to original results.** Not a reproduction. Aurolio has not run AutomationBench, has no LLM-driven environment researcher in live use, and uses local Ollama models. The paper's reported 72.7% cost reduction for Claude Haiku 4.5 is not an Aurolio result. The reproduction protocol is drafted in [`research/envopt_replication_spec.md`](../../research/envopt_replication_spec.md). Full replication is planned for Stage 15.

### Agency — Park et al. (arXiv:2611.12122, 2026)

- **Idea used.** Optimize the harness around an existing agent without changing the model. The abstract does not name individual techniques. The topics below come from Sections 2 and 4 of v1, reviewed on 2026-11-13 (see [`research/decision_log.md`](../../research/decision_log.md)): metadata-assisted search, repository navigation, and tool-output compaction.
- **Implemented by Aurolio.** A metadata catalog and inverted term-postings navigation (distinct local retrieval strategies); conservative JSON tool-output whitespace compaction with semantic-equivalence checks; exact deduplication of context blocks and tool definitions in the SDK.
- **Aurolio experiments.** Stage 11B (tool-call reliability layer: no invalid-argument aborts and twice the applied patches, but no added verified repairs on 3 development tasks), Stage 9B (navigation index, negative), Stage 11A (selective context deduplication: 26.0% fewer input tokens and 20.3% lower estimated cost per success on 18 generated lookup tasks, one 7B model, zero paired regressions).
- **Relation to original results.** Not a code reproduction. Byte reduction from compaction is not assumed to equal token reduction. The paper's reported "up to 35%" reduction is not an Aurolio result.

### Beyond Prompts — Zhao et al. (EMNLP 2026 Findings); airbnb/agent-harness-optimizer

- **Idea used.** Measure and optimize harness prompts and middleware; keep candidate identity and decision history.
- **Implemented by Aurolio.** Candidate identity, deduplication, and decision history, written from the repository's public description. The repository README and LICENSE were reviewed at commit `0d7652b42296c8df07532fa3787fc956250741e7` (Apache-2.0). No Airbnb code was copied and no dependency was imported.
- **Aurolio experiments.** None yet. PRISM, BetterHarness, GEPA, and MIPROv2 are planned as baselines in Stages 17–18.
- **Relation to original results.** Not compared.

### Evolver — Zhang et al. (arXiv:2611.07595, 2026)

- **Idea used.** Reuse structured experience from earlier tasks without changing model weights.
- **Implemented by Aurolio.** The SDK `Verified experience` strategy: a note stored with `runtime.remember(request, note, measurement)` only after a verified success. It has no equivalent of Evolver's Gene representation.
- **Aurolio experiments.** None with paired evaluation.
- **Relation to original results.** Not compared. The paper's reported 83.13% → 87.50% success and 24.24% token reduction (320 selected paired executions) are not Aurolio results. Planned for Stage 16.

### WikiTrace — Lee, Choi, Baek, Hwang (arXiv:2611.14320, 2026)

- **Idea used.** Memory must stay linked to the evidence that produced it, and be checked before reuse.
- **Implemented by Aurolio.** Stored experience is tied to a measurement record and requires new paired results when updated. Trajectory linking and verification at reuse time are not implemented.
- **Aurolio experiments.** None.
- **Relation to original results.** Not compared. Planned for Stage 16.

### LLMLingua, RouteLLM, Agent Lightning, GEPA, MIPROv2

- **Idea used.** Stage 11A borrowed the general idea of learning a decision from outcomes (Agent Lightning, RouteLLM, GEPA). LLMLingua is a planned compression baseline; MIPROv2 a planned controller baseline.
- **Implemented by Aurolio.** A five-parameter L2-regularized logistic gate for context selection (Stage 11A). It is not an implementation of any of these methods. The SDK `Model` strategy picks an alternate model from measured results; it is not a learned router.
- **Aurolio experiments.** Stage 11A: the learned gate made the same choices as a hand-written rule on all 18 validation tasks, so it was not adopted.
- **Relation to original results.** Not compared.

### Parallel Agent Teams (arXiv:2611.09798), ReproBridge (arXiv:2611.08452)

- **Idea used.** Not used yet. Planned for Stage 17B (budget allocation across agents) and Stage 18 (reproducible artifacts).

## Implementation history

**Stage 4 optimizer.** `aurolio optimize` (formerly `tokenpilot optimize`) runs the deterministic fixture agent on synthetic tasks through the local tool executor. Candidate generation receives sanitized recorded tool events and an answer-free corpus snapshot. Candidates are screened on training tasks for response consistency and proxy cost. Validation then selects only candidates that meet exact-match fixture quality constraints, and the holdout split is evaluated once after selection. The run reports measured local optimization wall time. It does not use a model or provider API, and it does not convert proxy tokens into money or establish model-token savings, billed-cost savings, or scientific generalization.

The engine supports at most two iterations. After an accepted candidate it records a new training pass and can screen further proposals before stopping at convergence or the iteration limit. Candidates blocked by duration, evaluation, or local-compute limits are recorded as not evaluated. This bound is an implementation limit, not a research conclusion.

**Metering.** Original usage-cost accounting from explicit provider-reported usage categories and a supplied price card. Cost outputs are list-price estimates, not invoices.

**Anthropic Messages adapter.** A separate custom agent in `src/tokenpilot/anthropic_agent.py` with local tools, explicit retry accounting, versioned pricing, and mocked offline SDK transport tests. The dependency is `anthropic==2.8.0` (Apache-2.0); no SDK source code is copied. The usage-field and pricing design follow Anthropic's [Messages API](https://platform.claude.com/docs/en/api/messages), [prompt caching guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), and [pricing](https://platform.claude.com/docs/en/about-claude/pricing) documentation. The SDK usage schema was checked at commit `5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9`. No live or paid API request has been made.

## Code reuse policy

Before importing source code from any project: pin the commit, audit LICENSE, NOTICE, and dependency licenses, and record the files copied, the modifications, and the attribution in this file and in `THIRD_PARTY_NOTICES.md`. A citation alone does not grant permission to reuse code.

## Corrections

- 2026-12-01: The earlier root `METHOD_PROVENANCE.md` attributed EnvOpt to "Alex Dimakis" alone and Evolver to "Q. Zhang et al.". The first authors are Mingxuan Li and Haoyang Zhang respectively. It also said provenance was tracked only in a private repository; the repository is public.
