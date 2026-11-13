# Research and software provenance

**EnvOpt** — Alex Dimakis, *EnvOpt: Automated Optimization for Agent Environments*, arXiv:2611.07372v1 (2026): https://arxiv.org/html/2611.07372v1 . Target for future replication, **NOT implemented in the current toy starter**.

**Agency** — Jongseok Park et al., *System Optimizations for Cost-Efficient Agent Harnesses*, arXiv:2611.12122 (2026): https://arxiv.org/abs/2611.12122 . The toy topic index is conceptually related to metadata-assisted search, **not** an Agency code reproduction.

**Airbnb Agent Harness Optimizer** — https://github.com/airbnb/agent-harness-optimizer/tree/0d7652b42296c8df07532fa3787fc956250741e7 . Reviewed README and LICENSE at commit `0d7652b42296c8df07532fa3787fc956250741e7`; the repository reports Apache-2.0. It optimizes harness prompts and middleware, unlike EnvOpt's environment focus. Reference only; **no source code copied and no dependencies imported**.

**Current implementation** — original TokenPilot code; no third-party research repository code imported. Stage 4 adds deterministic, offline trace diagnosis, candidate manifests, split-isolated evaluation, validation-gated selection, rollback, and proxy-only reporting. It is an engineering prototype, not a reproduction of EnvOpt or Agency.

**Stage 4 optimizer** — `tokenpilot optimize` runs the deterministic fixture agent on synthetic tasks using the local tool executor. Candidate generation receives sanitized recorded tool events and an answer-free corpus snapshot. Candidates are screened on training tasks using response consistency and proxy cost, then validation selects only candidates meeting exact-match fixture quality constraints; the holdout split is evaluated once after selection. The run reports measured local optimization wall time. It does not use a model or provider API, and it does not monetize proxy tokens or establish model-token savings, billed-cost savings, or scientific generalization.

The current engine supports at most two iterations: after any accepted candidate, it records a new training pass and can screen/evaluate further proposals before stopping at convergence or the iteration limit. Candidates blocked by duration, evaluation, or local-compute limits are recorded as not evaluated. This bound is an implementation limitation, not a research conclusion.

**Technique lineage and deviations** — The propose/evaluate/validate/rollback lifecycle is an engineering adaptation of EnvOpt's stationary-environment workflow, not a faithful reproduction: the research agent is deterministic, the target is the existing fixture evaluator, and budgets/results are offline proxies. Metadata catalog and inverted term-postings navigation adapt the metadata-assisted search and repository-navigation ideas discussed in Agency; they are distinct local retrieval strategies, not copied implementations. JSON whitespace compaction is a conservative harness-side transformation inspired by Agency's tool-output compaction topic; measured byte reduction is not assumed to be token reduction. Candidate identity, deduplication, and decision history are original TokenPilot code informed by the reviewed Airbnb repository's public description; no Airbnb code was copied. Evolver's experience reuse and evidence-linked memory are not implemented in Stage 4 and remain future research topics.

**Additional research references** — Q. Zhang et al., *Evolver: Turning Agent Exploration into Evolving Capabilities*, arXiv:2611.07595 (2026), https://arxiv.org/abs/2611.07595 ; and *Don't Just Trust Your Memory: Evidence-Linked Memory Reduces Memory-Induced Degradation in LLM Agents*, arXiv:2611.14320 (2026), https://arxiv.org/abs/2611.14320 . These are future-work references only; no code or findings are claimed as reproduced.

**First metering milestone** — original TokenPilot usage-cost accounting using explicit provider-reported usage categories and a supplied price card. Cost outputs are list-price estimates, not actual invoices.

**Anthropic Messages adapter** — implemented as a separate custom agent in `src/tokenpilot/anthropic_agent.py`, with local tools, explicit retry accounting, versioned pricing, and mocked/offline SDK transport tests. The dependency is `anthropic==2.8.0` under Apache-2.0; no SDK source code is copied. The compatible `httpx2` transport is described in `THIRD_PARTY_NOTICES.md`. No live or paid API request has been made.

The adapter's usage-field and pricing design references Anthropic's official [Messages API](https://platform.claude.com/docs/en/api/messages), [prompt caching guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), and [API pricing](https://platform.claude.com/docs/en/about-claude/pricing). The official Python SDK usage schema was checked at commit `5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9`; the implementation is tested against SDK 2.8.0.

The EnvOpt reproduction specification is in [`research/envopt_replication_spec.md`](research/envopt_replication_spec.md). Sensitive strategy notes remain local and ignored; this provenance and the reproducibility specification are tracked only in the private repository.

Before importing source code from any project, pin the commit, audit LICENSE/NOTICE and dependency licenses, and record files copied, modifications, and attribution. Citations alone do not grant code reuse permission.
