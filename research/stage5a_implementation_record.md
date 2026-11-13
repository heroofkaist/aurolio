# Stage 5A Researcher Implementation Record

## Status and scope

Stage 5A adds a bounded proposal researcher to the existing Stage 4 optimizer. The
deterministic researcher remains the default. `mock_llm` exercises the same proposal
validation, trusted artifact builders, candidate registry, training screen, validation,
rollback, and holdout path without network access.

The Anthropic Messages proposal adapter is injectable and tested with mocked SDK responses.
It requires explicit `confirm_paid=True`, a matching versioned `PriceCard`, and the existing
`ExperimentBudgetGuard`. The optimizer and CLI deliberately refuse `researcher.mode:
anthropic`; no live researcher mode is enabled in Stage 5A. No paid calls were made.

This is a product implementation inspired by published techniques, not a faithful EnvOpt or
Agency reproduction and not a claim of scientific novelty.

## Researcher boundary

The researcher receives deterministic JSON containing:

- Allowlisted transformations and parameter values.
- Opaque evidence aliases, sanitized tool-event counts, and diagnosis categories.
- Aggregate repository metadata, prior candidate outcome categories, and remaining local
  candidate/evaluation budgets.
- The expected reuse-run count.

The context excludes raw task and tool content, task IDs, raw trace records, repository
source text, validation/holdout task data, answers, and grader implementation. Evidence
aliases map back to training event IDs only inside trusted local code. Context-size and
response-size caps are enforced before validation; the researcher cannot set limits,
permissions, candidate hashes, grades, or savings.

Every response is parsed against a closed proposal shape. Local validation rejects
unknown transformations, extra fields, invalid parameter values, unsafe rationale text,
unknown evidence references, duplicates, malformed JSON, and oversized payloads.
Candidate artifacts and hashes are generated only by registered local builders. Proposals
that do not alter training-task retrieval are rejected before evaluation.

## Registered behavior-changing transformations

The Stage 4 metadata and navigation artifacts remain unchanged when called with their
original defaults, preserving deterministic candidate identities. Researcher proposals can
select:

- `metadata_catalog` with `keyword_overlap` or `filename_overlap` ranking.
- `navigation_map` with `any` or `all` term-posting match policy.

These settings are incorporated into deterministic artifact hashes and runtime index
configuration. Source files are not modified. Candidate behavior is measured independently;
training consistency and validation quality/cost determine acceptance. A proposal rationale
is never treated as evidence of improvement.

## Accounting and safety

Mock calls report word/punctuation token proxies only, under `simulated_token_proxy`.
They report neither provider token counts nor USD charges. The Anthropic adapter parses
provider-reported token counts, uses the injected versioned price card for list-price
estimates, and writes attempt-level entries to `OptimizationCostLedger`. Unknown usage or
failed requests remain unknown and conservatively stop the spending guard; the adapter
does not retry uncertain-billing attempts.

The offline configuration caps proposals, researcher calls, response tokens, response
bytes, reserved exposure, optimizer iterations, candidate evaluations, and duration.
Stage 3 experiment limits provide the request-level budget and deadline for any explicitly
authorized future adapter use. A price-card estimate is not an invoice amount.

## Provenance and licensing

- EnvOpt: Alex Dimakis, *EnvOpt: Automated Optimization for Agent Environments*,
  arXiv:2611.07372v1 (2026), <https://arxiv.org/html/2611.07372v1>. The environment
  evolution / evaluation / rollback lifecycle is a research reference.
- Agency: Park et al., *System Optimizations for Cost-Efficient Agent Harnesses*,
  arXiv:2611.12122v1 (2026), <https://arxiv.org/html/2611.12122v1>. Metadata-assisted
  navigation and separate harness-cost accounting are references, not claims of equivalence.
- Airbnb Agent Harness Optimizer: reviewed at
  <https://github.com/airbnb/agent-harness-optimizer/tree/0d7652b42296c8df07532fa3787fc956250741e7>.
  The repository reports Apache-2.0; it is reference-only. No source code or dependency was
  copied or imported.
- Anthropic Messages API schema and pricing: <https://platform.claude.com/docs/en/api/messages>
  and <https://platform.claude.com/docs/en/about-claude/pricing>. Runtime rates remain
  supplied through an explicit versioned `PriceCard`.

No third-party implementation code was copied. Existing license and third-party notices
remain authoritative; consult them before any future code reuse.

## Remaining validation

The mock run validates local integration and safety only. It is not LLM-generated, uses
synthetic fixtures and exact-match grading, and uses proxy token measurements. Before any
real researcher experiment, enablement requires a separately approved budget, a selected
model and audited price card, explicit CLI authorization, and a controlled offline-to-live
review. No provider traffic or actual billing data is available from this stage.
