# Stage 2 Implementation Specification

**Status:** Approved implementation scope; no Anthropic API request is authorized or planned in this implementation.
**Date:** 2026-11-13.

## Boundaries

- Create and use `heroofkaist/tokenpilot` as a private GitHub repository only.
- Keep scientific provenance, licensing records, and reproducibility specifications version-controlled in this private repository. Exclude sensitive strategy notes and generated/private traces; preserve excluded files locally.
- Public README/product text describes TokenPilot capabilities and limitations without research citations or product endorsements.
- Implement against Anthropic's official Messages API; do not make a live request or require credentials for tests/CI.
- Include the existing offline benchmark unchanged and add the adapter as an optional capability.

## Anthropic API boundary

Use the official Anthropic Python SDK release `2.8.0`, compatible SDK request/response types, and its supported `httpx2` transport. Test the transport offline with `httpx2.MockTransport`. Configure a finite request timeout and `max_retries=0` so TokenPilot can count every attempt. Read the API key only from `ANTHROPIC_API_KEY`; never log it or request headers.

Only a caller that explicitly opts in through the live experiment CLI (`--confirm-paid`) can construct the live SDK client. The CLI must reject a live run before client creation when the flag is absent. CI runs only offline commands and never receives provider credentials. This custom Messages API agent is a separate adapter; it makes no performance claims about Claude Code or future Codex integrations.

### Provider usage mapping

The current SDK `Usage` schema has required `input_tokens` and `output_tokens`, and optional cache usage:

- `cache_read_input_tokens`
- `cache_creation_input_tokens`
- `cache_creation.ephemeral_5m_input_tokens`
- `cache_creation.ephemeral_1h_input_tokens`

Normalize to the existing `TokenUsage` and `PriceCard` accounting types:

- `input_tokens` → `uncached_input_tokens`
- `output_tokens` → `output_tokens`
- `cache_read_input_tokens` → `cache_read_tokens`
- Nested cache-creation TTL counts → the corresponding 5-minute and 1-hour cache-write counts.
- If nested TTL counts and the aggregate `cache_creation_input_tokens` are both present, reject the response unless the aggregate equals the nested sum.
- If caching is disabled in the request, omitted optional cache fields mean zero; nonzero cache counts are inconsistent and rejected.
- If caching is enabled, missing cache counts are unknown, not zero. Preserve known input/output counts, mark usage/cost incomplete, and do not produce a cost estimate.
- If only aggregate cache-creation count is present, accept it only when the request used exactly one TTL and assign it to that TTL. Otherwise mark incomplete.
- Reject booleans, negative values, non-integer counts, missing required input/output counters, malformed usage objects, and cache totals inconsistent with request settings.

The adapter records each response's request ID/model/stop reason, normalized usage, estimated cost when complete, and duration. Every request attempt records its attempt number, outcome, failure/timeout category, duration, and billing completeness. Failed attempts have an unknown cost unless provider usage was returned; do not assume failed requests have zero bill. Aggregate request cost is unknown if any attempt has unknown billing.

### Failure and retry handling

- Set explicit timeout and `max_retries=0` on the SDK client.
- Explicitly retry rate-limit (429), transient server (5xx), timeout, and connection failures up to a configured retry limit. Honor a valid `Retry-After` value within configured bounds; otherwise use bounded exponential backoff.
- Do not retry other 4xx responses, malformed successful responses, invalid tool calls, or local tool failures.
- Record every attempt. If any attempt has unknown usage, mark aggregate API cost incomplete. Surface the final typed error without logging request contents, credentials, or raw response bodies.

### Local environment tools

The same fixed tool schemas and executor interface are used for both experiment arms:

- `list_files`: list synthetic environment files.
- `search_files(query)`: route through the existing `Environment.select` behavior; the baseline environment returns all corpus files, while the optimized environment uses the existing deterministic topic index.
- `read_file(filename)`: read only a known corpus file; reject unknown paths and traversal.

No expected answer or grader output is sent to the model. Tool calls are counted individually, including multiple `tool_use` blocks in one response.

## Versioned price configuration

Store rates as data, not code. The committed sample price card is for direct Anthropic API, model `claude-haiku-4-5`, standard service, effective 2026-11-13, USD per million tokens:

- Uncached input: `1.00`
- 5-minute cache write: `1.25`
- 1-hour cache write: `2.00`
- Cache read: `0.10`
- Output: `5.00`

The values are a dated snapshot from Anthropic's official API pricing page, not a promise of current or invoice rates. Price-card schema includes schema version, provider, exact model, endpoint/service variant, effective date, source URL, and all five rates. Load decimal rates from strings. Require an explicit compatible price card at run time; do not invent defaults. Fail on unsupported schema versions or mismatched model/provider.

## Two-arm experiment

Implement a runner with a shared experiment configuration and two environment arms:

1. Standard: original synthetic corpus, no topic index.
2. Optimized: same corpus with the existing deterministic topic index.

Use exactly the same model ID, system prompt, tool schemas, model parameters, cache setting, timeouts, retry limits, evaluation criteria, task IDs, and initial read-only corpus state. Recreate an environment executor for each arm/task. The grader sees expected answers only after each arm returns. Run every configured task in both arms; errors count as failed tasks and cannot be skipped.

Record per task/arm: provider-reported input/output/cache usage, estimated list-price USD, usage completeness, task success, tool calls, API attempts/retries, wall time, and error category. Record local index build duration and optimizer API cost separately. The current static index has zero optimizer API calls; do not convert local compute time into dollars without an approved cost model.

Report net estimated API savings only when both arms attempted the same task set, all required usage is complete, and optimized successes are at least the standard-arm successes. Define net saving per evaluated task as:

`(standard API cost - optimized API cost - optimizer API cost / expected_reuse_tasks) / evaluated_task_count`

Always report absolute costs, success counts, usage completeness, overhead, and eligibility status. Never present a cheaper but less successful arm as savings.

## Optimization cost ledger

`OptimizationCostLedger` records category, duration, attempts/failures/timeouts, usage completeness, and estimated USD for:

- Environment initialization.
- Indexing.
- Optimization-agent API calls and retries.
- Validation.
- Ongoing overhead.

Each category is explicitly measured, not applicable, or unknown. Unknown is never represented as zero. API entries use the versioned model-specific price card and provider-reported usage. Local time is recorded in duration units; it is converted to USD only when the experiment explicitly supplies a local compute USD/hour rate. An absent local rate makes full net cost unavailable. Costs for future optimization-agent retries with unknown billing also make the ledger incomplete.

Report execution-only savings separately from amortized net savings. Execution-only savings compares complete target-agent API execution cost only. Net savings requires complete target and optimization ledgers, a configured local-compute rate for all applicable local durations, a declared reuse count, and non-degraded task success. Amortize one optimization lifecycle across `expected_reuse_runs` identical task-suite executions, then divide by the number of tasks in each suite:

`net saving per task = (standard API execution cost - optimized API execution cost - (incremental optimization lifecycle cost / expected_reuse_runs)) / evaluated_task_count`

“Incremental optimization lifecycle cost” is optimized setup/optimization/validation/ongoing cost minus equivalent standard setup cost where both are measured. If a cost category or usage is unknown, the report includes known components and marks net savings unavailable; it never substitutes zero.

## Snapshot and cache isolation

Capture the initial corpus into an immutable, content-addressed snapshot. Both arms are materialized from the same snapshot hash; only the deterministic topic index may differ. Verify hashes before and after each arm. Give each arm a fresh tool executor. Use identical model configuration, tool schemas, task IDs, grader version, budgets, task prompts, and initial conversation state.

The experiment config pins a cache condition. `disabled` is the default cold-cache condition; any reported cache token usage in this mode is contamination and invalidates a savings comparison. `enabled` records each response's cache read/write counters and observed warm/cold state. Compare only matched cache-state distributions. If provider cache sharing, arm ordering, or cache counters create an unmatched condition, record the source and mark savings ineligible rather than attributing the difference to environment optimization. Do not silently clear or assume provider-side caches.

The provided experiment config is a dry-run configuration only. A real request requires explicit `--confirm-paid`, a configured price card, and `ANTHROPIC_API_KEY`. This stage creates the runner and validates it using mocked SDK responses only; it does not execute a paid experiment.

## Git, privacy, CI, and license requirements

- Git branch is `main`; remote `origin` is `https://github.com/heroofkaist/tokenpilot`.
- Version-control `METHOD_PROVENANCE.md`, `research/envopt_replication_spec.md`, `research/decision_log.md`, and the Stage 2 specification in this private repository. Ignore `research/experiment_plan.md`, generated/private traces, credentials, local experiment outputs, and `docs/superpowers/` plans; excluded internal files stay on disk.
- Audit the staged file list and secret patterns before commits and before push. Never stage `.env`, keys, raw traces, generated runs, or internal strategy documents.
- GitHub Actions runs lint and offline unit tests for `pull_request` and `push`; it uses no secrets, never uses `pull_request_target`, and does not invoke live experiment commands.
- The Anthropic SDK is an Apache-2.0 runtime dependency. Preserve a third-party notice with name, pinned version, license, and source URL. No SDK code is copied.

## References reviewed 2026-11-13

- Anthropic Messages API: https://platform.claude.com/docs/en/api/messages
- Prompt caching guide: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
- API pricing: https://platform.claude.com/docs/en/about-claude/pricing
- Anthropic Python SDK release `v2.8.0`: https://github.com/anthropics/anthropic-sdk-python/releases/tag/v2.8.0
- SDK usage schema at commit `5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9`: https://github.com/anthropics/anthropic-sdk-python/tree/5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9/src/anthropic/types
- SDK license: Apache-2.0. No source code copied.
