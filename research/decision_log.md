# Decision log

2026-11-13 — Start with standard-library-only offline tracing and a deterministic metadata index. Purpose: validate benchmark plumbing without paying for model calls. No claim of EnvOpt replication or real-world savings. Next: connect a metered API adapter after budgeting and paper method audit.

2026-11-13 — Reviewed EnvOpt v1 Section 2, Agency v1 Sections 2 and 4, and Airbnb Agent Harness Optimizer README/LICENSE at commit `0d7652b42296c8df07532fa3787fc956250741e7`. Recorded the detailed method comparison and replication protocol in `research/envopt_replication_spec.md`. Existing test/demo results are smoke-test evidence only.

2026-11-13 — The user confirmed direct Anthropic Messages API as the future first agent adapter. Implemented the first independent component as a pure-Python Decimal usage-cost calculator with explicit cache TTL rates. It adds no SDK and made no API calls; its outputs are list-price estimates, not actual billed amounts.

2026-11-13 — Verified the adapter measurement design against Anthropic's official Messages API, prompt-caching, and pricing documentation and pinned the official Python SDK usage-schema reference to `5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9` (Apache-2.0; reference only, no code imported). Cache-creation TTL breakdown is optional in the current schema; the adapter must use the configured single TTL only when breakdown is absent, or flag usage/cost incomplete.

2026-11-13 — Final verification: `PYTHONPATH=src python3 -m unittest discover -s tests -v` passed 9/9 tests. Offline demo passed all 8 tasks in both modes and retained null `billed_usd`, `index_cost_usd`, and `net_cost_savings`; its input-token proxy was 9,664 baseline vs. 1,305 topic-index (not actual token or cost savings). Ruff was unavailable (`ruff: command not found`); no tool/dependency was installed.

2026-11-13 — Added the Anthropic Messages agent with SDK 2.8.0, fixed tool schemas, model-specific versioned pricing, provider-usage parsing, explicit retries (`max_retries=0` in the SDK client), and attempt-level billing completeness. Verified the SDK's `httpx2` transport with `httpx2.MockTransport`; all adapter tests are offline. No API credentials were used for a request and no paid calls were made. Current sampling uses the API default because SDK 2.8.0 exposes no `temperature` parameter in `Messages.create`.

2026-11-13 — Added a deterministic offline optimizer with disjoint training, validation, and holdout splits; sanitized, answer-free candidate inputs; a fixed synthetic evaluator; quality-gated validation selection; candidate rejection/rollback; and a single final holdout evaluation. Its scripted traces and word/punctuation token counts are simulations/proxies, not real agent trajectories, provider tokenization, API costs, or a reproduction of EnvOpt. The CLI smoke run passed validation and holdout without constructing an Anthropic client or making network requests.
