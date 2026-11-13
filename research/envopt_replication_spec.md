# EnvOpt Replication and First Adapter Specification

**Status:** Research specification; implementation approval is still needed for the provider adapter and any API traffic.
**Source review date:** 2026-11-13.

## Purpose and claims

Reproduce the published EnvOpt method for optimizing a stationary environment for a fixed target agent. Keep environment optimization distinct from harness optimization and model tuning. The current repository is an offline plumbing demonstration only; its results are not EnvOpt results.

This specification separates:

1. What the EnvOpt paper says to reproduce.
2. What the prototype does today and therefore does not reproduce.
3. A proposed first API adapter and an independently testable usage-cost component.

No paid calls, private project data, repository publication, or third-party source-code reuse are authorized by this specification.

## Published-method reproduction specification

### Objective and experimental objects

Represent a stationary environment as `E(I)`, where `I` is the underlying information and `E` is how that information is represented and exposed. For a fixed target agent `T`, optimize the environment to minimize expected target-agent cost on tasks drawn from the target task distribution. Keep the target model and harness fixed while optimizing the environment.

Maintain three disjoint data roles:

- `X_train`: tasks provided to the research agent, partitioned into disjoint per-step subsets `X_1 ... X_N`. Training tasks have no supplied verifiers or reference answers.
- `X_val`: tasks with verifiers, run after each environment evolution step for cost and accuracy validation and rollback decisions.
- `X_test`: held-out tasks with verifiers, inaccessible to the optimizer and used for final reporting only.

The paper's method does not require the research agent to have task verifiers for its training subset. It can judge training changes using proxies or answer consistency; this is a method limitation, not an independently validated quality guarantee.

### Environment evolution

1. Fix and record the target model, harness, tools, task distribution, initial environment `E_0`, and measurement/pricing version.
2. Partition the training pool into mutually disjoint per-step subsets. Record split IDs and seeds; exclude validation and test tasks from all optimizer inputs and logs accessible to the optimizer.
3. Run `T` against `E_0` on `X_val` using its verifiers. Record baseline validation cost `c_0` and accuracy `a_0`.
4. For step `k`, create a sandbox for research agent `R` containing only `X_k`, the prior environment `E_(k-1)`, access to run `T`, and the per-step budget `B`. Do not expose training verifiers or answers.
5. Run the target on the prior environment to obtain trajectories. Within budget `B`, let `R` iteratively inspect trajectories and propose environment candidates. Each candidate may change environment contents, representation, or environment-side access, but must not change the target model or harness. Run `T` on the same step's tasks against each candidate.
6. Within the step, accept a candidate as the current best only when its observed target-agent cost is lower and `R` judges accuracy preserved using the allowed training-time proxies or answer consistency. Otherwise discard it. The paper leaves this judgment imperfectly verifiable because training verifiers are hidden.
7. At budget exhaustion or research-agent termination, persist the best environment candidate as `E_k`; discard changes to the target harness.
8. Run `T` on `X_val` with `E_k` and verifiers to measure `c_k` and `a_k`. If `c_k > c_(k-1)` or `a_k < a_(k-1) - δ`, return `E_(k-1)` and stop. Otherwise continue through at most `N` steps.
9. Run the selected environment once on untouched `X_test` for final pass rate, cost, and other prespecified metrics. Report optimization/research-agent cost and time separately from target-agent test cost; include amortization assumptions in any net-savings calculation.

The paper's Algorithm 1 specifies this accept/validate/rollback structure. `N`, `B`, and `δ` are algorithm inputs, but the article does not provide one universal setting for every benchmark. The experiment descriptions give benchmark-specific splits and examples (for AutomationBench: 20 training tasks per step, 96 validation tasks, 200 test tasks, and training stopped at step 5 after validation gains saturated). Do not fill unspecified settings by inference: record the chosen values as reproduction parameters and distinguish paper-reported settings from TokenPilot choices.

### Experimental controls and records

For each trial, preserve:

- Dataset version, task IDs, split assignment/seed, verifier version, and any synthesized training task provenance.
- Hashes or immutable snapshots of each environment candidate and target harness/tool configuration.
- Target and research model/provider/version, model parameters, tool schemas, system prompt, environment, request/run IDs, retries/errors, and run timestamps.
- Per-turn provider-reported token usage and the exact pricing schedule used to estimate costs.
- Per-step optimization budget consumption, candidate acceptance/rejection and reason, validation metrics, rollback/stop decision, total optimization spend/time, and final test metrics.

Do not expose expected answers or validation/test verifiers to the research agent. Do not select or tune an environment on `X_test`.

### Prototype-versus-paper differences

| Area | Existing prototype | EnvOpt method | Consequence |
|---|---|---|---|
| Optimizer | Deterministic `build_index` extracts topic keywords once. | A research agent iteratively inspects target-agent trajectories and edits candidate environments under per-step budgets. | No automated research-agent optimization loop exists. |
| Target agent | `run_task` directly reads Markdown headers and returns a matching fixed answer. | A fixed model-plus-harness agent runs tasks and produces trajectories. | No model, prompt, tool calls, or agent behavior is evaluated. |
| Environment candidate | A filename/keyword index over eight synthetic files; it is not changed through an optimization cycle. | The environment may be substantially reorganized or augmented and may include new environment-side access methods. | The prototype only demonstrates one static navigation transform. |
| Data protocol | The same eight known-answer tasks are run in both modes. | Training tasks are verifier-free and disjoint by step; validation has verifiers; test is untouched and held out. | There is no leakage-resistant optimization or generalization evaluation. |
| Candidate acceptance | No candidates, accuracy judgment, budget, or rollback. | Per-step candidates are locally accepted on lower cost and proxy-judged accuracy; independent validation can roll back a step. | Neither the within-step search nor the safety gate is implemented. |
| Measurement | Regex token proxy, document count, wall time; no billed amount. | Target-agent cost and accuracy are measured on validation/test; paper cost includes token/call categories and training cost is separately analyzed. | Current token reductions are not provider token usage or dollar savings. |
| Isolation and scope | A local Python process reads the fixture corpus. | Research agent is sandboxed and cannot keep target-harness changes. | No optimizer sandbox, boundary, or environment/harness separation is enforced. |

Existing benchmark smoke-test result (2026-11-13): all 8 fixture tasks pass in both baseline and topic-index modes; proxy input count is 9,664 versus 1,305 (86.496% proxy reduction), and reads are 64 versus 8 files. This is only an offline deterministic plumbing result, not an EnvOpt replication or model/API performance claim.

## First API agent adapter design

### Proposed first provider (not yet implemented)

Use the direct Anthropic Messages API as the first adapter candidate, subject to approval before connecting credentials or sending requests. This is a practical proposal because cache creation and cache-read usage are explicit in its response usage fields, and separates the token categories needed for auditable per-turn cost estimates. The adapter must be provider-isolated so other APIs can be added without changing the research protocol.

### Adapter boundary

Implement a target-agent adapter with a fixed, versioned configuration: provider, exact model ID, endpoint/region, SDK/API version, system prompt, tool schemas, sampling and output parameters, prompt-cache settings, retry policy, and a pinned price-card identifier. Keep this configuration unchanged between baseline and candidate environment runs.

The initial adapter should:

1. Accept one task and a controlled environment/tool executor.
2. Send model requests through the provider's official API/SDK; return tool-use requests to the local executor and append tool results until the model ends the turn or a configured limit is reached.
3. Save a per-request record from the API response, not a local tokenizer: request ID, model ID, input tokens, output tokens, cache-read tokens, cache-creation tokens (separating cache TTL classes when reported), latency, stop reason, retries, and errors.
4. Fail or mark a record incomplete if required usage fields are absent or inconsistent; never silently treat unknown usage as zero.
5. Avoid logging credentials, and use only synthetic, approved pilot data until the user separately approves API traffic and any real project data.

The adapter logs API-reported usage. That is not itself an invoice record: provider discounts, surcharges, credits, taxes, and billing adjustments may differ from list-price calculations. Keep calculated list-price estimates and invoice/provider-billed amounts in distinct fields and never label an estimate as “billed.”

### Usage and cost accounting

The first independently testable component is a pure-Python usage and cost calculator; it does not make API calls and does not add a provider SDK dependency. It accepts explicit per-call counts for uncached input, cache-write tokens by TTL, cache-read tokens, and output tokens. Rates are explicit `Decimal` USD per million tokens in a versioned price card that identifies provider, model, service/region variant, effective date, source URL, and cache TTL. Calculate:

`cost = (uncached_input × input_rate + cache_write_5m × write_5m_rate + cache_write_1h × write_1h_rate + cache_read × read_rate + output × output_rate) / 1,000,000`

Use provider-reported token counts only. Do not embed mutable prices as defaults, infer cache splits, tokenize request text locally, or imply that price-card output is actual provider billing. Keep token quantities as integers, reject negative quantities/rates, and compute with `Decimal` to avoid binary floating-point rounding. Use an explicit price card per run; any missing rate or required usage category is an error, not a zero.

For Anthropic Messages responses, map `usage.input_tokens` to uncached input, `usage.output_tokens` to output, `usage.cache_read_input_tokens` to cache reads, and `usage.cache_creation.ephemeral_5m_input_tokens` / `usage.cache_creation.ephemeral_1h_input_tokens` to their corresponding cache-write categories. When present, check that `usage.cache_creation_input_tokens` equals the sum of the TTL breakdown. The TTL breakdown and aggregate cache-creation count are optional in the current Python SDK schema. If the TTL breakdown is absent, only map the aggregate when the request configuration proves one cache TTL was used; if caching was enabled and the response does not provide sufficient counters, mark the estimate incomplete rather than assume zero. If caching was disabled in the request, zero cache usage follows from that controlled configuration.

Use the provider's official prompt-caching settings and retain the actual TTL on the request. Price-card selection is per call within a versioned experiment schedule: it must match the exact model and applicable endpoint/region, prompt-length tier, service tier, batch mode, and cache TTL pricing. Those variants can change the rates that apply to the same token categories. Do not copy mutable rates into code. If a call's applicable rate card or required usage counters are unavailable, its cost is unpriced/incomplete, not a fabricated zero.

## Research and licensing provenance

- EnvOpt: Alex Dimakis, *EnvOpt: Automated Optimization for Agent Environments*, arXiv:2611.07372v1 (2026), https://arxiv.org/html/2611.07372v1 . The cited research article is a method reference; no code has been copied.
- Agency: Park et al., *System Optimizations for Cost-Efficient Agent Harnesses*, arXiv:2611.12122v1 (2026), https://arxiv.org/html/2611.12122v1 . Used as a reference for distinct harness cost decomposition and techniques; not EnvOpt and no code has been copied.
- Airbnb Agent Harness Optimizer: https://github.com/airbnb/agent-harness-optimizer/tree/0d7652b42296c8df07532fa3787fc956250741e7 . Reviewed README and LICENSE at commit `0d7652b42296c8df07532fa3787fc956250741e7`; repository reports Apache-2.0. It evolves system prompts/tool middleware with evaluation feedback, unlike EnvOpt's stationary-environment focus. It is reference-only; no source code or dependencies imported.
- Anthropic Messages API, prompt caching, and pricing references: https://platform.claude.com/docs/en/api/messages , https://platform.claude.com/docs/en/build-with-claude/prompt-caching , and https://platform.claude.com/docs/en/about-claude/pricing . These document message/tool-use behavior, optional cache usage fields and TTLs, and model/tier-sensitive USD/MTok rates. The official Python SDK usage schema was checked at commit `5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9` (Apache-2.0): https://github.com/anthropics/anthropic-sdk-python/tree/5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9/src/anthropic/types . Reference only; no SDK code or dependency imported.
- TokenPilot's prototype and planned metering component are original implementation. Before any future source import, pin the commit and inspect LICENSE/NOTICE/dependency licenses; record copied files, modifications, and attribution. A research citation alone does not grant code-reuse rights.
