# Stage 3 Implementation Specification

**Status:** Approved for implementation planning. No paid API request is authorized.
**Date:** 2026-11-13

## Goal and boundaries

Prepare a safe Anthropic smoke-test path and a reproducible controlled comparison
without adding an optimization algorithm, running live requests, moving files, or
rewriting Git history. The existing offline benchmark, usage accounting, and
mock-agent behavior remain supported.

The approved smoke-test limits apply to the entire run:

- Total reserved list-price exposure: **USD 0.50**.
- Provider HTTP requests: **4 total**, including token-count requests.
- Maximum estimated input per Messages request: **4,096 tokens**.
- Maximum output per Messages request: **512 tokens**.
- Retries: **0**.
- Total execution duration: **120 seconds**.
- Prompt caching: disabled.
- Unknown billing: retain the request's full reservation and stop.

The local exposure guard is not an invoice cap. Provider estimates, final
provider billing, taxes, discounts, and account-level adjustments can differ.
Do not describe the local guard as guaranteeing the final invoice. The existing
`--confirm-paid` requirement remains, and this work makes no paid calls.

## Spending guard

Add a shared experiment budget guard used by the Anthropic agent and experiment
runner. It must:

- Use `Decimal` and the configured versioned price card for list-price
  exposure.
- Count every HTTP attempt before sending it. A token-count request and a
  Messages request each consume one of the four requests; SDK retries remain
  disabled.
- Preflight the complete Messages input (system prompt, client tools, and full
  conversation) with Anthropic's token-count endpoint. Reject a result above
  4,096 estimated input tokens before sending the corresponding Messages call.
- Reserve the maximum exposure before each HTTP call. As a conservative
  engineering allowance for count-estimation uncertainty, reserve Messages
  input at twice the returned estimate (at most 8,192 input tokens) and the
  configured 512 output tokens. Reserve a token-count call as if it used twice
  the 4,096-token input ceiling. These are local reservations, not provider
  guarantees.
- On a valid Messages usage response, replace that request's reservation with
  its provider-usage-based list-price estimate. If the reported usage exceeds
  its reservation or any limit, retain the observed estimate, record the
  breach, and stop further calls.
- If an HTTP failure, timeout, malformed response, or incomplete usage leaves
  billing unknown, retain the full reservation and stop further calls.
- Enforce a single monotonic 120-second deadline across the complete run,
  checking before each provider request and between local tool calls. Pass the
  remaining time as each SDK call timeout.
- Share one guard across the complete experiment, including both arms and all
  repeated trials. On a stop, make no more provider calls and represent every
  configured task as completed or explicitly not run in the serialized report;
  never silently omit tasks.

The bound on input-token estimates is a preflight check, not a hard bound on
actual input usage. Report reservations, known list-price estimates, limit
stops, and any post-response overrun distinctly.

## Anthropic agent and one-task smoke test

Use the existing Anthropic Messages adapter and tool executor. Before every
Messages request, including follow-up turns, count the complete input using the
same model, system content, tools, and messages that will be sent to
`messages.create`. Validate the token-count response shape and stop on an
invalid or unavailable count. Handle rate limits, timeouts, connection/API
failures, malformed usage, and invalid content without logging credentials,
prompts, or raw provider response bodies. With retries set to zero, each failed
HTTP request is still counted and its reservation remains.

Add a distinct, non-automatic one-task smoke command and config. It runs only
the standard environment arm so that the four-request limit can accommodate a
token-count request and Messages request for each of two turns (tool use and
final answer). It uses the `upload-chunk` fixture task, disabled caching, a
512-token output ceiling, zero retries, a 120-second total deadline, and the
limits above. The system prompt directs the agent to use the environment tools.
The smoke result records whether a tool ran; a successful smoke validation
requires a valid Anthropic response, complete usage normalization, cost
estimation, at least one local tool call, handled errors, and JSON
serialization. A model that does not use a tool is reported as a failed smoke
validation, not as a successful test.

The smoke command requires `--confirm-paid` for live execution. A dry-run
displays the exact config and does not construct a live client. CI must never
invoke the live command or require provider credentials.

## Controlled comparison

Retain the existing standard-versus-optimized runner and add configurable
repeated trials with a deterministic alternating order: standard-first on odd
trials and optimized-first on even trials. The standard and optimized arms
must use the same model, grader/version, initial task state, task IDs, system
prompt, tools, and cache-disabled settings; verify and record the same
content-addressed environment snapshot. Include trial order and exact
configuration identifiers in report serialization.

Keep reporting task success, provider-reported token usage, estimated
list-price cost, tool calls, elapsed time, retries, retry cost, and optimization
overhead. Do not call list-price estimates actual billing. A cheaper arm that
fails more tasks is not eligible for savings. Do not execute comparison trials
until their own limits and budget have been explicitly configured and
authorized.

## Research privacy migration plan

Prepare a copy-first migration plan for a separate private research repository,
using `heroofkaist/tokenpilot-research` only as a proposed destination. Include
the tracked internal provenance, decision log, EnvOpt replication
specification, and Stage 2 implementation specification. Preserve citations
and all required third-party notices; `THIRD_PARTY_NOTICES.md` stays in the
product repository. Do not create the destination repository, copy or delete
files, remove tracked docs, or rewrite history without separate approval.
Preserve the currently local-only `research/experiment_plan.md`; do not
silently discard or migrate it without owner review.

## Ruff cleanup and verification

Fix the eight current Ruff findings in `tests/test_usage.py` without changing
test behavior. Run all offline unit tests and `ruff check src/tokenpilot
tests`. Add mocked tests for request reservations and cumulative caps,
token-count parsing/limits, deadlines, unknown billing, malformed responses,
and no-live-call dry runs. Verify that CI runs offline only and that smoke and
comparison commands remain gated by explicit paid-call confirmation.

## Official provider references checked

- Anthropic token counting:
  https://platform.claude.com/docs/en/build-with-claude/token-counting
- Anthropic token-count endpoint:
  https://platform.claude.com/docs/en/api/messages/count_tokens
- Anthropic API pricing:
  https://platform.claude.com/docs/en/about-claude/pricing
