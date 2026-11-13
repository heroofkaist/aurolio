# TokenPilot

TokenPilot helps teams measure and reduce the cost of AI-agent execution while keeping task quality visible. It provides an offline benchmark, token-usage cost accounting, and a controlled way to compare agent environments.

Optimizing for cost alone can hide failed or skipped work. TokenPilot reports task outcomes alongside usage, estimated cost, tool calls, retries, and execution time so that efficiency comparisons remain tied to task success.

## Installation

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## CLI

Run the offline demonstration:

```bash
tokenpilot demo
```

It writes comparison reports under `.tokenpilot/runs/demo/`. The demo uses a small synthetic corpus and a deterministic topic index; it makes no network requests.

Run the deterministic offline optimizer:

```bash
tokenpilot optimize --config config/optimization/offline.json
```

It runs the deterministic fixture agent through the local tool executor, records sanitized tool events, proposes metadata-navigation candidates, screens them on training tasks, selects only candidates that preserve validation quality and reduce the input-token proxy, then re-runs training on the selected environment before evaluating the held-out split once. The report includes a static-index comparison, rollback and measured local-compute overhead. The JSON report is written under `.tokenpilot/runs/optimization.json`. Preview the split and limits without running the optimizer with `tokenpilot optimize --dry-run`.

Exercise the same optimizer with the offline mock-researcher path:

```bash
tokenpilot optimize --config config/optimization/llm-mock.json
```

The mock uses fixed local proposals, not model-generated output, and makes no provider requests. It is useful for testing proposal validation, candidate evaluation, and rollback without credentials or network access.

Preview the configured standard-versus-optimized Anthropic experiment without making a request:

```bash
tokenpilot experiment --dry-run
```

The experiment uses the versioned price card and reports usage, estimated cost, task success, tool calls, retries, and measured overhead. A live run requires an `ANTHROPIC_API_KEY` environment variable and an explicit `--confirm-paid` flag:

```bash
export ANTHROPIC_API_KEY=...
tokenpilot experiment --confirm-paid
```

The checked-in synthetic comparison config uses two trials and alternates which arm runs first. Live runs still require explicit spending limits and `--confirm-paid`.

For a single-task standard-arm smoke check, preview the exact bounded configuration first:

```bash
tokenpilot smoke --dry-run
```

Only run the live smoke command after reviewing its USD 0.50 reserved exposure, four-request, token, retry, and duration limits and explicitly authorizing provider use:

```bash
tokenpilot smoke --confirm-paid
```

Live requests may incur provider charges. The local limits are conservative exposure controls, not guarantees of the provider's final bill. Dry runs are network-free and are the recommended first step.

## Current capabilities

- Offline baseline-versus-index benchmark with a task-specific grader.
- Provider-usage accounting and Decimal list-price estimates from an explicit price card.
- Anthropic Messages API adapter with cache usage, retry, and request timing records.
- Confirm-gated one-task Anthropic smoke runner with token-count preflight, shared exposure limits, and serialized usage/cost validation.
- Optional tool telemetry that stores hashed arguments and output-size proxies, not prompts or raw tool results.
- Optional JSON tool-result whitespace compaction with semantic-equivalence checks and separate byte/proxy measurements.
- Offline experiment runner that compares both arms on the same immutable corpus snapshot and task set.
- Deterministic offline optimizer with disjoint training, validation, and holdout splits; actual local tool-executor telemetry; candidate training screens; static-index comparisons; quality-gated selection; rollback; and configurable evaluation, up-to-two-iteration, duration, and local-compute limits.
- Offline mock-researcher mode that exercises the optimizer's structured proposal and candidate-validation path without model or provider traffic.
- Synthetic fixtures for repeatable local tests.

## Limitations

- Offline token counts are proxies, not provider tokenization or billing.
- The optimizer's agent is a deterministic fixture simulation, not a real LLM. Its tool events are recorded from actual local executor calls, but are not real model-generated agent trajectories.
- Mock-researcher proposals are fixed test data, not LLM output. The Anthropic researcher adapter is mock-tested, but live researcher mode is disabled.
- Validation and holdout results from the offline optimizer are fixture-evaluation results, not evidence of production generalization.
- The optimizer reports measured local wall-clock overhead, but does not estimate API dollars from proxy tokens.
- The optimizer currently supports at most two optimization iterations and a single offline fixture grader.
- A list-price estimate is not an invoice amount.
- The synthetic benchmark does not establish production performance or savings.
- The experiment runner is implemented but has not been validated using paid live requests.
- Local compute is included in net-cost calculations only when a local hourly rate is configured.
- The offline demo is not the same as the live API experiment; its token counts remain proxies.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tokenpilot.cli demo
```

## Roadmap

- Enable researcher-provider experiments only after separate authorization, audited budgets and pricing, and controlled offline validation.
- Compare standard and optimized environments using identical tasks, settings, and evaluation criteria.
- Measure optimization overhead and report amortized savings only when task quality and cost data are complete.
- Expand evaluation beyond synthetic fixtures before making performance claims.
