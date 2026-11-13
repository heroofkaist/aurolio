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

## Current capabilities

- Offline baseline-versus-index benchmark with a task-specific grader.
- Provider-usage accounting and Decimal list-price estimates from an explicit price card.
- Synthetic fixtures for repeatable local tests.

## Limitations

- Offline token counts are proxies, not provider tokenization or billing.
- A list-price estimate is not an invoice amount.
- The synthetic benchmark does not establish production performance or savings.
- Live provider calls are not part of the offline demo and require explicit authorization and credentials.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tokenpilot.cli demo
```

## Roadmap

- Add an optional provider adapter with auditable usage, pricing, retries, and cache accounting.
- Compare standard and optimized environments using identical tasks, settings, and evaluation criteria.
- Measure optimization overhead and report amortized savings only when task quality and cost data are complete.
- Expand evaluation beyond synthetic fixtures before making performance claims.
