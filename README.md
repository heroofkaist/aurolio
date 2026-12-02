# Aurolio

**Quality-aware cost optimization for AI agents.**

Aurolio (formerly TokenPilot) is a research project and Python toolkit for measuring and reducing the execution cost of AI agents without treating failed tasks as savings. Its current benchmarks focus on coding agents.

[Technical report](docs/research/technical_report.md) · [Research history](docs/project-reference.md#results-so-far) · [SDK guide](docs/agent-sdk.md) · [Roadmap](ROADMAP.md)

## Architecture

```mermaid
flowchart LR
    A["Task corpus and frozen protocol"] --> B["Baseline agent"]
    A --> C["Candidate agent environment"]
    C --> D["Optional context compaction, localization, tool guards and stopping"]
    D --> E["Local model or configured adapter"]
    B --> E
    E --> F["Task-specific grading and run telemetry"]
    F --> G["Quality, tokens, tools, time and cost per success"]
    G --> H["Evidence bundle and offline verifier"]
    H --> I["Research decision: retain, reject or investigate"]
```

The diagram represents the evaluation architecture, not a universally validated autonomous controller. Aurolio includes deterministic offline fixtures, local Ollama evaluation, an agent SDK, and an explicitly gated provider adapter. Optimizations are evaluated with matched task conditions, independent or exact graders, and all attempts retained in the denominator.

## Key results

These are **pilot findings**, not production savings claims. Compute-dollar figures are configured local-compute estimates, not API invoices.

| Experiment | Result | Qualification |
| --- | --- | --- |
| [Task mining (11C)](docs/research/stage11c_task_scaling.md) | 153 test-verified repair tasks: 108 development, 45 repository-disjoint holdout | Tasks mined from five Python libraries |
| [Selective context compaction (11A)](docs/research/stage11a_learned_context_policy.md) | 26.0% fewer input tokens; 20.3% lower estimated cost per success | 18 held-out lookup tasks; no paired regressions |
| [Fault localization (11G)](docs/research/stage11g_localizer.md) | Correct file ranked first on 47/47 validation tasks | Offline localization, not successful repair |
| [Localizer hints (11H–11I)](docs/research/stage11h_localizer_hint.md) | 4/47 verified repairs in each of two hinted runs vs. 5/235 across five baseline runs; estimated compute per repair $1.71 → $0.53 | Development repositories only |
| [Independent holdout (11J)](docs/research/stage11j_holdout_result.md) | 0/45 verified repairs in both arms; hinted arm cost 34% more | Inconclusive under the preregistration; no demonstrated generalization |

## Quick start

Python 3.11+ is required. The offline demo does not call a model or external API.

```bash
git clone https://github.com/heroofkaist/aurolio.git
cd aurolio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
aurolio demo
```

The demo writes comparison reports to `.tokenpilot/runs/demo/` using deterministic synthetic fixtures.

Try context deduplication:

```bash
printf '%s\n' '["The return window is 30 days.","The return window is 30 days."]' \
  | aurolio compact-context --stats
```

Verify the checked-in example evidence and run the tests:

```bash
python -m tokenpilot.cli verify-evidence examples/evidence/offline_pilot_bundle
PYTHONPATH=src python -m unittest discover -s tests -v
```

For real local-model experiments, install Ollama and follow the [local evaluation guide](docs/local-ollama-evaluation.md). Live provider experiments require explicit spending authorization; see the [full CLI reference](docs/project-reference.md#cli).

## What did not work

Negative results are part of the research record.

- **Holdout generalization:** the latest repository-disjoint holdout did not yield a verified repair in either arm; hints increased cost.
- **Unconditional context compaction:** broke 7 of 18 lookup answers. Selective compaction avoided those regressions.
- **Early stopping:** removed all five Devstral repairs in a development experiment. Stop policies are model-dependent.
- **Tool-call reliability:** reduced interface failures without improving verified repair count in the initial pilot; cost per repair rose 3.3×.
- **Static navigation index:** roughly tripled tokens on two tasks without improving success.

See the [complete stage-by-stage results](docs/project-reference.md#results-so-far), including failed and inconclusive experiments.

## Research and documentation

| Resource | Contents |
| --- | --- |
| [Technical report](docs/research/technical_report.md) | Methods, experimental evidence and limitations |
| [All stage reports](docs/research/README.md) | Detailed research chronology and evidence |
| [Full project reference](docs/project-reference.md) | Complete historical results, CLI commands, verification, capabilities and limitations |
| [Research foundation](docs/research/research_foundation.md) | Published work, related methods and provenance |
| [Agent SDK](docs/agent-sdk.md) | Integration, telemetry and optimization strategies |
| [Validation plan](docs/research/aurolio_validation_plan.md) | Evaluation gates and future studies |

**Status:** research prototype. Synthetic fixtures do not establish real-world performance, and current local-model pilots do not establish production savings. Evidence checks establish internal consistency rather than independent hardware attestation. Paid live-provider execution remains unvalidated. Production testing of untrusted agents requires stronger isolation than the local development sandbox.
