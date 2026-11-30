# Research foundation

Aurolio builds on published work on agent environments, agent harnesses, experience reuse, and verifiable memory. This page lists those works, the idea Aurolio takes from each, and the roadmap stage where it is used.

> [!IMPORTANT]
> The papers below are research leads and sources of inspiration. Aurolio has not reproduced them. Numbers in the "Reported by the authors" column come from the papers' abstracts. They are **not** Aurolio results and must not be quoted as such. Aurolio's own measured results are in the [stage reports](README.md#stage-reports) and summarised in the [main README](../../README.md#results-so-far).

Bibliographic metadata was checked against arXiv and OpenAlex on 2026-12-01. Reported numbers were checked against each paper's abstract only. The full papers, their implementations, and their licenses have not been audited. BibTeX entries are in [`references.bib`](references.bib). What Aurolio actually implemented, and how its results differ, is recorded in [`method_provenance.md`](method_provenance.md).

## Core works

| Work | Core idea | Reported by the authors | Use in Aurolio | Stages |
| --- | --- | --- | --- | --- |
| **EnvOpt** — Li et al., 2026 ([arXiv:2611.07372](https://arxiv.org/abs/2611.07372)) | Optimize the environment an agent works in (data layout, indexes, navigation) instead of the model. | On AutomationBench, 72.7% lower cost and a 14.34% higher pass rate for Claude Haiku 4.5; the environment transfers to Opus 5 with 68.1% lower cost. | Trace analysis, generation of environment candidates, navigation and indexing changes, experimental validation with rollback. | 15 |
| **Agency** — Park et al., 2026 ([arXiv:2611.12122](https://arxiv.org/abs/2611.12122)) | A harness interposition layer that applies system optimizations to existing agents such as Claude Code and Codex without changing the model. | Harness choices alone vary cost by up to 2.6× on the same model and task; proof-of-concept optimizations cut cost by up to 35% without loss of accuracy. | Harness-side interventions: tool-output compaction, context pruning, metadata-assisted search, fewer repeated calls. | 11B–14 |
| **Evolver** — Zhang et al., 2026 ([arXiv:2611.07595](https://arxiv.org/abs/2611.07595)) | Turn the experience of past runs into structured reusable assets ("Genes") without changing model weights. | On a selected diagnostic set of 320 paired executions, task success from 83.13% to 87.50% and 24.24% lower recorded task-execution tokens. | Storing and reusing verified strategies from past tasks. | 16 |
| **WikiTrace** — Lee et al., 2026 ([arXiv:2611.14320](https://arxiv.org/abs/2611.14320)) | Memory can hurt an agent. Link each stored insight to the trajectory it came from so the agent can check it before reuse. | Outperforms existing memory approaches on five benchmarks and reduces memory-induced degradation (abstract gives no numbers). | Every stored experience carries its source, scope, verification result, and history of successful and failed reuse. | 16 |
| **Beyond Prompts** — Zhao et al., EMNLP 2026 Findings ([code](https://github.com/airbnb/agent-harness-optimizer)) | Measure and optimize the prompts and middleware of tool-using agents. The public repository includes PRISM, BetterHarness, GEPA, and MIPROv2 optimizers. | — (not summarised here; see the paper) | Comparison baselines for the adaptive controller and the validation study. | 17, 18 |

## Additional works

| Work | Use in Aurolio | Stages |
| --- | --- | --- |
| **Parallel Agent Teams** — Wang et al., 2026 ([arXiv:2611.09798](https://arxiv.org/abs/2611.09798)) | Allocating a fixed compute budget across several agents or small teams. | 17B |
| **ReproBridge** — Wang et al., 2026 ([arXiv:2611.08452](https://arxiv.org/abs/2611.08452)) | Reproducible research artifacts: environment setup, launchers, and reproduction guides. | 18 |
| **LLMLingua** — Jiang et al., 2023 ([arXiv:2310.05736](https://arxiv.org/abs/2310.05736)) | Budget-controlled prompt compression; a baseline for context optimization. | 12 |
| **RouteLLM** — Ong et al., 2024 ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665)) | Learned cost/quality model routing; a baseline for the controller's model choice. | 17 |
| **Agent Lightning** — Luo et al., 2025 ([arXiv:2508.03680](https://arxiv.org/abs/2508.03680)) | Learning from execution trajectories. | 11A, 17 |
| **GEPA** — Agrawal et al., 2025 ([arXiv:2507.19457](https://arxiv.org/abs/2507.19457)) | Strategy optimization from execution feedback; a controller baseline. | 11A, 17 |
| **MIPROv2** — Opsahl-Ong et al., 2024 ([arXiv:2406.11695](https://arxiv.org/abs/2406.11695)) | Instruction and demonstration search; a controller baseline. | 17, 18 |

## Map from stages to research

| Stage | Topic | Research basis |
| --- | --- | --- |
| 11B | Agent reliability | Agency |
| 12 | Context optimization | Agency, LLMLingua |
| 13 | Tool optimization | Agency |
| 14 | Cache optimization | Agency |
| 15 | Environment evolution | EnvOpt |
| 16 | Experience learning | Evolver, WikiTrace |
| 17 | Adaptive controller | PRISM, GEPA, RouteLLM |
| 17B | Multi-agent budget allocation | Parallel Agent Teams |
| 18 | Scientific validation | ReproBridge, Beyond Prompts |
| 19 | Universal SDK | Methods that pass Stage 18 |
| 20 | Public release | Aurolio technical report |

The full roadmap with exit criteria is in [`ROADMAP.md`](../../ROADMAP.md).

## Rules for using this material

1. Cite a paper for the idea it contributed. Do not cite it as evidence that Aurolio works.
2. Never quote a paper's numbers next to Aurolio's numbers without stating which is which, the benchmark, the model, and the sample size.
3. Before copying any code, pin the commit, audit its LICENSE and NOTICE files and dependency licenses, and record the copied files and modifications in [`method_provenance.md`](method_provenance.md) and [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md). A citation does not grant permission to reuse code.
4. Before running a literature method as a baseline, confirm the implementation is faithful, or label it "inspired by".
