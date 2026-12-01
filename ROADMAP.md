# Aurolio roadmap

Aurolio is an optimization layer for existing AI agents. For each task it decides whether an intervention is worth its cost, applies only the ones that are, and learns from independently verified outcomes. When an intervention would cost more than it saves, or risks quality, the agent runs unchanged.

```mermaid
flowchart TD
    A["Existing agent<br/>(any supported adapter)"] --> B["Aurolio runtime<br/>task, context, history, tools"]
    B --> C["Optimization engine<br/>context · cache · tools · memory · environment · model routing"]
    C --> D{"Adaptive decision gate<br/>optimize or leave unchanged?"}
    D --> E["Agent execution and independent evaluation<br/>quality · tokens · cost · time · errors"]
    E --> F["Learning from experience<br/>keep verified optimizations, drop ineffective ones"]
    F --> C
```

Research sources for each stage are in [`docs/research/research_foundation.md`](docs/research/research_foundation.md).

## Primary metric

$$
C_{\text{success}} = \frac{C_{\text{total}}}{N_{\text{successful}}}
$$

$C_{\text{total}}$ counts every cost: failed attempts and retries, optimizer and controller calls, cache writes and reads, indexing, and controller training. If no task succeeds, the metric is undefined and is reported as such.

## Current status (2026-12-01)

| Component | Status | Evidence |
| --- | --- | --- |
| Agent SDK and CLI | Implemented | [SDK guide](docs/agent-sdk.md) |
| Offline evidence verifier | Implemented | 10 automated audits; see [README](README.md#verify-benchmark-evidence) |
| Local dashboard | Implemented | `aurolio dashboard` |
| Context optimization | First positive pilot | [Stage 11A](docs/research/stage11a_learned_context_policy.md): 26.0% fewer input tokens, 20.3% lower estimated cost per success, 18 generated tasks, one 7B model |
| Early stopping | v2 recommended for Qwen2.5-Coder 14B: no measurable repair loss over 3 runs, about −70% tokens ([11E](docs/research/stage11e_early_stop_v2.md), [11F](docs/research/stage11f_variance_hint_devstral.md)). Not safe for Devstral: removed all 5 of its mined repairs; thresholds must be set per model | [Stage 11B part 2](docs/research/stage11b_tool_reliability.md#part-2-early-stopping): same verified repairs, 55% fewer tokens, 64% lower compute per repair on 5 development tasks |
| Edit guard | Implemented, recommended with early stopping | [Stage 11B part 4](docs/research/stage11b_tool_reliability.md#part-4-edit-guard): no cost, keeps files parseable, no added repairs |
| Task set | 153 mined tasks + 12 hand-built | [Stage 11C](docs/research/stage11c_task_scaling.md): red/green-verified upstream fixes from 5 repositories, 45 repository-disjoint holdout, sandboxed test execution |
| Stronger-model baseline | 14B: 3/5 hand-built, 0–2/47 mined; Devstral: 4/5 hand-built, 5/47 mined | [Stage 11D](docs/research/stage11d_stronger_model.md): Stage 11B exit criterion met. [Stage 11F](docs/research/stage11f_variance_hint_devstral.md): a second model family (Mistral) |
| Localization | Localizer validated offline and in two model runs on development repositories; pre-registered holdout test inconclusive (0/45 in both arms, [Stage 11J](docs/research/stage11j_holdout_result.md)); Devstral pending | [Stage 11F](docs/research/stage11f_variance_hint_devstral.md): naming the file to fix raised 14B mined repairs from 1/47 to 6/47 (upper bound). [Stage 11G](docs/research/stage11g_localizer.md): the deployable localizer ranks that file first in 47/47 validation tasks and a changed function in its top 3 in 91%. [Stages 11H–11I](docs/research/stage11h_localizer_hint.md): its hint raised 14B repairs to 4/47 in both of two runs (same tasks) and cut compute per repair from $1.71 to $0.53. [Stage 11J](docs/research/stage11j_holdout_result.md): on the 45 holdout tasks neither arm repaired anything; the hint still led to the right code earlier, but every patch failed, and the localizer's top file was right in only 23 of 34 hinted tasks |
| Adaptive optimization gate | Working prototype | Stage 11A: the learned gate did not beat a hand-written rule |
| Tool-call reliability | Layer implemented, off by default | [Stage 11B](docs/research/stage11b_tool_reliability.md): invalid-argument aborts 2→0 and applied patches 2→4 of 6, but verified repairs unchanged at 2/6 and cost per repair 3.3× higher |
| Cache optimization | Interface only, not validated | SDK `Cache` strategy |
| Experience learning | Interface only, not validated | SDK `Verified experience` strategy |
| Model routing | Interface only, not validated | SDK `Model` strategy |
| Production integration | Not started | — |
| Commercial validation | Not started | — |

All results so far are small local pilots. They do not support a general savings claim.

## Targets

These are goals for Stage 18, not measured results.

| Metric | Target |
| --- | --- |
| Cost per successful task | 20% or more lower |
| Input tokens | 30% lower |
| Unnecessary tool calls | 30% fewer |
| Wall-clock time | 15% lower |
| Task quality | No meaningful drop (non-inferiority margin fixed before evaluation) |
| Optimizer overhead | Under 3% of total cost |
| Independent benchmark tasks | 100 or more |
| Model families | 3 or more |

## Stages

Each stage ends at an exit criterion that is fixed before its evaluation runs. A stage whose intervention does not pass is recorded as a negative result and its intervention stays off by default.

### Stage 11B — Agent reliability

Remove the main cause of failed runs so later stages have a baseline worth optimizing.

- Diagnose and type tool errors.
- Structured tool calls and output contracts.
- Correct invalid paths and arguments.
- Detect and stop action loops.
- Reliable recovery after errors.
- Independent verification of code repairs.

**Exit:** a baseline whose success rate on development tasks is high enough for cost per success to be defined and compared.
**Research basis:** Agency.

**Exit criterion met (2026-12-01):** [Stage 11D](docs/research/stage11d_stronger_model.md). With Qwen2.5-Coder 14B the baseline verified 3 of 5 hand-built tasks, and early stopping kept all three repairs at 32% lower compute per repair. On 47 mined test-only tasks the same model verified none.

**Status (2026-12-01):** the [tool-reliability pilot](docs/research/stage11b_tool_reliability.md) did not raise verified repairs. [Early stopping](docs/research/stage11b_tool_reliability.md#part-2-early-stopping) cut compute per verified repair by 64% with no repairs lost on 5 development tasks. [Structured test feedback](docs/research/stage11b_tool_reliability.md#part-3-structured-test-failure-feedback) changed agent behaviour but added no repairs; the failing patch broke on indentation. The [edit guard](docs/research/stage11b_tool_reliability.md#part-4-edit-guard) keeps edits parseable at no cost but added no repairs. **[Conclusion](docs/research/stage11b_tool_reliability.md#stage-11b-conclusion):** the harness now fails cheaply and cleanly, and the 7B model's repair ability is the limit. The exit criterion is not met with this model. Remaining work: a stronger-model baseline on the same protocols with early stopping and the edit guard, and confirming early stopping on independent tasks.

### Stage 11C — Task set scaling (done)

Mine test-verified repair tasks from upstream history instead of hand-building graders. [Report](docs/research/stage11c_task_scaling.md): 153 tasks from five repositories, 45 in a repository-disjoint holdout, every snapshot hash-verified and every test run sandboxed. Remaining: repositories with dependencies, multi-file changes, and Linux isolation.

### Stage 12 — Context optimization

Control what reaches the model.

- Remove duplicated context.
- Score relevance.
- Allocate the context budget per task.
- Always keep critical instructions.
- Compress history and tool output.

**Exit:** 20–40% fewer input tokens on suitable tasks with no paired quality loss, compared with an LLMLingua-style baseline.
**Research basis:** Agency, LLMLingua.

### Stage 13 — Tool optimization

Reduce wasted agent actions.

- Detect repeated calls.
- Prevent unproductive searches.
- Cache identical calls when it is safe.
- Trim tool output.
- Choose the most suitable tool.
- Adaptive repository navigation.

**Exit:** fewer unnecessary and repeated tool calls without lower success.
**Research basis:** Agency.

### Stage 14 — Cache optimization

Reduce billed cost, not only token counts.

- Prompt caching with stable context prefixes.
- Compression that does not invalidate the cache.
- Measure cache hit rate.
- Account for cache write and read prices.

**Exit:** lower billed tokens on provider-reported usage, with cache-write costs included.
**Research basis:** Agency.

### Stage 15 — Self-improving environment

Improve the environment the agent works in, without changing model weights.

- Analyze execution traces.
- Find recurring problems.
- Generate optimization candidates automatically.
- Improve repository navigation.
- Validate candidates experimentally.
- Roll back automatically when results get worse.

**Exit:** candidates selected on development tasks improve cost per success on held-out tasks.
**Research basis:** EnvOpt.

### Stage 16 — Experience learning

Reuse what worked on earlier tasks.

- Store successful strategies with their source, scope, and verification result.
- Retrieve relevant experience.
- Re-verify stored knowledge before reuse.
- Expire stale experience.
- Prevent context pollution.

**Exit:** experience reuse improves held-out results and does not repeat earlier failures; degradation from wrong memories is measured.
**Research basis:** Evolver, WikiTrace.

### Stage 17 — Adaptive optimization controller

The core of the product. The controller decides, per task:

- when to optimize context;
- when to intervene in tool use;
- when to use stored experience;
- when to switch to another model;
- when to change nothing.

Learned controllers are compared with simple heuristics. Machine learning is used only where it measurably wins.

**Exit:** the controller beats no optimization, every single always-on optimization, and hand-written rules on cost per success at equal quality, including its own overhead.
**Research basis:** PRISM, GEPA, RouteLLM.

### Stage 17B — Multi-agent budget allocation

Allocate a fixed compute budget across several agents or small teams.

**Research basis:** Parallel Agent Teams.

### Stage 18 — Large-scale scientific validation

- 100 or more independent tasks.
- Several repositories.
- Several model families.
- Coding, research, and document agents.
- Comparison with existing optimization methods.
- Ablation studies.
- Uncertainty intervals.
- Full cost accounting.

**Exit:** reproducible evidence that Aurolio is effective, or a documented account of where it is not.
**Research basis:** ReproBridge, Beyond Prompts.

### Stage 19 — Universal Agent SDK

- OpenAI, Anthropic, Ollama, and OpenAI-compatible adapters.
- Support for popular agent frameworks.
- Stable Python SDK and API documentation.
- Installation from PyPI.
- Integration examples.

**Exit:** a supported agent can be connected in a few minutes.

### Stage 20 — Public release and pilot

- Aurolio v1.0.
- Public reproducible benchmarks.
- Technical report or paper.
- Documentation and demo.
- First external users, with savings measured on their workloads.

**Exit:** a finished public research and engineering project.
