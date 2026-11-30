# Related work and research hypothesis

This page places Aurolio among related work and states the hypothesis it is built to test. It is a working draft. It does not claim that the approach is new: a systematic literature search has not been done, and similar controllers may already exist.

## Optimization levers in existing work

Each line of work below improves one lever of agent cost or quality. Aurolio does not reimplement them. It uses them as a set of candidate interventions and as baselines.

- **Environment.** EnvOpt [li2026envopt] changes what the agent operates on: data layout, indexes, and navigation aids. The model and harness stay fixed.
- **Harness.** Agency [park2026agency] interposes between an agent and its model and tools, and applies system optimizations without changing the model. Beyond Prompts [zhao2026beyondprompts] measures how much harness prompts and middleware matter, and its code includes several optimizers (PRISM, BetterHarness, GEPA, MIPROv2).
- **Experience.** Evolver [zhang2026evolver] turns exploration into structured, reusable assets. WikiTrace [lee2026wikitrace] shows that unverified memory can degrade an agent, and links each insight to its source trajectory so it can be checked before reuse.
- **Prompt and context compression.** LLMLingua [jiang2023llmlingua] compresses prompts under a token budget.
- **Model selection.** RouteLLM [ong2024routellm] learns to route between a strong and a cheap model.
- **Strategy and prompt search.** GEPA [agrawal2025gepa] and MIPROv2 [opsahlong2024miprov2] search over instructions using execution feedback.
- **Learning from trajectories.** Agent Lightning [luo2025agentlightning] trains agents on their own execution data.
- **Compute allocation.** Parallel Agent Teams [wang2026parallelteams] studies how to split a fixed test-time budget across agents.
- **Reproducibility.** ReproBridge [wang2026reprobridge] builds reproducible artifacts for ML research.

Keys refer to entries in [`references.bib`](references.bib).

## Gap that Aurolio studies

Most of the works above evaluate one lever, usually applied to every task. In practice, an intervention has a cost: an index has to be built, a learned gate needs training data, compression can drop facts the task needs, and a cache write is billed before any read saves money. Aurolio's own pilots show that one intervention can help some tasks and hurt others:

- In [Stage 11A](stage11a_learned_context_policy.md), compacting context for every case broke 7 of 18 answers, but compacting selectively cut input tokens by 26.0% with no paired regressions (18 generated tasks, one 7B local model).
- In [Stage 9B](stage9b_navigation_cost_pilot.md), a static navigation index roughly tripled tokens on two tasks with no gain in success.

These are small pilots. They motivate the question; they do not answer it.

## Hypothesis

> An adaptive, cost-aware controller that decides **whether**, **which**, and **how much** optimization to apply to each task achieves lower cost per successful task than (a) no optimization, (b) any single optimization applied to all tasks, and (c) simple hand-written rules, without a meaningful drop in success rate. The comparison counts all overhead, including the controller itself.

The primary metric is cost per successful task:

$$
C_{\text{success}} = \frac{C_{\text{total}}}{N_{\text{successful}}}
$$

$C_{\text{total}}$ includes every attempt (including failures and retries), optimizer and controller calls, cache writes and reads, indexing, and training-data acquisition. When $N_{\text{successful}} = 0$ the metric is undefined; it is not reported as zero or infinity.

## What would refute the hypothesis

The hypothesis is rejected for a workload if any of these hold on a sealed evaluation:

- A fixed heuristic matches the controller at equal quality. Stage 11A already found this for context selection, so the learned gate was not adopted.
- The controller's own overhead or data acquisition erases the saving at realistic task volumes.
- Success rate falls below the non-inferiority margin fixed before the run.
- The benefit does not transfer to a second repository, task family, or model family.

A negative result is still a result. Stage reports record it with the same detail as a positive one.

## Open questions

- Which features available before execution predict whether an intervention will pay off?
- How should the controller account for interventions whose cost is paid once and recovered over many tasks (indexes, experience stores, caches)?
- How can stored experience be invalidated when the code or tools it describes change?
- Which literature methods can be run as faithful baselines in Aurolio's harness, and which only as "inspired by" variants?
