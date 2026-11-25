# Stage 11A. Supervised context selection

Stage 10G could grade independent coding repairs, and its base arm solved 0/14. That denominator cannot support a cost-per-success claim. Stage 11A is a separate mechanism pilot on generated evidence-lookup cases with exact independent grading. The Stage 10G cases and outcomes supply no training labels.

## Related work and hypotheses

[Soup](https://github.com/razor-ai/soup) reports a memory-constrained LLM fine-tuning implementation. [Agent Lightning](https://arxiv.org/abs/2508.03680) trains agent models on execution experience. [RouteLLM](https://arxiv.org/abs/2406.18665) trains a selector for cost and quality. [LLMLingua](https://arxiv.org/abs/2310.05736) compresses prompts with controlled budgets. [GEPA](https://arxiv.org/abs/2507.19457) learns improved prompts from execution feedback. This pilot borrows the idea of learning from outcomes and tests it at Aurolio's intervention boundary. It is neither a replication nor a novelty claim.

1. A learned gate can safely route more cases to compact context than a fixed lexical rule across task forms and models.
2. An evidence-coverage heuristic could explain any apparent learned benefit if cases depend mostly on explicit identifiers and relationships.
3. Even if learned routing preserves answers and uses fewer tokens, data collection and local cache or decode costs can erase the economic gain.

## Protocol fixed before inference

- Train on 30 seeded generated tasks with three record domains. Each has 12 shuffled identifiers and an exact private answer. Validation has 18 separately seeded tasks with disjoint answers and task IDs, using the same generator. Broad real-world or unseen-family generalization requires a separate sealed dataset.
- Run paired full-context and fixed two-record lexical retrieval on each task with alternating order after seeded shuffling. Lookups, three-record ordered answers and redirect lookups exercise different evidence coverage. All conditions use the same task, prompt template and exact grader, with whitespace normalized between comma-separated codes.
- Fit five scalar parameters with deterministic L2-regularized logistic regression on Qwen2.5-Coder 7B paired development outcomes. Label compact as eligible if it succeeds and consumes fewer input tokens. Features are available before execution and contain neither the answer nor the outcome. Freeze weights and threshold 0.65 before either validation model runs. Qwen3 4B receives no fitting or threshold selection.
- Compare always-full, always-compact, a single-record/no-relationship heuristic, and the learned policy. The last two are replay estimates using each selected arm's observed attempt. They are not independently executed end-to-end policy runs. Model digests, generator hashes, choice, failures, usage and wall times are saved. Only the two installed models are invoked, with 2,048 context tokens, up to 48 generated tokens, temperature zero and seed 42. Cap the run at 132 scored requests, two warmups, a 30-second request timeout and a 600-second wall budget.
- Primary local economics are total elapsed time converted at an illustrative $2/hour divided by exact successes. Include failed attempts and measured learned gate time. Report fit and development-label acquisition separately and with overall cost. Balanced ordering and warmup reduce, but do not eliminate, cache and timing confounding. Per-task comparisons on just 18 cases per model are descriptive.
- Advance the algorithm only if both models preserve full-context successes case-by-case, the learned gate estimates at least 20% lower cost per success than full context, and it improves on the heuristic at matching quality. Acquisition must then amortize at realistic volume and the result must repeat in a larger independent benchmark. A compact-context gain shared by the heuristic is a compression result.

```bash
python -m aurolio.context_policy_pilot --output .tokenpilot/stage11a-context-policy
```

## Qwen3 output-format diagnostic

The frozen first run found zero Qwen3 successes and the model returned 48 output tokens on all 36 attempts. An inspected full-context case ended with `done_reason=length` at both 48 and 192 tokens. A generic code-format JSON schema allowed that single case to return the exact answer with the original 48-token limit. This is a follow-up hypothesis about output constraints. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

The diagnostic freezes the original Qwen3 digest, controller weights, and generation options. It uses 18 fresh seeded tasks with disjoint answer values and compares unconstrained and structured outputs in separate blocks. Both blocks run the same full and compact contexts. The schema restricts only the shape and count of codes or `UNKNOWN`. Exact grading still compares the value with the hidden oracle. Success and length stops are the primary diagnostic metrics. Timing comparisons across the two blocks are confounded by execution order. The diagnostic uses up to 72 scored calls and one warmup, within 300 seconds.

```bash
python -m aurolio.context_policy_pilot --diagnose-qwen3-from .tokenpilot/stage11a-context-policy \
  --output .tokenpilot/stage11a-qwen3-diagnostic
```

## Observed results

The initial experiment completed 132 scored local model requests. The frozen [case-level report](../../benchmarks/stage11a_context_policy_report.json) includes the fitted controller, model digests, per-pair outcomes, and hashes. Training-label acquisition took 48.0 seconds on this machine, and the logistic fit took 12.2 ms.

| Model and run | Full | Always compact | Static heuristic | Learned gate |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder 7B, original | 14/18 | 8/18 | 14/18 | 14/18 |
| Qwen3 4B, original | 0/18 | 0/18 | 0/18 | 0/18 |
| Qwen3 4B, fresh diagnostic, unconstrained | 0/18 | 0/18 | 0/18 | 0/18 |
| Qwen3 4B, fresh diagnostic, schema constrained | 10/18 | 8/18 | 10/18 | 10/18 |

On Qwen2.5-Coder 7B, the learned gate cut reported input tokens by 26.0% and estimated execution cost per success by 20.3% versus full context, with zero paired regressions. The heuristic and learned gate selected identical inputs on all 18 cases. The heuristic had marginally lower measured overhead. Charging label acquisition and fitting to this run changes the learned estimate from $0.000690 to $0.002595 per success, against $0.000866 for full context. Extrapolating the same mix and times requires roughly 195 tasks to recover acquisition versus full context. This is a conditional estimate on a small generated set.

In the fresh Qwen3 diagnostic, all 36 unconstrained attempts stopped at the token limit. The schema-constrained block had zero length stops. Full context returned 10 exact answers under the same token budget, and the learned and hand-written policies again chose the same inputs on all 18 tasks. The result supports using output contracts as a baseline in this harness. The generated cases and block order limit the inference. The [diagnostic report](../../benchmarks/stage11a_qwen3_diagnostic_report.json) contains the full scored attempts.

## Research decision

The controller remains experimental because the pilot found no advantage over the hand-written policy. The comparison used locally generated fixtures and two frozen language models. It establishes neither broad cost savings nor a benefit from language-model fine-tuning.

The [Stage 10G coding evidence](../../benchmarks/evidence/stage10g_sealed_readiness/summary.json) identifies a more consequential target. The baseline hit the tool-error recovery limit in 12/14 attempts and submitted zero valid patches. That label covers tool execution errors including missing paths. It does not identify invalid JSON as the cause. On development tasks, collect typed tool errors and retain recovery actions whose downstream patches pass independent tests. Evaluate a small supervised adapter on this data against the same unmodified model with constrained outputs and a deterministic recovery rule. Use sealed repositories with independent graders and keep the 20% net cost reduction, paired quality, and overhead criteria fixed before evaluation. Compare successful repairs and total measured cost, including rejected actions and training-data acquisition.
