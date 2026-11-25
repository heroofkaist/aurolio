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
