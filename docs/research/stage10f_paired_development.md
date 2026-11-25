# Stage 10F paired development smoke test

The frozen [protocol](../../benchmarks/protocols/stage10f_three_arm_development_smoke.json) exercises the three arms required for the next independent evaluation. These training and validation tasks exercise the harness, budgets, accounting, and treatment parity before any prospective holdout run.

## Design frozen before execution

- Baseline uses unassisted repository navigation. Cheap symbol lookup and contextual retrieval share the same trigger policy, base prompts, tool schema, model, and task grader.
- Three tasks cover two repositories. The direct-file Python-RSA case is a negative control. The other Python-RSA case and the previously evaluated TinyDB query case can exercise navigation recovery.
- Each task runs once per arm in two repetitions. The arms rotate across tasks and the second repetition reverses the first group's task and arm order. This yields 18 attempts and identical mean order positions across arms. The paired analytical unit is the task, with two repeated measurements per arm.
- The installed Qwen 2.5 Coder 7B model is pinned by digest. The harness uses temperature zero. The model API does not pin a sampling seed in these runs.
- Limits are eight turns per attempt, 35 seconds per turn, 240 seconds and 120,000 tokens across the benchmark, and zero paid API billing. Local compute is modeled at $2 per hour.
- One task-free warm-up request, limited to two generated tokens and 30 seconds, is recorded as shared setup outside the timed attempts. Report setup time separately. Include every scheduled attempt and any budget stop in the comparison.
- Report verified passes, failed attempts, gate triggers, total tokens, wall time, and estimated cost per verified success. Report a per-success cost as undefined for an arm with zero verified successes. This small smoke test provides descriptive results. Independent quality and economic claims remain gated on separately graded holdout tasks.

## Reproduce

```sh
aurolio benchmark \
  --protocol benchmarks/protocols/stage10f_three_arm_development_smoke.json \
  --require-clean-tree --allow-local-inference \
  --output .tokenpilot/stage10f-three-arm/report.json \
  --export-evidence .tokenpilot/stage10f-three-arm/evidence
aurolio verify-evidence .tokenpilot/stage10f-three-arm/evidence
```
