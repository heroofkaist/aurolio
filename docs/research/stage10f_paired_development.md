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

## Accounting correction and second frozen run

The evidence verifier rejected the initial run. One response took the aggregate from below the frozen 120,000-token cap to 121,293 tokens. The schedule recorded all 18 attempts, including attempts that were stopped or skipped. Treat those measurements as a budget regression diagnostic.

[Protocol v2](../../benchmarks/protocols/stage10f_three_arm_development_smoke_v2.json) freezes the same tasks, arms and order with a 200,000-token ceiling and a 4,096-token context reservation. The runner reserves the full input window before each request and limits generated tokens to the remaining balance. It stops on unverified provider usage while retaining observed counts. The first run and v2 are separate experiments. Use the v2 filename and a fresh output directory when reproducing the second run. [Ollama model options](https://docs.ollama.com/modelfile)

## Verified v2 results

The complete v2 attempt matrix and evidence bundle passed verification. All 18 attempts produced provider telemetry. The run used 139,738 of 200,000 tokens. The one-time warm-up took 0.917 seconds, equivalent to about $0.000510 at the configured local rate. The table reports attempt costs and excludes this shared warm-up.

| Arm | Verified repairs | Target localized | Total tokens | Modeled local compute | Compute per verified repair |
| --- | --- | --- | --- | --- | --- |
| Baseline | 2/6 | 2/6 | 35,552 | $0.01097 | $0.00548 |
| Cheap symbol lookup | 2/6 | 4/6 | 63,080 | $0.03021 | $0.01511 |
| Adaptive contextual retrieval | 4/6 | 6/6 | 41,106 | $0.03142 | $0.00786 |

Adaptive retrieval verified both additional repairs on the same task, the Python-RSA byte-size validation case. All three arms passed both direct-file control attempts. TinyDB was localized in both adaptive attempts and remained unsolved in every arm. Adaptive retrieval cost about 43% more per verified success than baseline and about 48% less than cheap lookup. These comparisons use three unique tasks and two repetitions. They inform the design of the next independent evaluation.

[Verified v2 evidence](../../benchmarks/evidence/stage10f_three_arm_development_v2/summary.json) · [Independent holdout readiness](stage10f_holdout_readiness.md)
