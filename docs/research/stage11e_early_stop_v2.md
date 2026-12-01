# Stage 11E. Revised early-stopping rules

Stage 11D found that the Stage 11B early-stopping rules cut off the only two repairs on mined tasks. Both repairs came after a failed first patch:

- on `idna-b0d8f3c45d` the first edit was rejected, so five turns passed without a *successful* edit and the no-edit rule fired;
- on `more-itertools-49a4b3c94b` the rules stopped at the first failed test run, but the repair needed a second patch.

Stage 11E revises the rules and tests them with Qwen2.5-Coder 14B on both task sources.

**Result:** the revised rules (v2) kept every baseline repair on the hand-built tasks, at 16% lower compute per repair. On the mined tasks they preserved the late-repair path that v1 cut off, and used 71% fewer tokens than the 20-turn baseline. On the mined tasks, the repair counts themselves (v2 1/47, baseline 0/47) are within run-to-run variation, not an effect of the rules. **v2 replaces v1 as the recommended rule.** Confirming it still needs repeated runs.

*Update:* [Stage 11F](stage11f_variance_hint_devstral.md) repeated the mined comparison. Over three runs v2 and the baseline repair the same few tasks, and v2's token saving held at about 70%. With Devstral, however, v2 removed every mined repair, so the recommendation holds for Qwen2.5-Coder 14B only.

## Rules

[`aurolio.stopping.stop_policy_v2`](../../src/aurolio/stopping.py) changes two of the three v1 rules:

| Rule | v1 (Stage 11B) | v2 (Stage 11E) |
| --- | --- | --- |
| No progress | stop after 5 turns without a **successful** edit | stop after 5 turns without any edit **attempt** (a rejected edit counts) |
| Failed verification | stop at the **first** failed test run after an edit | stop at the **second** failed test run after an edit |
| Aborted generation | stop | stop (unchanged) |

v1 is unchanged and still available, including its policy string in evidence bundles. The new arms are `early_stop_v2` and `guarded_early_stop_v2`, the latter with the edit guard.

## Protocols

Both protocols were frozen before execution, with `qwen2.5-coder:14b` pinned by digest `9ec8897f747e…`, and compare `baseline` with `guarded_early_stop_v2`. Each re-runs the baseline instead of reusing an earlier one, because Ollama had updated itself from 0.40.16 to 0.40.19 since Stage 11D. The model weights are the same; the runtime is not.

- [Hand-built](../../benchmarks/protocols/stage11e_stopv2_handbuilt_qwen2.5-coder-14b.json): the five Stage 11B tasks, 10 attempts.
- [Mined, 20 turns](../../benchmarks/protocols/stage11e_stopv2_mined_turns20_qwen2.5-coder-14b.json): the 47 mined validation tasks, identical to the Stage 11D 20-turn protocol except for the arms. 94 attempts.

The criterion, fixed before the runs: v2 must keep every baseline repair on both task sets and lower compute per verified repair. If the baseline repaired nothing on a task set, that half of the criterion is inconclusive.

Both evidence bundles passed all ten verifier checks:

- [hand-built](../../benchmarks/evidence/stage11e_stopv2_handbuilt_14b/summary.json);
- [mined](../../benchmarks/evidence/stage11e_stopv2_mined_turns20_14b/summary.json).

## Results

| Task set | Arm | Verified repairs | Total tokens | Local compute | Compute per verified repair |
| --- | --- | --- | --- | --- | --- |
| 5 hand-built | Baseline | 3/5 | 41,749 | $0.0316 | $0.01052 |
| 5 hand-built | Edit guard + early stop v2 | **3/5** | 35,669 | $0.0264 | **$0.00880** |
| 47 mined, 20 turns | Baseline | 0/47 | 3,335,706 | $2.0972 | undefined |
| 47 mined, 20 turns | Edit guard + early stop v2 | 1/47 | 974,562 | $0.9495 | $0.9495 |

**Hand-built tasks: criterion met.** v2 kept all three baseline repairs (`rsa-assert-int-bool`, `rsa-byte-size-negative`, `rsa-int2bytes-fill-size`). It saved 15% of tokens and 16% of compute per repair. v1 saved 32% on the same tasks in Stage 11D, because it stopped one attempt that v2 allows to try a second patch.

**Mined tasks: criterion inconclusive, as pre-stated.** The baseline repaired nothing, so there was no repair for v2 to lose. Three observations matter more than the counts:

1. **The late-repair path survives.** v2 repaired `more-itertools-49a4b3c94b` at turn 8, after a failed first test run and a second patch. v1 stops this path at turn 5.
2. **The extra repair is not caused by v2.** Up to turn 8 the baseline made the same tool calls as v2, but its eighth-turn test run failed, and it went on to use all 20 turns. A stop rule can only end attempts; it cannot create a repair. The difference is generation variance. In Stage 11D the same 20-turn baseline repaired 2 of 47 tasks; here it repaired 0. Exact 95% intervals: 0–7.5% for 0/47 and 0.05–11.3% for 1/47.
3. **The cost saving is large and robust.** v2 used 71% fewer tokens and 55% less compute than the 20-turn baseline. On `idna-b0d8f3c45d` it ended at turn 11 on two consecutive invalid edit calls (the harness's invalid-argument limit, not a stop rule). The baseline failed that task anyway, after 20 turns and 107,204 tokens.

## Interpretation

| Rule set | Hand-built: repairs kept, saving | Mined: late repairs kept | Mined: token saving vs 20-turn baseline |
| --- | --- | --- | --- |
| v1 (Stage 11B/11D) | 3/3, −32% | 0 of 2 | −91% |
| v2 (Stage 11E) | 3/3, −16% | the late path survives (1 repair) | −71% |

v1 is cheaper but unsafe on exploration-heavy tasks. v2 gives up part of the saving on easy tasks in exchange for keeping second-patch repairs. That makes it the better default. A per-task controller could still choose between v1 and v2, which is the kind of decision Aurolio's hypothesis is about.

## Limits

- **Run-to-run variance is now the main obstacle.** At temperature zero, identical tool sequences produced different patches, and the 20-turn baseline gave 2/47 in one run and 0/47 in the next. Single runs of 47 tasks cannot resolve differences of one or two repairs. Future mined-task protocols need at least three repetitions per arm, a fixed sampling seed where the runtime supports one, and a pinned runtime version.
- The Ollama runtime changed between Stage 11D and Stage 11E. Comparisons within this stage are unaffected; comparisons across stages are confounded.
- One model, development tasks only. The holdout is untouched.
