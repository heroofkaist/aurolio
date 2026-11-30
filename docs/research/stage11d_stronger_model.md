# Stage 11D. Qwen2.5-Coder 14B baseline

Stage 11B ended with Qwen2.5-Coder 7B repairing only the direct-file control task, so the Stage 11B exit criterion could not be met. Stage 11D repeats the same frozen designs with Qwen2.5-Coder 14B, pinned by digest `9ec8897f747e…`. It answers two pre-registered questions:

1. Does a stronger model give a baseline worth optimizing on the hand-built tasks?
2. How do the baseline and the recommended Stage 11B setting (edit guard plus early stopping) perform on the 47 mined validation tasks from Stage 11C?

**Result:** the Stage 11B exit criterion is met on the hand-built tasks. The 14B baseline verified 3 of 5, and early stopping kept all three repairs at 32% lower compute per repair. On the mined validation tasks, both arms verified **0 of 47**. Early stopping cut tokens by 57% there. The mined tasks are much harder than the hand-built ones for this model.

## Exit criterion on hand-built tasks

[Protocol](../../benchmarks/protocols/stage11b_stronger_model_qwen2.5-coder-14b.json) (frozen before the run): the five Stage 11B development tasks, arms `baseline`, `early_stop` and `guarded_early_stop`, Latin-square order, 15 attempts. The pre-registered criterion was that the baseline verifies at least 3 of 5 tasks. The [evidence bundle](../../benchmarks/evidence/stage11b_stronger_model_14b/summary.json) passed all ten verifier checks.

| Arm | Verified repairs | Total tokens | Wall time | Compute per verified repair |
| --- | --- | --- | --- | --- |
| Baseline | **3/5** | 41,763 | 61.4 s | $0.01138 |
| Early stop | 3/5 | 28,869 | 42.0 s | $0.00778 |
| Edit guard + early stop | 3/5 | 28,869 | 42.2 s | $0.00781 |

- **Criterion met.** The 14B baseline repaired `rsa-assert-int-bool`, `rsa-byte-size-negative` and `rsa-int2bytes-fill-size`. In Stage 11B the 7B model repaired only the first. The two new repairs follow the same path: a `search_code` call, then `read_file`, `apply_patch`, and `run_tests`.
- **Early stopping lost no repair** and cut compute per repair by 32%. All of the saving came from `tinydb-operations-increment-type`. There the baseline spent 16,787 tokens on three more patch-and-test cycles after its first failing test run, without success. Early stopping ended the attempt at 3,893 tokens.
- **The edit guard never fired.** Its attempts matched early stop token for token.
- `tinydb-queries-matches-flags` failed in all arms. The model ended its turns with text instead of tool calls.

## Mined validation tasks

[Protocol v2](../../benchmarks/protocols/stage11c_mined_validation_qwen2.5-coder-14b_v2.json) covers the 47 mined validation tasks (more-itertools, idna and tomli). The arms are `baseline` and `guarded_early_stop`, in alternating order, for 94 attempts. Reads are bounded to 150 lines and tests run in the sandbox. The context reservation is 16,384 tokens and output is capped at 1,024 tokens per turn.

The analysis was fixed before the run:

- the baseline repair rate with a 95% interval clustered by repository;
- repairs lost by early stopping, which may be at most 5 percentage points;
- cost per verified repair for each arm.

[Revision 1](../../benchmarks/evidence/stage11c_mined_validation_14b_v1_aborted/summary.json) used 4,096 output tokens per turn and stopped after 39 of 94 attempts. One generation outran the 180-second turn timeout, its token use could not be verified, and the runner halted as designed; the verifier rejected the bundle. Revision 2 changes only the output cap. Its [evidence bundle](../../benchmarks/evidence/stage11c_mined_validation_14b_v2/summary.json) passed all ten verifier checks with all 94 attempts executed.

| Arm | Verified repairs | Target localized | Patch applied | Total tokens | Wall time | Local compute |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | **0/47** | 26/47 | 21/47 | 727,776 | 1,358 s | $0.7546 |
| Edit guard + early stop | 0/47 | 18/47 | 12/47 | 312,691 | 781 s | $0.4341 |

Pre-registered analysis:

1. **Baseline repair rate: 0/47.** The exact two-sided 95% upper bound is 7.5%, and repository clustering cannot change an interval with no successes.
2. **Repairs lost by early stopping: 0**, trivially, because there were none to lose. The 5-point margin is met but uninformative.
3. **Cost per verified repair is undefined in both arms.** Early stopping spent 57% fewer tokens and 42% less compute on the same zero outcome.

Why the baseline failed:

- **The turn budget binds.** 45 of 47 baseline attempts used all 8 turns. The baseline's tool calls were 131 `search_code`, 95 `read_file`, 67 `apply_patch`, 33 `run_tests` and 33 `list_files`.
- **Wrong fixes in the right place.** Of the 20 attempts that ended with failing tests, 14 had edited the file the upstream fix changed.
- **Edits that did not apply.** Nine attempts ended with a rejected edit: the patch target did not match the file.
- **No pattern by defect kind.** The model localized the target in about half of both the behavior and missing-API tasks.

## Interpretation

The two task sources lead to opposite conclusions for the same model, and they differ in more than one way:

- **Task specification.** A hand-built task describes the defect and names the function to fix. A mined task names only the failing tests, so the agent has to infer the intended behaviour.
- **Code size.** The hand-built files are short. Mined source files have a median of about 80 KB, so the agent has to search and read in 150-line pieces.
- **Turn budget.** Eight turns suffice for read → patch → test on a short file. They are not enough to search a large file, read the test and the code, patch, and retry.

This run cannot separate these factors. What it does show is that results on hand-built, hint-rich tasks do not carry over to test-only upstream tasks. An optimization study needs both kinds of task, and it must report which kind each result comes from.

Early stopping was the only intervention with a consistent effect across both models and both task sources. It never lost a repair and always lowered cost.

## Next steps

On mined validation tasks only, never the holdout, run single-factor follow-ups so that each factor is identified separately:

1. **Turn budget:** 8 vs 20 turns.
2. **Task specification:** test-only vs an issue-style description that names the defective behaviour without the fix.
3. **Model:** a third model family through an API adapter.

Stage 11B's exit criterion is met with 14B on the hand-built tasks. The mined tasks become usable for cost-per-success comparisons once some setting gives the baseline a non-zero repair rate on them.
