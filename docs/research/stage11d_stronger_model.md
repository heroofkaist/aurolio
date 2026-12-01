# Stage 11D. Qwen2.5-Coder 14B baseline

Stage 11B ended with Qwen2.5-Coder 7B repairing only the direct-file control task, so the Stage 11B exit criterion could not be met. Stage 11D repeats the same frozen designs with Qwen2.5-Coder 14B, pinned by digest `9ec8897f747e…`. It answers two pre-registered questions:

1. Does a stronger model give a baseline worth optimizing on the hand-built tasks?
2. How do the baseline and the recommended Stage 11B setting (edit guard plus early stopping) perform on the 47 mined validation tasks from Stage 11C?

**Result:** the Stage 11B exit criterion is met on the hand-built tasks. A [turn-budget follow-up](#turn-budget-follow-up-8-vs-20-turns) then gave the first mined repairs: 2/47 with 20 turns. Early stopping lost both of them. The 14B baseline verified 3 of 5, and early stopping kept all three repairs at 32% lower compute per repair. On the mined validation tasks, both arms verified **0 of 47**. Early stopping cut tokens by 57% there. The mined tasks are much harder than the hand-built ones for this model.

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

## Turn-budget follow-up: 8 vs 20 turns

[The 20-turn protocol](../../benchmarks/protocols/stage11d_turn_budget_qwen2.5-coder-14b_turns20.json) is revision 2 of the mined validation protocol, with only the per-attempt turn limit raised from 8 to 20 and the overall budgets scaled so they cannot bind. The same 47 tasks, two arms and order were used. Mined-task attempts now also end when the prompt nears the 16,384-token reservation, instead of being truncated silently. The 8-turn run never came close to that limit (its largest prompt was 6,247 tokens against a 12,860-token guard), so it is unaffected. The [evidence bundle](../../benchmarks/evidence/stage11d_turn_budget_turns20/summary.json) passed all ten verifier checks with all 94 attempts executed.

| Arm | Turns | Verified repairs | Total tokens | Wall time | Local compute | Compute per verified repair |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 8 | 0/47 | 727,776 | 1,358 s | $0.7546 | undefined |
| Baseline | 20 | **2/47** | 3,317,043 | 3,475 s | $1.9306 | **$0.9653** |
| Edit guard + early stop | 8 | 0/47 | 312,691 | 781 s | $0.4341 | undefined |
| Edit guard + early stop | 20 | 0/47 | 312,691 | 812 s | $0.4511 | undefined |

- **More turns produced the first repairs on mined tasks.** With 20 turns the baseline verified 2 of 47 tasks (exact 95% interval 0.5%–14.5%). Both repairs needed a second patch after a failed test run:
  - `idna-b0d8f3c45d` succeeded at turn 12;
  - `more-itertools-49a4b3c94b` succeeded at turn 8.

  In the 8-turn run the same baseline had followed the same tool sequence on the second task and still failed. Its later generations are not fully deterministic.
- **The extra turns are expensive.** Tokens rose 4.6-fold. Attempts that went past turn 8 account for 3.29 M of the 3.32 M baseline tokens. 29 of 47 attempts used all 20 turns, and 4 ended at the context guard.
- **Early stopping lost both repairs.** Its stop rules fire before turn 8, so its runs with 8 and 20 turns used the same tokens and verified nothing. On `more-itertools-49a4b3c94b` it ended the attempt at the first failed test run, which the eventual repair needed to get past. On `idna-b0d8f3c45d` the first edit was rejected, so five turns passed without a successful edit and the no-edit rule fired.
- **Pre-registered margin.** The rule allowed early stopping to lose at most 5 percentage points of repairs. It lost 2 of 47 tasks, 4.3 points, which satisfies the rule as written. But that is every repair the baseline made. An absolute margin is too lenient when the base rate is this low. Future protocols will state the margin relative to the baseline's repairs, and will also require a minimum number of baseline repairs before the margin can be judged.
- **Integrity check.** One baseline attempt edited a test file inside the package (`more_itertools/tests/test_more.py`). The integrity check failed it, as designed.

### What this changes

The Stage 11B early-stopping limits came from attempts on hand-built tasks, which succeed on their first patch. On mined tasks, repairs come late, after a failed test run or a rejected edit, and those limits cut them off. Early stopping is therefore **not** a safe default for exploration-heavy tasks. Its cost saving is real only where first-patch success is the norm.

The trade-off is now measurable. A 20-turn budget buys a repair rate above zero at about $0.97 per repair. Early stopping buys a 91% token saving and gives up every repair. A per-task controller that predicts which regime a task is in is exactly the open question in Aurolio's hypothesis.

Next, on validation tasks only:

1. Revise the stop rules so that a rejected edit counts as progress, and allow one more patch after the first failed test run. Measure that against the 20-turn baseline. **Done in [Stage 11E](stage11e_early_stop_v2.md).**
2. Test an issue-style task description, which the turn budget cannot replace.
