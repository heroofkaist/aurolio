# Stage 11J. Holdout test of the localizer hint: result

This report gives the result of the holdout test pre-registered in [stage11j_holdout_preregistration.md](stage11j_holdout_preregistration.md). The protocol, the hypothesis and the analysis were fixed there before any holdout inference, and this report follows that analysis.

**Result: inconclusive.** Neither arm repaired any of the 45 holdout tasks. The pre-registration defines this outcome as inconclusive. The hypothesis also gets no support: with the hint the model read and patched the right code more often, but no patch passed the tests, and the hint arm used 34% more compute.

## Run

- Protocol: [stage11j_localizerhint_holdout_turns20_qwen2.5-coder-14b.json](../../benchmarks/protocols/stage11j_localizerhint_holdout_turns20_qwen2.5-coder-14b.json), hash `2eed2cd46e9a…a148a5`
- Code: commit `d4d01c3`, tagged `stage11j-holdout-prereg`. The evidence manifest records this commit with a clean working tree.
- Time order: the pre-registration commit is dated 2026-12-02 00:08:47 +09:00. The run started at 00:10 and ended at 01:59 (1.81 hours of attempt wall time). It ran once, with `--require-clean-tree --authorize-holdout-evaluation`, and completed all 90 attempts.
- The protocol's `created_at` field (2026-12-02T09:00:00Z) is a label set when the protocol was frozen. It is later than the run and does not record when the protocol was written; the git history does.
- Evidence bundle: [stage11j_localizerhint_holdout_turns20_14b](../../benchmarks/evidence/stage11j_localizerhint_holdout_turns20_14b), which passes `aurolio verify-evidence`. Its `runs.jsonl` keeps the localizer record (hint, top file, top functions, overhead) for each hinted attempt.

## Pre-registered analysis

### 1–2. Repairs, paired comparison, compute per repair

| Arm | Verified repairs | Exact 95% interval | Total tokens | Compute | Compute per verified repair |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0/45 | 0–7.9% | 2.57M | $1.54 | undefined |
| Baseline + localizer hint | 0/45 | 0–7.9% | 3.63M | $2.07 | undefined |

Paired by task: no task gained and no task lost (McNemar p = 1). Compute includes the localizer's time.

### 3. By repository and by hint

| Group | Tasks | Repairs, baseline | Repairs, hint | Compute, baseline | Compute, hint |
| --- | --- | --- | --- | --- | --- |
| cachetools | 26 | 0 (0–13.2%) | 0 (0–13.2%) | $0.75 | $1.16 |
| Python-Markdown | 19 | 0 (0–17.6%) | 0 (0–17.6%) | $0.79 | $0.91 |
| Tasks with a hint | 34 | 0 (0–10.3%) | 0 (0–10.3%) | $1.13 | $1.66 |
| Tasks without a hint | 11 | 0 (0–28.5%) | 0 (0–28.5%) | $0.42 | $0.41 |

The localizer produced a hint for 34 tasks (all 26 cachetools tasks and 8 of 19 Markdown tasks), as the pre-run check found. On the 11 tasks without a hint both arms received the same prompt, and their attempts used exactly the same number of tokens (477,112 in each arm). At temperature 0, identical prompts gave identical token counts here.

### 4. Localization measures

| Measure | Baseline | Hint |
| --- | --- | --- |
| Attempts that read a file the upstream fix changed | 14/45 | 25/45 |
| Median turn of the first such read | 5.5 | 2 |
| Attempts that applied a patch | 9/45 | 29/45 |
| Patched attempts that changed a file the upstream fix changed | 8 | 20 |

The hint changed behaviour as it did on validation: the model reached the right file earlier and patched three times as often. Failures moved from rejected edits to wrong fixes:

| Failure | Baseline | Hint |
| --- | --- | --- |
| Patch applied, tests still fail | 6 | 21 |
| Edit rejected (target text not found or not unique) | 24 | 10 |
| Answered without a tool call | 4 | 7 |
| Context budget exhausted | 2 | 4 |
| Other (truncation, invalid arguments, turn limit) | 9 | 3 |

Localizer overhead was 146 ms per attempt (median), at most 23.8 s on a task whose tests run slowly, and 0.87% of the hint arm's wall time.

## Reading the result

The pre-registration lists three outcomes. *Inconclusive* is defined as no repair in either arm, which is what happened. The text for *not confirmed* ("equal or fewer repairs") also covers 0 against 0, and both readings say the same thing about the hypothesis: this run gives it no support. On these repositories the hint arm spent $0.53 more than the baseline and repaired nothing.

What the run does show:

- **The base rate on the holdout repositories is low.** The 14B baseline repaired 0/45 (at most 7.9%). This is in line with its validation rate of 5/235 over five runs: if both rates were equal, a run with no repair would have a probability of about 0.41.
- **The hint arm did worse than on validation.** On validation the hint arm repaired 8/94. If the hint arm's rate were the same on both task sets, 0/45 would have a probability of 0.04 (two-sided Fisher p = 0.054). This comparison was not pre-registered.
- **The hint moved the model to the right code, but the model then made wrong fixes.** 20 hinted attempts changed a file the upstream fix also changed, and all 20 failed.

## Exploratory analysis after the run

The following uses holdout ground truth (the files changed by the upstream fixes). It was not pre-registered and was computed only after the run.

1. **The localizer is weaker on holdout.** Its top file was a file the upstream fix changed in 23 of the 34 hinted tasks (cachetools 17/26, Markdown 6/8), against 47/47 on validation. Counting the 11 tasks without a hint, it named the right file for 23 of 45 holdout tasks. The scoring weights were tuned on the training repositories. All nine cachetools misses confuse neighbouring modules of the same package: `__init__.py` against one of the private modules that hold the decorator code (`_cached.py`, `_cachedmethod.py`, `_descriptor.py`, `_decorators.py`), in either direction. The two Markdown misses also name a neighbour (`core.py` for `inlinepatterns.py`, `blockparser.py` for `blockprocessors.py`).
2. **The holdout fixes are larger.** The upstream fixes change a median of 11 source lines on holdout, against 7 on validation and 10 on training.

Both points suggest that the holdout repositories are harder for this setup in two ways at once: localization is less accurate, and when it is right the fix is larger. Neither can be tested further on these tasks.

## Consequences

- The Stage 11H–11I result stands as a development-set result: on the repositories the localizer was built on, the hint reproducibly raised 14B repairs from about 1 to 4 per 47 tasks. It is not shown to transfer. Public claims are limited to that.
- The holdout is now spent for this intervention. A localizer v2, or a repair-side intervention after localization, can be developed on training and validation, but a new confirmatory test needs tasks that no stage has seen, for example newly mined repositories.
- With localization handled, the failures are wrong fixes (21 of 45 hinted attempts). Of the next steps, repair-side interventions and a stronger model are the most direct responses to that.
