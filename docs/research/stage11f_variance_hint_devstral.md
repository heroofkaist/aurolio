# Stage 11F. Run-to-run variance, file hints and a second model family

Stage 11E left three open questions:

1. Are the mined-task differences between baseline and early-stopping rules v2 real, or run-to-run variance?
2. Does Qwen2.5-Coder 14B fail on mined tasks because it cannot find the code or because it cannot fix it?
3. Do the results hold outside the Qwen family?

Stage 11F answers each with a frozen protocol. All four protocols ran in one batch on 2026-12-01, on the same machine and with the same Ollama runtime (0.40.19) as Stage 11E.

**Results:**

- **Variance.** Across three runs, v2 and the 20-turn baseline repair the same small number of mined tasks: 2/141 for v2 and 4/188 for the baseline, with overlapping intervals. v2 uses 70% fewer tokens in every run.
- **Finding the code.** Naming the file that the upstream fix changed raised the 14B baseline from 1/47 to **6/47** verified repairs. The hint lost none of the baseline repairs, and compute per verified repair fell by 80%. The main obstacle on mined tasks is finding the code, not fixing it.
- **Second model family.** Devstral (Mistral family, 23.6B) repaired 4/5 hand-built and **5/47** mined tasks without any hint, more than Qwen2.5-Coder 14B. But early-stopping rules v2 **lost all five** of its mined repairs. Devstral makes its first edit at turn 8 (median), and the no-progress rule fires after five turns. Stop thresholds tuned on one model do not transfer to another.

## Protocols

All four protocols were frozen in commit `b789fb0` before execution. Each pins its model by digest:

- `qwen2.5-coder:14b`: `9ec8897f747e…`
- `devstral:latest`: `9bd74193e939…`, Q4_K_M, native tool calling

| Protocol | Model | Tasks | Arms | Attempts |
| --- | --- | --- | --- | --- |
| [Repetitions](../../benchmarks/protocols/stage11f_stopv2_mined_turns20_rep2_qwen2.5-coder-14b.json) | 14B | 47 mined, 20 turns | baseline, guarded_early_stop_v2; 2 repetitions, second in reversed order | 188 |
| [File hint](../../benchmarks/protocols/stage11f_filehint_mined_turns20_qwen2.5-coder-14b.json) | 14B | 47 mined, 20 turns | baseline, baseline_file_hint | 94 |
| [Devstral, hand-built](../../benchmarks/protocols/stage11f_stopv2_handbuilt_devstral.json) | devstral | 5 hand-built, 8 turns | baseline, guarded_early_stop_v2 | 10 |
| [Devstral, mined](../../benchmarks/protocols/stage11f_stopv2_mined_turns20_devstral.json) | devstral | 47 mined, 20 turns | baseline, guarded_early_stop_v2 | 94 |

The `baseline_file_hint` arm is identical to the baseline, except that the task description adds one sentence: "The code to fix is in `<file>`." The file is the package source file that the upstream fix changed. Turn timeouts were raised for devstral (300 s and 400 s) because it is larger. All other settings match Stage 11E.

All four evidence bundles passed all ten verifier checks:

- [repetitions](../../benchmarks/evidence/stage11f_stopv2_mined_turns20_14b_rep2/summary.json);
- [file hint](../../benchmarks/evidence/stage11f_filehint_mined_turns20_14b/summary.json);
- [devstral, hand-built](../../benchmarks/evidence/stage11f_stopv2_handbuilt_devstral/summary.json);
- [devstral, mined](../../benchmarks/evidence/stage11f_stopv2_mined_turns20_devstral/summary.json).

## 1. Run-to-run variance (Qwen2.5-Coder 14B)

The table pools the two new repetitions with the Stage 11E run. It also includes the baseline arm of the file-hint protocol, which is the same 20-turn baseline. All runs use the same model digest and runtime.

| Run | Baseline repairs | Baseline tokens | v2 repairs | v2 tokens |
| --- | --- | --- | --- | --- |
| Stage 11E | 0/47 | 3,335,706 | 1/47 | 974,562 |
| 11F repetition 1 | 2/47 | 3,290,506 | 1/47 | 1,002,381 |
| 11F repetition 2 | 1/47 | 3,308,062 | 0/47 | 991,465 |
| 11F file-hint protocol | 1/47 | 3,368,431 | – | – |
| **Pooled** | **4/188 (2.1%)** | **13.3M** | **2/141 (1.4%)** | **3.0M** |
| Compute per verified repair | $1.71 | | $1.20 | |

Exact 95% intervals are 0.6–5.4% for the baseline and 0.2–5.0% for v2. Repair counts vary from 0 to 2 per run even at temperature 0 with a pinned digest and runtime. The two rules cannot be told apart on repairs at this sample size. The token saving does not vary: v2 used 69–71% fewer tokens in every run.

Every mined repair across the four runs is one of two tasks:

| Task | Baseline | v2 | Comment |
| --- | --- | --- | --- |
| `idna-b0d8f3c45d` | 3 of 4 runs | 0 of 3 | The v2 arm fails the same way in all three runs (see below). |
| `more-itertools-49a4b3c94b` | 1 of 4 | 2 of 3 | Repaired at turn 8 after a second patch; v1 would stop at turn 5. |

On `idna-b0d8f3c45d` the two arms make identical tool calls for nine turns. At turn 10 the baseline re-reads the file and then repairs it, while the v2 arm sends two malformed `apply_patch` calls and ends at the harness's limit of two invalid-argument recoveries. No stop rule fires. The bundles do not record tool-result text, so the divergence cannot be attributed to the edit guard's different tool feedback rather than to generation variance. Because it reproduced in all three runs, though, variance alone is unlikely to explain it.

**Conclusion:** on mined tasks, v2 keeps its cost advantage robustly, but the repair data are too sparse for a claim either way. Neither arm is shown to repair more.

## 2. File hint (Qwen2.5-Coder 14B)

| Arm | Verified repairs | Total tokens | Local compute | Compute per verified repair |
| --- | --- | --- | --- | --- |
| Baseline (tests only) | 1/47 | 3,368,431 | $1.6511 | $1.6511 |
| Baseline + file hint | **6/47** | 4,081,653 | $2.0032 | **$0.3339** |

The hint arm repaired every task the baseline repaired, plus five more: `idna-e00ed2854c` and four more-itertools tasks. Paired, the result is 5 discordant tasks to 0, with an exact McNemar p of 0.062. Single-run evidence at α = 0.05 falls just short of significance. However, 6/47 lies outside the whole range of the four baseline runs (0–2/47). The exact interval for the hint arm is 4.8–25.7%.

The hint works through localization:

| Measure | Baseline | File hint |
| --- | --- | --- |
| Attempts that read the target file | 29/47 | 47/47 |
| Median turn of the first target read | 5 | 1 |
| Tokens spent before the first target read | 216,933 | 41,268 |
| Attempts that applied at least one patch | 22/47 | 37/47 |

The hint arm used 21% more tokens in total, because more attempts reached the edit-and-test loop instead of ending early. Even so, compute per verified repair fell by 80%.

This answers the question left open in Stage 11D. In 14 of 20 failed attempts there, the model had already edited the right file. With the hint, 41 of 47 attempts still fail: the model reaches the code but writes a wrong fix. Finding the code is the larger obstacle, but not the only one.

**What this means for Aurolio:** localization interventions are worth testing on mined tasks. Examples are repository maps, symbol search, and mapping a failing test to the code it calls. The hint is an upper bound for such interventions, not an intervention itself, because it uses the upstream fix. A real localizer must reach the file without it.

## 3. Devstral, a second model family

| Task set | Arm | Verified repairs | Total tokens | Local compute | Compute per verified repair |
| --- | --- | --- | --- | --- | --- |
| 5 hand-built | Baseline | **4/5** | 51,150 | $0.0826 | $0.0207 |
| 5 hand-built | Edit guard + early stop v2 | 3/5 | 48,000 | $0.0748 | $0.0249 |
| 47 mined, 20 turns | Baseline | **5/47** | 2,846,784 | $4.0788 | $0.8158 |
| 47 mined, 20 turns | Edit guard + early stop v2 | **0/47** | 566,229 | $0.8049 | undefined |

**Devstral is the stronger repair model.** It repaired 4/5 hand-built tasks, against 3/5 for the 14B model, and 5/47 mined tasks without a hint (exact interval 3.5–23.1%), against 0–2/47 for 14B. All five mined repairs are in more-itertools, and two of them (`ebe42b056e`, `f51a53bfd2`) are also among the 14B file-hint repairs. It is slower on this machine: about 2.6 ms of wall time per token on mined tasks, against about 0.84 ms for 14B. Its compute per verified repair on mined tasks ($0.82) is still lower than the pooled 14B baseline ($1.71), because it repairs more.

**Early-stopping rules v2 fail on devstral.** v2 lost every mined repair (5 discordant tasks to 0, exact McNemar p = 0.062) and one hand-built repair (`rsa-byte-size-negative`). In 42 of 47 mined attempts it ended with the no-progress rule: five turns without an edit attempt. The reason is how devstral explores:

| Model | Baseline attempts that edited | Median turn of the first edit | Attempts whose first edit came after turn 5 |
| --- | --- | --- | --- |
| Qwen2.5-Coder 14B (11F repetitions) | 66/94 | 3 | 6 |
| Devstral | 33/47 | 8 | 31 |

All five devstral repairs made their first edit at turn 6 or later. The no-progress threshold was set from Qwen traces, and it ends devstral attempts that are still exploring productively.

Devstral also ends many attempts by answering in prose without calling a tool. That happened in 23 of 47 mined baseline attempts, after the harness's two no-tool recoveries. The canonical prompt was written and tuned for Qwen models.

## Interpretation

| Question | Answer |
| --- | --- |
| Does v2 lose or add mined repairs with 14B? | Not measurable: 2/141 v2 against 4/188 baseline, overlapping intervals. The −70% token saving is robust across three runs. |
| Is the 14B bottleneck on mined tasks localization or repair? | Mostly localization. Naming the file raises repairs from 1/47 to 6/47 and lowers compute per repair by 80%. |
| Do the results transfer to another model family? | Partly. Devstral is a stronger baseline, but v2 removes all of its mined repairs. Stop thresholds are model-specific. |

The third answer bears most directly on Aurolio's central hypothesis. The same intervention (early-stopping rules v2) reduces cost at no measurable loss for one model and removes every mined repair for another. A fixed rule cannot be the default across models. A controller has to condition on at least the model, for example by setting the no-progress threshold from the model's own distribution of first-edit turns. That is the Stage 17 design question, now backed by data.

## Limits

- One run each for the file hint and the devstral protocols. The paired results (5–0 in both) are suggestive at p ≈ 0.06, not confirmatory.
- The file hint uses information from the upstream fix. It measures the value of perfect localization, not an intervention that Aurolio can deploy.
- Devstral ran with a prompt and harness tuned on Qwen models. Its no-tool failures may be partly a prompt-format effect.
- Development tasks only; the holdout is untouched. All mined repairs come from two of the three validation repositories.
- Local compute is modelled as wall time at $2/h on one machine. Devstral's higher compute per token reflects this machine, not a price list.
