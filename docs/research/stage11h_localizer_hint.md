# Stages 11H–11I. The localizer's hint in a model run

Stage 11G built a fault localizer that uses only the failing tests, the workspace and one test run. Offline, it ranked the file the upstream fix changed first in 47/47 validation tasks. Stage 11H asks the question that matters for cost: does its hint turn into verified repairs, as the perfect file hint of Stage 11F did?

**Result:** with the localizer's hint, Qwen2.5-Coder 14B repaired **4/47** mined validation tasks, against 1/47 for the baseline in the same run. Compute per verified repair fell from $1.72 to **$0.55** (−68%), localizer time included. That is most of the gain of the perfect file hint (6/47, $0.33), from an intervention that can be deployed. The paired within-run result (4 tasks gained, 1 lost, exact McNemar p = 0.375) is not significant on its own. Against the pooled 20-turn baseline of five runs (5/235), it is suggestive but still a single run.

**Repetition (Stage 11I):** a second run of the hint arm alone repaired **4/47** again, and the same four tasks. Over both runs the hint arm repaired 8/94 at $0.53 per repair. On those four tasks the hint succeeded in 8 of 8 attempts; the baseline succeeded in 1 of 20 over five runs. The one loss also reproduced: `idna-b0d8f3c45d`, which the baseline repairs in 4 of 5 runs, failed in both hinted runs.

## Protocol

The protocol was frozen and committed (`dfe8310`) before execution:

- [stage11h_localizerhint_mined_turns20_qwen2.5-coder-14b.json](../../benchmarks/protocols/stage11h_localizerhint_mined_turns20_qwen2.5-coder-14b.json), hash `93571e7afc91…`;
- model `qwen2.5-coder:14b`, digest `9ec8897f747e…`, Ollama 0.40.19, temperature 0;
- the 47 mined validation tasks, 20 turns, counterbalanced order;
- two arms, 94 attempts: `baseline` and `baseline_localizer_hint`.

The hint arm is the baseline plus one sentence that the localizer (`stage11g-localizer-v1`, weights unchanged since Stage 11G) writes before the attempt starts. For example: "The failing tests most likely exercise code in more_itertools/more.py (look at `interleave_evenly`, `interleave` first)." To produce it, the harness copies the workspace, runs the failing tests once in the sandbox and calls the localizer. The time this takes is added to the attempt's wall time, so it is in the cost. The upstream fix is never read. The hints given to the model are identical to those in the Stage 11G offline evaluation for all 47 tasks.

The evidence bundle [stage11h_localizerhint_mined_turns20_14b](../../benchmarks/evidence/stage11h_localizerhint_mined_turns20_14b/summary.json) passed all ten verifier checks. The run started at 20:44 and ended at 22:42 on 2026-12-01.

**A recording gap.** The run's `report.json` holds each attempt's localizer record (hint, top file, top functions, time). The evidence exporter at `dfe8310`, however, built run records from a fixed list of fields and dropped it. The bundle was kept as exported, because re-exporting would record a later commit than the one that ran. The records are in [stage11h_localizer_hints.json](../../benchmarks/localization/stage11h_localizer_hints.json), extracted from the same report and tied to the bundle's `runs.jsonl` hash. The exporter is fixed and tested for later runs. The localizer time is in the bundle either way, inside `wall_clock_ms`.

## Results

| Arm | Verified repairs | Total tokens | Local compute | Compute per verified repair |
| --- | --- | --- | --- | --- |
| Baseline (tests only) | 1/47 | 3,304,105 | $1.7234 | $1.7234 |
| Baseline + localizer hint | **4/47** | 3,866,627 | $2.1918 | **$0.5479** |

Localizer time was 201 ms per attempt (median), 661 ms at most and 10.4 s in total: 0.26% of the hint arm's wall time, or about $0.006.

**Paired, same run:** the hint arm gained 4 tasks and lost 1 (exact McNemar p = 0.375).

**Against all 20-turn baselines.** With this run the 14B 20-turn baseline has five runs on the same tasks, digest and runtime: 0, 2, 1, 1 and 1 repairs, or **5/235** (2.1%, exact 95% interval 0.7–4.9%) at $1.71 per repair. The hint arm's 4/47 (8.5%, 2.4–20.4%) lies above every one of those runs. A one-sided Fisher test gives p = 0.045. That test treats attempts from different runs as independent, so it is descriptive, not confirmatory.

**Against the perfect file hint** (Stage 11F, separate run): 6/47 at $0.33 per repair. The localizer hint reached two thirds of those repairs at 1.6 times the compute per repair, without upstream information.

### Which tasks

| Task | Baseline, this run | Localizer hint | File hint (11F) | Localizer: top file, first functions |
| --- | --- | --- | --- | --- |
| `more-itertools-f51a53bfd2` | – | **repaired**, turn 4 | repaired | `more.py`: `interleave_evenly`, `interleave` |
| `more-itertools-2e81a562fb` | – | **repaired**, turn 4 | – | `more.py`: `split_before` |
| `more-itertools-cf186b5de4` | – | **repaired**, turn 7 | repaired | `more.py`: `product_index`, `numeric_range.index` |
| `more-itertools-49a4b3c94b` | – | **repaired**, turn 7 | – | `more.py`: `_chunked_even_online`, `chunked_even`, … |
| `idna-b0d8f3c45d` | repaired | – | repaired | `core.py`: `decode`, `Codec.decode`, `IDNAError` |
| `idna-e00ed2854c` | – | – | repaired | `core.py`: `encode`, `IDNAError`, … |
| `more-itertools-def2d821c0` | – | – | repaired | `more.py`: `nth_permutation`, … |
| `more-itertools-ebe42b056e` | – | – | repaired | `recipes.py`: `all_equal`, … |

- `more-itertools-2e81a562fb` had never been repaired by the 14B model in any earlier archived run, with or without a hint.
- In all four repairs the localizer had ranked a function the fix changed first. That was true for 35 of the 47 tasks; none of the other 12 was repaired.
- The repairs came quickly, at turns 4–7, with one or two patches.
- The one loss, `idna-b0d8f3c45d`, is the task the baseline repairs most reliably: in 4 of its 5 runs. The fix is in `check_label`, which the localizer ranked seventh. Its hint named `decode` instead. The hinted attempt patched `core.py` four times and ran out of context at turn 12. A misleading function name is a plausible cause, but one run cannot separate it from run-to-run variance.

### How the hint changes the attempt

| Measure | Baseline | Localizer hint | File hint (11F) |
| --- | --- | --- | --- |
| Attempts that read the target file | 29/47 | 45/47 | 47/47 |
| Median turn of the first target read | 5 | 2 | 1 |
| Tokens spent before the first target read | 216,891 | 110,241 | 41,268 |
| Attempts that applied at least one patch | 22/47 | 39/47 | 37/47 |

The model follows the hint. The two hinted attempts that never read the target file are exactly the two tasks where the localizer's top file was wrong (`idna-5d156fc487`, `more-itertools-6ec3dbd953`; see Stage 11G). The first read comes one turn later than with the file hint, because the model first searches for the named functions.

Failure modes move from search to repair:

| Failure | Baseline | Localizer hint |
| --- | --- | --- |
| Tests still fail after the last patch | 10 | 19 |
| Context budget exhausted | 4 | 11 |
| Turn limit reached | 10 | 3 |
| Answered without a tool call | 9 | 5 |
| Edit rejected | 8 | 2 |
| Other | 5 | 3 |

With the hint, most failures are wrong fixes or long edit loops in a large file. In 11 attempts the edit loop ran out of context.

## Repetition (Stage 11I)

To check whether 4/47 was a lucky run, the hint arm was run once more, alone, with a protocol frozen before execution:

- [stage11i_localizerhint_only_mined_turns20_qwen2.5-coder-14b.json](../../benchmarks/protocols/stage11i_localizerhint_only_mined_turns20_qwen2.5-coder-14b.json), hash `af176ddd6fa6…`, committed in `50457f2`;
- same model digest, runtime, tasks, turn limit and localizer as Stage 11H; 47 attempts, from 22:51 to 23:53 on 2026-12-01.

A baseline arm was left out to keep the run to one hour; the baseline is the five archived 20-turn runs. A 2-task smoke run of the same design checked first that a bundle without a baseline arm exports and verifies. The bundle [stage11i_localizerhint_only_mined_turns20_14b](../../benchmarks/evidence/stage11i_localizerhint_only_mined_turns20_14b/summary.json) passed all ten checks, and it records the localizer field in `runs.jsonl`.

| Run | Verified repairs | Total tokens | Local compute | Compute per verified repair |
| --- | --- | --- | --- | --- |
| Hint, Stage 11H | 4/47 | 3,866,627 | $2.1918 | $0.5479 |
| Hint, Stage 11I | 4/47 | 3,972,432 | $2.0668 | $0.5167 |
| **Hint, both runs** | **8/94** (8.5%, 3.7–16.1%) | 7.84M | $4.2586 | **$0.5323** |
| Baseline, five 20-turn runs | 5/235 (2.1%, 0.7–4.9%) | | | $1.71 |

The hints were identical in both runs. The repaired tasks were also identical:

| Task | Hint, 11H | Hint, 11I | Baseline, five runs |
| --- | --- | --- | --- |
| `more-itertools-2e81a562fb` | repaired | repaired | 0/5 |
| `more-itertools-49a4b3c94b` | repaired | repaired | 1/5 |
| `more-itertools-cf186b5de4` | repaired | repaired | 0/5 |
| `more-itertools-f51a53bfd2` | repaired | repaired | 0/5 |
| `idna-b0d8f3c45d` | – | – | 4/5 |

Run-to-run variance, which moved the baseline between 0 and 2 repairs, did not change the hint arm's outcome on any task. The effect is therefore not a lucky run: on four tasks where the localizer names the changed function first, the hint turns a near-certain failure into a repair. On one task, where it names the wrong function, it turns a near-certain repair into a failure. Both hinted attempts on `idna-b0d8f3c45d` applied four patches to `core.py` and ran out of context at turn 12.

Pooled over both hint runs, 8/94 against 5/235 gives a one-sided Fisher p of 0.012. Attempts within a task are not independent, so the task-level table above is the better summary: four tasks gained in both runs, one lost in both.

The second run's other measures match the first: 45/47 attempts read the target file, 39/47 applied a patch, the median first target read came at turn 2, and the localizer took 185 ms per attempt (median), 0.24% of wall time.

## What this means

1. **Localization from the failing tests is a deployable, almost free intervention.** It costs about 0.2 s per attempt, needs no model call and no upstream information, and recovered most of the value of perfect localization in this run.
2. **The gain is reproducible.** The second run repaired the same four tasks. Net, the hint adds about three repairs per 47 tasks with this model: four gained, one lost.
3. **The bottleneck has moved.** Once the model is in the right place, it fails by writing the wrong fix or by exhausting the context while iterating on it. The next levers are repair-side: a tighter edit-and-test loop, reading only the named function rather than the file, and test-output feedback.
4. **Function names can mislead.** The only loss came from a task where the top-ranked function was wrong. A hint that names only the file when the function ranking is uncertain is a candidate refinement. It would have to be chosen on training tasks.

## Limits

- Two runs of the hint arm and five of the baseline; the effect rests on five tasks.
- One model. Devstral, which makes its first edit later and already repairs 5/47 without a hint, is untested with the localizer.
- All four repairs are in more-itertools, where the target file is large and a function name narrows the search the most.
- Validation tasks only. The localizer was not tuned on them, but they have now been used for a model run, so a confirmatory claim needs the holdout split with an externally committed protocol.
- Local compute is modelled as wall time at $2/h on one machine.
