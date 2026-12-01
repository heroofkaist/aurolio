# Stage 11G. A fault localizer from failing tests, evaluated offline

Stage 11F showed that localization is the main obstacle for Qwen2.5-Coder 14B on mined tasks. Telling the model which file the upstream fix changed raised its repairs from 1/47 to 6/47. That hint, however, comes from the fix itself and cannot be deployed.

Stage 11G builds the deployable counterpart: a localizer that ranks files and functions using only what an agent has at the start of a task. It is evaluated offline, without any model call, to decide whether a model run is worth its cost.

**Result:** on the 47 validation tasks, which were not used for tuning, the localizer ranks the file the upstream fix changed first in **47/47** tasks. It puts a function the fix changed among its top three in **40/44** (91%). The 14B baseline agent never opened the right file in 18 of those 47 attempts; the localizer ranks it first in all 18. A model run with a localizer hint is therefore worth doing. It is the next step.

## Method

[`aurolio.localizer`](../../src/aurolio/localizer.py) uses only the standard library. Its inputs are:

- the agent workspace;
- the failing test ids, which the task description already names;
- optionally, the output of one run of the failing tests. The agent can produce this itself with `run_tests`.

It never reads the upstream fix, the commit message or a grader. It combines five signals into a score per function and per file:

| Signal | Weight | Example |
| --- | --- | --- |
| Traceback frames in project source | 6 for the deepest frame, 3 for the others | `more.py:812 in _islice_helper` |
| Names the failing test calls or references | 2 per call, 1 per reference | `mi.batched(...)` → `_batched` via the alias `batched = _batched` |
| Tokens of the test class and method names | 1.5 | `BucketTests` → `bucket` |
| Test module name | 2, file level only | `tests/test_recipes.py` → `recipes.py` |
| Callees of the five best functions | 40% of the caller's score, split among callees | `sample` → `_sample_counted` |

Two rules keep the signals precise:

- A name used through the project module (`idna.encode`) or imported from it resolves only to top-level definitions. Without this rule, `Codec.encode` got the same credit as `encode`.
- A missing name (`AttributeError: ... no attribute 'partitions'. Did you mean: 'partition'?`) credits the definition Python suggests and files that define related names.

The CLI exposes it as `aurolio localize WORKSPACE --tests ID ...`. The output is a ranked list and a one-sentence hint, for example: "The failing tests most likely exercise code in `more_itertools/more.py` (look at `interleave_evenly`, `interleave` first)."

## Offline evaluation

[`aurolio eval-localizer`](../../src/tokenpilot/benchmark/localization_eval.py) runs over the 108 mined development tasks and refuses the holdout split. For each task:

- **Ground truth** comes from the upstream fix. The true files are the source files it changed. The true functions are the definitions in the parent tree that enclose its changed lines. Pure insertions after a definition count as new code, not as a change to that definition.
- **A function hit** is a true function, or the class that contains a true method.
- **Baselines** are a uniformly random source file and the largest source file. The largest file is a strong baseline in more-itertools, where `more.py` holds most of the code.

The weights and the two resolution rules were set on the 61 training tasks. The validation split was evaluated once, after the weights were frozen. The full per-task report is [benchmarks/localization/stage11g_localizer_eval.json](../../benchmarks/localization/stage11g_localizer_eval.json).

## Results

| Split | Tasks | Random file | Largest file | File@1, static | File@1, with traceback | Function@1 | Function@3 | Function@5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training (tuned) | 61 | 27.5% | 60.7% | 100% | 100% | 77.8% | 92.6% | 94.4% |
| **Validation (held out)** | 47 | 29.5% | 76.6% | **100%** | 95.7% | 79.5% | **90.9%** | 90.9% |

Function columns use the traceback variant and count only tasks whose fix changed an existing function: 54 of 61 training tasks and 44 of 47 validation tasks. Without the traceback, validation function@3 is 86.4%.

By repository, over both splits:

| Repository | Tasks | Largest file | File@1, static | Function@3, with traceback |
| --- | --- | --- | --- | --- |
| more-itertools | 77 | 88.3% | 100% | 94.1% |
| idna | 26 | 0% | 100% | 88.5% |
| tomli | 5 | 100% | 100% | 75.0% |

**Observations:**

1. **Files are found reliably; functions mostly.** The static variant ranks the right file first in every development task. On idna, where the largest file is a generated data table, the size baseline never finds it. Function-level ranking is the harder and more useful part: more-itertools' `more.py` has about 4,000 lines, and the model reads it in 150-line windows.
2. **The traceback helps functions and can hurt files.** Frames move function@1 on validation from 72.7% to 79.5%. On two tasks, though, the traceback pulled the ranking to the wrong file, which costs 4.3 points of file@1. On `idna-5d156fc487` the frames pointed into `core.py` while the fix belonged in `compat.py`. On `more-itertools-6ec3dbd953` the name Python suggested for a missing function lives in `recipes.py`, but the new function belongs in `more.py`. Combining the static file ranking with traceback-based function ranking would score best on validation. That configuration would be chosen on validation, though, so Stage 11G does not adopt it; it is a candidate for the next frozen protocol.
3. **The localizer covers exactly what the agent missed.** In the Stage 11F baseline arm, 18 of 47 attempts never opened the file the fix changed. The localizer ranks that file first for all 18. For all five tasks that the file hint turned into new repairs, it also ranks a true function first.
4. **The remaining misses are understandable.** The fix is in a helper two calls away (`decode` → `check_label`), a new function must be added (`iterchunked` next to `chunked`), or the test exercises a public wrapper of the changed code (`loads` → `parse_key`).

## What this means

At file level, the localizer reaches the Stage 11F upper bound on development tasks. It does so without upstream information, in milliseconds, and without a model call. The open question is whether a model given its hint repairs about as often as with the perfect file hint (6/47). It also gives function names, which the file hint did not. Answering that needs one model run:

- one new arm, `baseline_localizer_hint`, on the 47 validation tasks with Qwen2.5-Coder 14B, about 1.5–2 hours;
- compared with the pooled 20-turn baseline (4/188) and the file-hint arm (6/47) on the same runtime.

**Update (Stage 11H):** that run is done. With the localizer's hint the 14B model repaired 4/47 tasks at $0.55 per repair, against 1/47 at $1.72 for the baseline in the same run. See [stage11h_localizer_hint.md](stage11h_localizer_hint.md).

## Limits

- Three repositories with conventional layouts: test modules named after source modules, and dependency-free pure Python. Projects with less regular layouts will be harder.
- Tasks have one or two changed source files by construction (Stage 11C). Multi-file fixes are not represented.
- Ground truth by enclosing function is approximate: a fix can be correct in another function, and a changed decorator or module-level constant has no enclosing function.
- Training and validation share repositories. The holdout repositories (markdown, cachetools) were not used and would test transfer to unseen code.
