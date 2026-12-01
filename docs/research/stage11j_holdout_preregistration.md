# Stage 11J. Pre-registration of the holdout test of the localizer hint

> **Result:** the run was made as registered. Neither arm repaired any holdout task (0/45 against 0/45), which this document defines as inconclusive. See [stage11j_holdout_result.md](stage11j_holdout_result.md).

Stages 11H and 11I showed, on the 47 mined validation tasks, that a one-sentence hint from the Stage 11G localizer raises Qwen2.5-Coder 14B from about 1 to 4 verified repairs per 47 tasks and lowers compute per verified repair from $1.71 to $0.53. Those tasks come from the repositories the localizer was built on (more-itertools, idna, tomli), and they have now been used for two model runs.

Stage 11J tests the same intervention, unchanged, on the 45 holdout tasks from two repositories no stage has used for tuning or model runs: Python-Markdown (19 tasks) and cachetools (26). This document fixes the protocol, the hypothesis and the analysis before any holdout inference. It is committed and tagged in the public repository before the run.

## Protocol

- File: [stage11j_localizerhint_holdout_turns20_qwen2.5-coder-14b.json](../../benchmarks/protocols/stage11j_localizerhint_holdout_turns20_qwen2.5-coder-14b.json)
- Protocol id: `protocol-stage11c-mined-holdout-qwen2.5-coder-14b-rep1-v2-turns20-localizerhint-confirmatory`
- Protocol hash: `2eed2cd46e9a2ad7d085461d48478a96ab82ba400a6510c4a71c18b155a148a5`
- Model: `qwen2.5-coder:14b`, digest `9ec8897f747e246e970bc5cfdda85d22f1123dc2e3d34978a010a75968716849`, Ollama 0.40.19, temperature 0
- Tasks: all 45 holdout tasks of [mined_catalog.json](../../benchmarks/tasks/mined_catalog.json)
- Arms: `baseline` and `baseline_localizer_hint`, alternating order across tasks, 90 attempts, one run
- Everything else as in Stage 11H: 20 turns, 1,024 output tokens per turn, 16,384-token context reservation, sandboxed tests, reads bounded to 150 lines
- Localizer: `stage11g-localizer-v1`, with the weights frozen since Stage 11G. Its cost (copy, one test run, ranking) is charged to the attempt.

The run must use `--require-clean-tree --authorize-holdout-evaluation` on the tagged commit or a later commit that changes no code. If it aborts, its partial results are reported and it is not rerun with any changed setting.

## What was checked before the run

Before freezing, the following checks were made without any model call and without reading any holdout ground truth:

1. **Preflight.** `aurolio benchmark --preflight-only` on this protocol: hash, model digest, test integrity, prompts, split isolation, budgets and holdout authorization all valid. Only the clean-tree check was pending, before the commit.
2. **The localizer runs on both layouts.** For each holdout task the harness's own hint routine ran on a copy of the snapshot. Only counts were looked at, not the hint text:

   | Repository | Tasks | Non-empty hint | Top file inside the package |
   | --- | --- | --- | --- |
   | cachetools | 26 | 26 | 26 |
   | Python-Markdown | 19 | 8 | 8 |

   For 11 of the 19 Markdown tasks the localizer finds no signal, so the hint arm gets no hint and is identical to the baseline. That is a known limitation of v1, not something to fix on holdout data. Hint overhead was 98 ms (median) and up to 11 s on a task whose tests run slowly.

## Hypothesis and analysis

**Primary hypothesis.** On the holdout tasks, the hint arm has more verified repairs and lower compute per verified repair than the baseline.

**Analysis, fixed in advance:**

1. Verified repairs per arm with exact 95% intervals, and the task-level paired comparison: tasks gained, tasks lost, exact McNemar p.
2. Compute per verified repair per arm, including the localizer's time. If an arm has no repair, its cost per repair is reported as undefined.
3. Both results by repository, and separately for tasks with and without a hint.
4. Localization measures as in Stage 11H: attempts that read the target file, the turn of the first target read, and attempts that applied a patch.

**Reading the result:**

- *Confirmed:* the hint arm has more repairs and lower compute per repair. It is called significant only if McNemar p < 0.05. With 45 tasks and the low base rate seen so far, a non-significant confirmation is the likely best case.
- *Not confirmed:* equal or fewer repairs, or higher compute per repair. That would mean the effect does not transfer beyond the development repositories with localizer v1.
- *Inconclusive:* no repair in either arm. The base rate on these repositories is unknown.

Every outcome will be reported in the Stage 11J report, along with the evidence bundle.

## Offline check of a confidence-gated hint (not adopted)

In Stage 11H–11I the only repair the hint lost was on a task where the localizer named the wrong function. A refinement would name functions only when the localizer is confident, and otherwise name just the file. Such a rule was looked for on the 61 training tasks, using the traceback-variant rankings from the Stage 11G evaluation. Validation was not used, and holdout was not touched.

Of the 54 training tasks whose fix changed an existing function, 4 have no true function in the localizer's top three. On those, naming functions could mislead.

| Rule: name functions only if… | Good rankings that keep names | Misleading rankings that keep names |
| --- | --- | --- |
| always (v1) | 50/50 | 4/4 |
| top score / second score > 1.0 | 50/50 | 3/4 |
| top score / second score ≥ 1.5 | 43/50 | 3/4 |
| top score ≥ 5 | 36/50 | 3/4 |
| a traceback frame is in the package | 22/50 | 0/4 |

The score margin does not separate the misleading cases. A traceback does, but only by withholding names in 28 of 50 good cases, and in Stage 11H–11I names may have mattered: the localizer hint repaired two tasks that the file-only hint did not. No rule is adopted. The holdout run uses v1 unchanged.
