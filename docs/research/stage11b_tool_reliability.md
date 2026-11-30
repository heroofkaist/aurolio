# Stage 11B. Tool-call reliability

Stage 10G found that 12 of 14 baseline coding attempts ended at the tool-error recovery limit, so cost per successful repair could not be measured. Stage 11B adds a tool-call reliability layer and tests whether it gives the 7B coding agent a baseline worth optimizing.

**Result:** on three development tasks the layer removed every invalid-argument abort and doubled the number of attempts that found the target file and applied a patch. It did **not** add a single verified repair: both arms solved 2 of 6 attempts, and the reliability arm cost about 3.3 times more per verified repair. The Stage 11B exit criterion is not met. The bottleneck has moved from the tool interface to repair quality and navigation.

**Part 2 result:** stopping hopeless attempts early (no edit within 5 turns, a failed test run after an edit, or an aborted generation) kept the same verified repairs. It cut tokens by 55% and compute per verified repair by 64% against the baseline (5 development tasks, 20 attempts). See [Part 2](#part-2-early-stopping).

**Part 3 result:** structured test-failure feedback reached the model and changed its behaviour: it re-read the edited file before patching again. It did not add a repair. The one failing second attempt broke on indentation inside a multi-line edit, which points to an edit guard as the next step. See [Part 3](#part-3-structured-test-failure-feedback).

**Part 4 result:** an edit guard that re-indents or rejects edits that would break a Python file worked as designed but added no repair. The remaining failures were wrong fixes, not broken edits. See [Part 4](#part-4-edit-guard) and the [Stage 11B conclusion](#stage-11b-conclusion): the 7B model's repair ability, not the harness, now limits the baseline.

## What the layer does

[`aurolio.reliability`](../../src/aurolio/reliability.py) sits between the model's tool call and the executor. Every change is deterministic and recorded on the run.

- **Repair** unambiguous calls: tool-name aliases and casing (`readFile` → `read_file`), argument aliases (`file_path` → `path`), and unambiguous types (`"12"` → `12`).
- **Resolve paths** against files that exist in the workspace: remove `./`, a leading `/`, the repository name, or a diff prefix; accept a unique directory suffix. A bare file name is accepted only for read-only tools. Ambiguous or missing paths return a typed error with candidate paths.
- **Type errors** from the executor into stable categories (`PATH_NOT_FOUND`, `STALE_FILE`, `PATCH_TARGET_NOT_FOUND`, …) with an actionable hint.
- **Block identical calls** while the workspace is unchanged, returning a short note instead of re-running the tool.
- **Keep malformed calls.** The parser normally drops a call whose shape is wrong, and the model receives a generic "no tool called" prompt. With the layer, the call reaches the guard and is repaired or answered with a typed error.
- **Recover from two Ollama runtime errors**: a tool call the runtime could not parse, and a generation the runtime aborted (`token repeat limit reached`). The full reserved context window (4,096 tokens) is charged as an upper bound on the unreported usage, and the consecutive invalid-call limit still applies. Other provider errors stay fail-closed.

The baseline arm uses the unchanged Stage 10F harness. Historical protocols and conditions are unaffected.

## Protocol

[Protocol v3](../../benchmarks/protocols/stage11b_tool_reliability_development_v3.json) is fixed before execution:

- Two arms, `baseline` and `reliable_tools`, with identical prompts, tool schema, recovery and parser policies, model, and graders. They differ only in the reliability layer.
- The three Stage 10F development tasks: the direct-file control `rsa-assert-int-bool`, `rsa-byte-size-negative`, and `tinydb-queries-matches-flags`. These tasks were exposed in earlier development runs. Sealed holdout tasks are excluded.
- Two repetitions; the second reverses the first, so both arms have the same mean position. 12 attempts.
- Qwen 2.5 Coder 7B pinned by digest, temperature zero, 8 turns per attempt, 35 seconds per turn, 4,096-token context reservation, 200,000 tokens and 900 seconds overall, local compute at $2/hour, no paid API.

```bash
aurolio benchmark --protocol benchmarks/protocols/stage11b_tool_reliability_development_v3.json \
  --require-clean-tree --allow-local-inference \
  --output .tokenpilot/stage11b/report.json --export-evidence .tokenpilot/stage11b/evidence
aurolio verify-evidence .tokenpilot/stage11b/evidence
aurolio diagnose-runs .tokenpilot/stage11b/evidence
```

### Aborted runs v1 and v2

Two earlier runs of the same design stopped at the third attempt and are kept as evidence. In both, Ollama returned HTTP 500 during a `reliable_tools` attempt on `rsa-byte-size-negative`, and the runner then skipped every remaining attempt because the token budget could no longer be verified. The verifier correctly rejected both bundles.

- [v1](../../benchmarks/evidence/stage11b_tool_reliability_v1_aborted/summary.json) ran without provider-error recovery.
- [v2](../../benchmarks/evidence/stage11b_tool_reliability_v2_aborted/summary.json) recovered only from tool-call parse errors. Capturing the response body showed the real error was `prediction aborted, token repeat limit reached`.

v3 adds recovery from aborted generations. Each revision is a separate experiment, and the harness was changed between them on development tasks only.

## Results (v3)

The [v3 evidence bundle](../../benchmarks/evidence/stage11b_tool_reliability_v3/summary.json) passed all ten verifier checks. The baseline arm reproduced the Stage 10F v2 baseline exactly (35,552 tokens), which shows the harness is deterministic at temperature zero.

| Arm | Verified repairs | Invalid-argument aborts | Target localized | Patch applied | Total tokens | Local compute | Compute per verified repair |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 2/6 | 2 | 2/6 | 2/6 | 35,552 | $0.01097 | $0.00548 |
| Reliable tools | 2/6 | 0 | 4/6 | 4/6 | 74,020 | $0.03565 | $0.01782 |

Reliable-tools tokens include 8,192 upper-bound tokens charged for two aborted generations.

By task:

- **`rsa-assert-int-bool` (control).** Both arms solved both attempts identically in 3 turns and 4,779 tokens. The layer added no overhead when nothing went wrong.
- **`rsa-byte-size-negative`.** The baseline stopped after two invalid calls in both repetitions (1,792 tokens). With the layer, one missing path was answered with a typed error and candidates. The agent then read `rsa/core.py`, applied a patch, ran the tests, and kept working. After an aborted generation and a second patch, the attempt ended with the tests still failing. The layer turned a cheap early failure into an expensive late failure.
- **`tinydb-queries-matches-flags`.** Both arms hit the turn limit. The layer blocked two repeated calls and rejected two missing paths per attempt, but the agent still did not fix the bug.

[`aurolio diagnose-runs`](../agent-sdk.md#make-tool-calls-reliable) attributes the reliable arm's failed calls mainly to `PATH_NOT_FOUND` (6). No tool-name, argument-name, or type repairs were needed in this run: the model already used the right names. Its failures were wrong paths and runtime aborts.

## Interpretation

- The layer works as an interface fix: no invalid-argument aborts, twice the localization, twice the applied patches, and identical results on the control task.
- It does not yet pay for itself. Keeping a weak agent alive longer costs more when the agent still cannot write a passing patch. On these tasks cost per verified repair rose from $0.00548 to $0.01782.
- Three tasks, two repetitions, and one model give descriptive evidence only. The tasks were exposed in earlier runs.

## Decision

The reliability layer stays **off by default**. It is available in the SDK (`ToolCallGuard`) and as the `reliable_tools` benchmark arm. The Stage 11B exit criterion (a baseline whose success rate makes cost per success comparable) is not met.

Next steps, on development tasks only:

1. Stop early when continuing is unlikely to pay off. For example, end the attempt after a failed test run when the agent re-reads the same file, or cap tokens after a runtime abort. This would bring failed attempts back to baseline cost.
2. Improve repair quality after localization. Give the test failure output to the model in a structured form, and require a fresh read before a second patch.
3. Repeat on a larger set of development tasks before any holdout run.

## Part 2. Early stopping

The v3 pilot showed that keeping a weak agent alive longer costs more without adding repairs. Part 2 tests whether ending hopeless attempts early lowers cost per verified repair without losing any.

### Stop rules, fixed before the run

[`aurolio.stopping.AttemptMonitor`](../../src/aurolio/stopping.py) ends an attempt when any of these occurs:

1. **No edit:** 5 turns without a successful edit.
2. **Failed verification:** the test run fails after an edit.
3. **Aborted generation:** the model runtime aborts a generation.

The limits come from every successful attempt in the archived evidence bundles up to Stage 11B v3 (37 attempts). In every one, the first edit came by turn 4 and the first test run after it passed. No success needed a second patch, a search, or more than 5 turns.

Stopping never changes grading. The independent grader still runs on whatever state the attempt left. The stop reason is recorded only when that grade is a failure.

### Protocol

[The four-arm protocol](../../benchmarks/protocols/stage11b_early_stop_development.json) uses the v3 design with these changes:

- Arms: `baseline`; `early_stop` (baseline plus the monitor; the pre-registered primary comparison); `reliable_tools`; and `reliable_early_stop`.
- Tasks: the three v3 tasks plus two training tasks that v3 did not use, `rsa-int2bytes-fill-size` and `tinydb-operations-increment-type`. No holdout task.
- One repetition, because the v3 repetitions were identical at temperature zero. Arm order rotates across tasks (Latin square). 20 attempts in total.

### Results

The [evidence bundle](../../benchmarks/evidence/stage11b_early_stop/summary.json) passed all ten verifier checks.

| Arm | Verified repairs | Total tokens | Turns | Wall time | Local compute | Compute per verified repair |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 1/5 | 40,685 | 23 | 30.5 s | $0.01696 | $0.01696 |
| **Early stop** | 1/5 | **18,486** | 15 | 11.1 s | $0.00615 | **$0.00615** |
| Reliable tools | 1/5 | 75,584 | 35 | 59.7 s | $0.03315 | $0.03315 |
| Reliable tools + early stop | 1/5 | 30,775 | 20 | 30.6 s | $0.01702 | $0.01702 |

- **Early stop vs baseline:** the same repair (the control task), 54.6% fewer tokens, and 63.8% lower compute per verified repair. Most of the saving comes from `tinydb-operations-increment-type`, a task not used in v3. There the baseline applied a wrong patch and then spent 21,083 tokens retrying. Early stop ended the attempt after the first failed test run, at 3,846 tokens. On `tinydb-queries-matches-flags` it ended an 8-turn search after 5 turns.
- **Position effect:** the first attempt of the run (baseline on the control task) took 5.5 s, against 3.5 s for the same attempt in the other arms. Without it, baseline wall time is 25.0 s, so early stop still uses 56% less. Token counts are not affected by position.
- **Reliable tools + early stop:** this arm halves the cost of `reliable_tools` and returns it to baseline cost. It still adds no repairs.
- **Unchanged since v3:** results were identical on the three v3 tasks wherever no stop rule fired. The temperature-zero harness is reproducible.

### Limits

- The stop limits were chosen from earlier attempts, which include three of these five tasks. Only two tasks give out-of-sample evidence, and one of them (`rsa-int2bytes-fill-size`) ended before any rule could fire.
- The rules can only cost a repair that would have come late. None of the 37 archived successes did, but a stronger model, or a task that needs exploration, may behave differently. That trade-off is the main thing to measure on independent tasks.
- Five tasks, one repetition, and one model give descriptive evidence only.

### Decision

Early stopping meets its development gate: no verified repair was lost, and compute per verified repair fell by 64%. **Update:** on mined upstream tasks with a 20-turn budget it lost both repairs the baseline made, because they came after a failed first patch. See [Stage 11D](stage11d_stronger_model.md#turn-budget-follow-up-8-vs-20-turns). It is not a safe default for exploration-heavy tasks. It is available as `aurolio.AttemptMonitor` and as the `early_stop` arm. It is the recommended setting for this harness. It stays opt-in until an independent task set confirms that it does not cost late repairs.

The Stage 11B exit criterion is still not met. Early stopping lowers the cost of failure; it does not raise the success rate. Raising repairs per attempt is the remaining Stage 11B work. Next: structured test-failure feedback after a failed patch, measured with early stopping enabled in both arms.

## Part 3. Structured test-failure feedback

Early stopping ends an attempt at its first failed test run. Part 3 tests whether a second, better-informed patch turns some of those failures into repairs.

### Treatment

[`aurolio.test_feedback`](../../src/aurolio/test_feedback.py) replaces the raw `run_tests` output after a failure with a short structure:

- the failing test, its error, and its location relative to the workspace;
- the source of the failing test function;
- the project symbols the test calls, with the file that defines each (following package re-exports);
- the deepest traceback frame in a source file;
- a next step that asks the agent to re-read the files it edited before patching again.

Import and syntax crashes that stop the run before any test executes are parsed from the tail of the full output. The raw executor output keeps only the first 4,096 characters, which cut off the final error in such crashes. Everything comes from files the agent can already read. Nothing comes from a hidden grader.

### Protocol

[Protocol v2](../../benchmarks/protocols/stage11b_test_feedback_development_v2.json) has four arms on the five Part 2 tasks, with Latin-square order and 20 attempts:

- `baseline`;
- `early_stop` (Part 2: stop at the first failed test run);
- `retry_early_stop` (one corrected patch allowed, raw output);
- `feedback_early_stop` (the same retry with structured feedback; the primary treatment).

The retry arm separates the value of a second attempt from the value of the feedback.

[Revision 1](../../benchmarks/evidence/stage11b_test_feedback_v1/summary.json) passed verification but never delivered feedback. The only failed test run was an import crash with no unittest header, and the truncated raw output had lost the error. Revision 2 runs the fixed parser.

### Results (v2)

The [evidence bundle](../../benchmarks/evidence/stage11b_test_feedback_v2/summary.json) passed all ten verifier checks.

| Arm | Verified repairs | Total tokens | Turns | Compute per verified repair |
| --- | --- | --- | --- | --- |
| Baseline | 1/5 | 40,653 | 23 | $0.01452 |
| Early stop | 1/5 | 18,486 | 15 | $0.00638 |
| Retry, raw output | 1/5 | 24,370 | 17 | $0.00837 |
| Retry with structured feedback | 1/5 | 25,048 | 18 | $0.00798 |

Only one task reached a second patch: `tinydb-operations-increment-type`. The agent's first patch wrapped `doc[field] += 1` in a type check, but the extra lines of its replacement lost the block's indentation. The patch was captured in the feedback arm; the identical token counts up to that point suggest the same patch in the other arms. Importing the module then failed with `IndentationError`. The feedback reported exactly that: the error, `tinydb/operations.py:58`, and the instruction to re-read the file. The agent followed the instruction and re-read the file. Its second patch then used the broken text as both target and replacement, so it changed nothing.

- **Feedback vs retry with raw output:** the same repairs; 2.8% more tokens and 4.6% lower compute. The agent's behaviour changed (it re-read the file), but the outcome did not.
- **Either retry vs early stop:** no extra repair, and 32–35% more tokens.
- **Run-to-run variation:** the baseline on `tinydb-operations-increment-type` used 21,083, 19,737 and 21,051 tokens in the three four-arm runs. Its later turns are not fully deterministic even at temperature zero. Totals within a few percent should not be read as differences.

### Decision

Structured feedback is kept as an SDK utility (`aurolio.test_feedback.build_test_feedback`), but the retry arms are **not** adopted. Early stopping remains the recommended harness setting.

The trace points to a narrower cause than missing information: the model cannot apply a multi-line edit inside an indented block, and it repeats the broken edit. The next Stage 11B step is an edit guard in the harness:

1. Re-indent the continuation lines of a multi-line replacement to match the indentation of the matched target.
2. Before writing a Python file, check that it still compiles. Reject an edit that breaks it, with the line and error.
3. Reject no-op patches (target equal to replacement) with a typed error.

## Part 4. Edit guard

Part 3 traced the failing second patch to a multi-line edit that lost its indentation. Part 4 tests whether a harness-side edit guard turns such edits into repairs.

### Treatment

[`aurolio.edit_guard.guard_python_edit`](../../src/aurolio/edit_guard.py) checks every `apply_patch` result before it is written:

- An edit that changes nothing is rejected.
- In a Python file that compiled before the edit, an edit that would stop the file from compiling is retried with the continuation lines of the changed region re-indented to the block's indentation. If that version compiles, it is written. Otherwise the edit is rejected with the error line and the code it would have produced.
- An edit that already compiles is never changed.

### Protocol

[The four-arm protocol](../../benchmarks/protocols/stage11b_edit_guard_development.json) uses the Part 2 tasks with Latin-square order, 20 attempts in total. The arms are:

- `baseline`;
- `early_stop`;
- `guarded_early_stop` (the primary treatment, compared with `early_stop`);
- `guarded_feedback_early_stop` (the guard plus Part 3's feedback and one corrected patch).

### Results

The [evidence bundle](../../benchmarks/evidence/stage11b_edit_guard/summary.json) passed all ten verifier checks.

| Arm | Verified repairs | Re-indented edits | Rejected edits | Total tokens | Compute per verified repair |
| --- | --- | --- | --- | --- | --- |
| Baseline | 1/5 | – | – | 40,685 | $0.01527 |
| Early stop | 1/5 | – | – | 18,486 | $0.00623 |
| Guard + early stop | 1/5 | 1 | 0 | 18,509 | $0.00620 |
| Guard + feedback + retry | 1/5 | 1 | 2 | 32,501 | $0.00955 |

On `tinydb-operations-increment-type` the guard did what it was built for. It re-indented the agent's first patch, so the module imported and the test ran. The test then failed on substance: the patch allowed `bool`, which Python treats as a subclass of `int`. The feedback arm showed the agent the failing test, including the line `# Boolean should be rejected with TypeError`. The agent then twice sent a patch that would have duplicated the `if/else` block. The guard rejected both, and the attempt reached the turn limit.

- **Guard vs early stop:** the same repairs and the same cost (23 more tokens). On the other four tasks the guard never fired, and those attempts matched `early_stop` token for token. The guard cost nothing and prevented a broken file, but it added no repair.
- **Guard with feedback and a retry:** no extra repair, and 76% more tokens than early stop. A rejected edit does not count as a failed verification, so early stopping did not end the loop.

### Decision

The edit guard is kept as an SDK utility. It is the recommended companion to early stopping, because it never changes a compiling edit and keeps files parseable. The retry arms are not adopted.

## Stage 11B conclusion

| Intervention | Effect on verified repairs | Effect on cost | Status |
| --- | --- | --- | --- |
| Tool-call reliability layer | none | higher | SDK utility, off by default |
| Early stopping | none lost | −64% per repair | recommended, opt-in |
| Structured test feedback + retry | none | higher | SDK utility; retry not adopted |
| Edit guard | none | neutral | recommended with early stopping |

The harness now fails cheaply and cleanly: no invalid-argument crashes in the reliability arms, no hopeless 8-turn attempts, no unparseable files, and failure reasons that can be diagnosed. In every pilot, Qwen 2.5 Coder 7B repaired only the direct-file control task. Once interface failures were removed, the remaining failures were wrong fixes: a `bool` check that was missing, a patch that duplicated code, and searches that never located the code to change. More harness work is unlikely to change that for this model.

The Stage 11B exit criterion (a baseline whose success rate makes cost per success comparable) is therefore not met with this model. **Update:** [Stage 11D](stage11d_stronger_model.md) meets it with Qwen2.5-Coder 14B. The baseline verified 3 of 5 tasks, and early stopping kept all three repairs at 32% lower compute per repair. The next step is a baseline with a stronger model, using the same frozen protocols, with early stopping and the edit guard enabled. This also starts the multi-model work that Stage 18 needs.
