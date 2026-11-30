# Stage 11B. Tool-call reliability

Stage 10G found that 12 of 14 baseline coding attempts ended at the tool-error recovery limit, so cost per successful repair could not be measured. Stage 11B adds a tool-call reliability layer and tests whether it gives the 7B coding agent a baseline worth optimizing.

**Result:** on three development tasks the layer removed every invalid-argument abort and doubled the number of attempts that found the target file and applied a patch. It did **not** add a single verified repair: both arms solved 2 of 6 attempts, and the reliability arm cost about 3.3 times more per verified repair. The Stage 11B exit criterion is not met. The bottleneck has moved from the tool interface to repair quality and navigation.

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
