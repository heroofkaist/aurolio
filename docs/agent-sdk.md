# Aurolio agent SDK

The SDK wraps an existing Python agent callback. The callback translates the request to its provider or harness, executes the task, grades the result, and returns that result with measured usage. The same contract works across coding, research, support, and other workloads with an adapter and a task-specific grader.

```python
from decimal import Decimal

from aurolio import AgentRequest, Aurolio, ContextBlock, Measurement, Outcome, Strategy

runtime = Aurolio(
    ".tokenpilot/aurolio-runtime.sqlite",
    gate_cost_per_second_usd=Decimal("0.002"),
)

def adapter(request):
    result = existing_agent.run(
        task=request.task,
        model=request.model,
        context=[block.text for block in request.context],
    )
    return Outcome(
        value=result.answer,
        measurement=Measurement(
            success=grader.passed(request.task, result),
            cost_usd=result.measured_cost_usd,
            tokens=result.total_tokens,
            elapsed_ms=result.elapsed_ms,
        ),
    )

request = AgentRequest(
    task="Find the warranty term in the reference manual.",
    workspace="support-team",
    workload="policy-lookup",
    revision="provider-harness-grader-v1",
    model="default-model",
    context=(ContextBlock("Use the policy manual.", pinned=True),),
)
result = runtime.run(request, adapter, strategies=(Strategy.CONTEXT,))
print(result.outcome.value, result.total_cost_usd)
```

The rate in this example is illustrative. Supply your measured per-second local rate to include gate time in the estimate. With the default rate of zero the SDK records gate time and leaves its dollar charge at zero. The adapter should include provider spend, tool charges, retries inside the adapter, and attributable execution costs in `Measurement.cost_usd`. Report any intervention-specific portion of that total in `overhead_usd`. Use `Decimal` for both dollar amounts.

## Compact context before a model call

Use `compact_context` when your application already separates optional retrieved context from system instructions and conversation history. Each pinned block is kept. Among unpinned blocks, the first occurrence of each exact text is kept. The retained blocks stay in the original order, and differences in whitespace or case are preserved.

```python
from aurolio import ContextBlock, compact_context

blocks = (
    ContextBlock("Use the published policy.", pinned=True),
    ContextBlock("Unopened items can be returned within 30 days."),
    ContextBlock("Unopened items can be returned within 30 days."),
)
context_for_model = "\n\n".join(block.text for block in compact_context(blocks))
# Use context_for_model in the context field of your existing model request.
```

For a shell workflow, write your input as a UTF-8 JSON array of nonblank strings or objects with `text` and an optional boolean `pinned` field.

```bash
aurolio compact-context context.json --stats > context.compact.json
```

Omit the path to read stdin. Feed the resulting array to the same request builder that consumed the original. The optional stats on stderr describe blocks and UTF-8 text bytes removed. For token counts and exact-answer checks from a real local model, use `aurolio evaluate-ollama` on representative cases. [Ollama evaluation guide](local-ollama-evaluation.md)

## Make tool calls reliable

Small models often fail at the tool interface rather than at the task: a misspelled tool name, `file_path` instead of `path`, a line number sent as a string, a path relative to the wrong directory, or the same search repeated until the turn limit. `ToolCallGuard` sits between the model's tool call and your executor. It repairs calls whose meaning is unambiguous, answers the rest with a typed error and a hint, and stops identical calls while nothing in the workspace has changed.

```python
from pathlib import Path

from aurolio import ToolCallGuard, ToolSpec

specs = {
    "read_file": ToolSpec(
        "read_file", required=("path",), allowed={"path": str, "start_line": int, "end_line": int},
        path_arguments={"path": "file"},
    ),
    "write_file": ToolSpec(
        "write_file", required=("path", "content"), allowed={"path": str, "content": str},
        read_only=False, path_arguments={"path": "file"}, changes_workspace=True,
    ),
}
guard = ToolCallGuard(specs, workspace_root=Path("repo"))

prepared = guard.prepare(call.name, call.arguments, turn=turn)
if prepared.error is not None:
    result = prepared.error.to_result()      # typed error with a hint and candidate paths
elif prepared.cached_result is not None:
    result = prepared.cached_result          # identical call, workspace unchanged
else:
    result = guard.review(prepared, my_executor(prepared.name, prepared.arguments))
```

What the guard changes, and what it never does:

- **Tool names.** `readFile`, `functions.cat`, and common aliases map to a declared tool. An unknown name returns `UNKNOWN_TOOL` with the list of tools.
- **Argument names and types.** Common aliases (`file_path` → `path`, `pattern` → `query`, `start` → `start_line`) and unambiguous types (`"12"` → `12`, `"true"` → `True`) are repaired. A boolean is never accepted as an integer. Unknown arguments are dropped only for read-only tools; a tool that changes state gets `UNEXPECTED_ARGUMENT` instead.
- **Paths.** A path is repaired when it has exactly one match among the workspace's regular, non-hidden files: after removing `./`, a leading `/`, the repository name, or a `a/`/`b/` diff prefix, or by a unique directory suffix. Read-only tools may also be resolved by a unique file name; tools that modify files never are. When several files match, the call fails with `PATH_AMBIGUOUS` and lists the candidates. A repaired path never leaves the workspace or follows a symlink.
- **Repeated calls.** An identical call is answered with `status: "skipped"` and a note, without running the tool, until a successful call to a tool with `changes_workspace=True`. Failed calls can always be retried.
- **Errors.** Executor errors are classified into stable categories (`PATH_NOT_FOUND`, `STALE_FILE`, `PATCH_TARGET_NOT_FOUND`, `PRECONDITION_FAILED`, …) and given a hint.

`guard.stats.to_dict()` reports repairs by kind, errors by category, rejected calls, and blocked repeats. To see why recorded benchmark attempts failed, run:

```bash
aurolio diagnose-runs benchmarks/evidence/stage10g_sealed_readiness
```

Measure the guard on your own tasks before enabling it in production. Its effect in Aurolio's coding harness is reported in [Stage 11B](research/stage11b_tool_reliability.md).

## Stop hopeless attempts early

Every token an attempt spends after it has stopped making progress still counts toward cost per successful task. `AttemptMonitor` ends an attempt on three signals: no successful edit within `max_turns_without_edit` turns (default 5), a failed verification after an edit (default 1), or a generation aborted by the model runtime.

```python
from aurolio import AttemptMonitor, StopPolicy

monitor = AttemptMonitor(StopPolicy(max_turns_without_edit=5, max_failed_verifications=1))
for turn in agent_turns():
    for call, result in turn.tool_results:
        monitor.observe_tool(
            edited=call.name == "write_file" and result["status"] == "ok",
            verification_failed=call.name == "run_tests" and result["status"] == "failed",
        )
    if monitor.end_turn() is not None:
        break  # monitor.stop_reason says why
```

Grade the final state as usual after stopping. The defaults come from Aurolio's archived coding attempts, where every success made its first edit by turn 4 and passed its first test run. Check them on your own workload: an agent that legitimately needs several patch attempts would lose repairs. Measured effect: [Stage 11B, Part 2](research/stage11b_tool_reliability.md#part-2-early-stopping).

## Turn failing test output into feedback

`build_test_feedback` parses unittest or pytest output into the failing test, its error, the test's source, the project symbols it calls (with defining files), the deepest source frame, and a next step. It reads only files inside the workspace and returns `None` when it does not recognise the output.

```python
from pathlib import Path

from aurolio.test_feedback import build_test_feedback

feedback = build_test_feedback(test_stdout + "\n" + test_stderr, Path("repo"), edited_files=["pkg/core.py"])
if feedback is not None:
    tool_result = {"status": "failed", "test_feedback": feedback}
```

Parse the full output, not a truncated copy: import and syntax errors appear at the end. In Aurolio's coding pilot, feedback changed the agent's behaviour but did not add repairs. See [Stage 11B, Part 3](research/stage11b_tool_reliability.md#part-3-structured-test-failure-feedback).

## Keep agent edits parseable

`guard_python_edit` checks a proposed file edit before you write it. It rejects edits that change nothing. For Python files that compiled before the edit, it re-indents a multi-line insert whose continuation lines lost the block's indentation, or rejects the edit with the error line when re-indenting does not help. It never changes an edit that already compiles.

```python
from aurolio.edit_guard import guard_python_edit

decision = guard_python_edit("pkg/core.py", before, after)
if decision.accepted:
    Path("repo/pkg/core.py").write_text(decision.content)
else:
    tool_result = {"status": "error", "error": decision.message}
```

Measured effect in Aurolio's coding pilot: [Stage 11B, Part 4](research/stage11b_tool_reliability.md#part-4-edit-guard).

## Available interventions

| Strategy | Adapter input |
| --- | --- |
| Context | Deduplicates identical unpinned blocks while retaining the first occurrence and all pinned blocks. |
| Cache | Sets a stable key for the leading pinned context when a cache namespace is explicit. The adapter connects the key to its provider's cache and reports measured hits and charges through its cost instrumentation. |
| Tools | Deduplicates identical tool definitions. The adapter still owns tool execution. |
| Navigation | Adds a short, caller-approved hint about where to look in the tool or data environment. |
| Verified experience | Adds an approved note saved with `runtime.remember(request, note, measurement)` after a verified success. Updated notes require new paired results. |
| Environment | Adds a short, caller-approved environment hint. The adapter owns filesystem, permissions, and harness changes. |
| Model | Selects an alternate from `allowed_models` using separately measured results for that target. The adapter must implement each model identifier. |

Keep workspace and workload IDs stable. Change the revision ID when the provider, prompt or harness policy, model mapping, workload definition, or grader changes. Use opaque task IDs for paired evaluations and avoid putting confidential content in any identifier. The local telemetry stores workload, strategy, grader outcome, cost, usage, timings, and rollback status. The database separately stores any experience text you explicitly approve.

## Qualify a strategy

Use `runtime.evaluate_pair(request, strategy, task_id, adapter)` in an isolated evaluation environment. Prepare comparable task state for each arm and control cache and execution order. Set `treatment_first=True` when the frozen order calls for it. A previously measured baseline for the same task and scope is reused when you compare another strategy. For model routing, pass `target_model="allowed-model"`. External frozen results can be imported with `runtime.record_pair(request, strategy, Pair(task_id, baseline, treatment))`; the caller is responsible for using the same task, grader, and intervention in both environments.

Evaluations and imports for the same database are serialized so concurrent comparisons reuse the same baseline. A busy evaluation can return a SQLite lock timeout before its adapter runs. Operational SDK runs can continue using the existing evidence.

The gate examines up to 100 paired tasks in each scope. The initial policy requires five distinct pairs, at least one baseline success, zero losses on baseline-passing tasks, at least 5% lower estimated cost per success, and at most 3% treatment overhead, including the priced SDK gate. The gate selects at most one qualified intervention. With no qualified intervention, it passes the original request through. These thresholds are local eligibility criteria. Assess generalization on an independent holdout before claiming savings.

A failed treatment is quarantined for the scope and candidate. With `replay_safe=True`, a graded failure can trigger one baseline retry. The run charges both measured attempts. An adapter exception is propagated and recorded as incomplete accounting, with any previously measured spend retained. Move to a new revision after diagnosing an intervention failure and qualifying the revised configuration.

## Inspect the results

Run `aurolio dashboard --database .tokenpilot/aurolio-runtime.sqlite` and select **Runtime activity**. The dashboard shows the latest 100 runs, with a workload filter. The benchmark view independently verifies each bundle and leaves cost per success undefined when an arm records zero successes. The SDK's paired evaluations are qualification evidence and the runtime view shows operational telemetry.
