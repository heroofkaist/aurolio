# Evaluate context deduplication with Ollama

Use this command to check whether repeated context blocks affect an exact-answer workload. It runs against an installed model served by Ollama at `127.0.0.1:11434`. Use an exact local model tag from `ollama list`. For sensitive case files, configure [Ollama's local-only mode](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features) before starting its server.

```bash
python -m pip install .
aurolio evaluate-ollama examples/ollama-eval.json --model qwen2.5-coder:7b --structured
```

## Supply your own cases

A file is a JSON array of up to 50 records. Use a unique opaque ID and an exact expected answer for each item. Add context blocks in their original order. Wrap a block as `{"text": "...", "pinned": true}` to preserve it. Context may be empty for a control case. Each serialized question and context is limited to 6,000 UTF-8 bytes.

```json
[
  {
    "id": "policy-test-01",
    "question": "How many calendar days does the trial last? Reply with only the number.",
    "context": [
      {"text": "Apply the published policy.", "pinned": true},
      "The trial lasts 14 calendar days.",
      "The trial lasts 14 calendar days."
    ],
    "expected": "14"
  }
]
```

The grader compares the response with the expected answer after trimming surrounding whitespace. `--structured` requests a JSON answer in both arms and applies the same exact comparison to its answer field. Expected answers are used only by the local grader. The report contains opaque IDs, grades, timings, and token counts. Use synthetic IDs if you share the report.

## Read the report

- Both arms run all cases. The treatment removes exact duplicate unpinned context blocks. It keeps the first unpinned copy and every pinned block.
- `comparison.regressions` counts cases that passed with full context and failed after deduplication. `changed_cases` shows how often the intervention changed the input.
- Passes, tokens, and elapsed time are reported per arm. Add `--hourly-rate 2` to apply a local estimate of $2 per hour. Failed graded attempts contribute to elapsed time and cost per success. Missing measurements invalidate the comparison and give the command a nonzero exit status.
- Per-success metrics are unavailable when an arm records zero successes. The cost-reduction estimate is suppressed when a baseline-passing case regresses or all inputs are unchanged. Model preload is measured separately from paired execution. Cache behavior can still affect wall times. Use a repeatable test environment and representative cases before drawing conclusions.

Redirect stdout to keep the JSON report. For continuous measurements with a custom grader or additional strategies, use the [agent SDK](agent-sdk.md).
