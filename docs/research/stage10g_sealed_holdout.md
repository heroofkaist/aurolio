# Stage 10G sealed holdout readiness

The frozen [protocol](../../benchmarks/protocols/stage10g_sealed_readiness.json) uses independently audited historical upstream source. The qualified bundle corrects four contracts from the previous review and uses qualified replacements for cases without suitable graders. Each registered baseline, private grader and RED/GREEN receipt has its own hash in the protocol. The private grader package lives in the local operator bundle.

The agent gets a public behavior description and the relevant baseline package. Its test tool only checks Python syntax. A separate grader runs after the agent exits and controls the final behavior outcome. On macOS the grader subprocess receives its script over standard input and runs with network, filesystem writes, and reads under the user home directory denied. The test and candidate execute in the same Python process, so the result measures cooperative repairs. Adversarial grading would require a trusted grader to observe a separate candidate process.

Each task is assigned to baseline, cheap symbol lookup, and contextual retrieval twice. Arm order rotates across tasks and the second repetition reverses the first. All arms use the same prompts, tools, pinned local model, and final grader. The protocol caps the run at 420 seconds, 450,000 tokens, and $0.233334 of modeled local compute, with zero external billing. The per-request context reservation is 4,096 tokens.

The protocol is frozen as a readiness pilot. Report passes, failed attempts, wall time, tokens, and modeled cost per verified repair. Keep unfinished attempts in the ledger. The pilot exercises the sealed pipeline and gives descriptive comparisons. Product efficacy and a quality non-inferiority claim require a larger, independently graded cohort under a new commitment.

## Run from a clean checkout

```sh
aurolio benchmark \
  --protocol benchmarks/protocols/stage10g_sealed_readiness.json \
  --sealed-bundle /path/to/private/bundle.json \
  --allow-local-inference --authorize-holdout-evaluation --require-sealed-holdout \
  --preflight-only
```

After preflight passes, use the same command with `--output` and `--export-evidence` in place of `--preflight-only`. Verify the resulting package with `aurolio verify-evidence`.

## Verified local run

The 42 scheduled attempts all reached the model and the evidence bundle passed verification. No attempt recorded a private grader error. The run consumed 369,800 tokens and 384.97 seconds of measured attempt time. Shared warm-up took 1.160 seconds. The figures below are modeled local compute at $2 per hour, including in-attempt grading and excluding the shared warm-up.

| Arm | Verified repairs | Target localized | Total tokens | Modeled compute | Compute per verified repair |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0/14 | 2/14 | 57,132 | $0.03011 | Undefined |
| Cheap symbol lookup | 2/14 | 8/14 | 148,502 | $0.10562 | $0.05281 |
| Adaptive contextual retrieval | 2/14 | 6/14 | 164,166 | $0.07814 | $0.03907 |

Adaptive retrieval and cheap lookup each produced two verified repairs. Adaptive retrieval's modeled cost per successful repair was about 26% lower than cheap lookup in this run. Baseline had zero verified repairs and therefore provides no cost-per-repair denominator. Twelve of its fourteen attempts ended on invalid tool arguments. The local pipeline is ready for controlled evaluation. A larger fresh cohort is still needed to establish economic benefit over a capable baseline and to assess quality preservation.

[Rerunnable frozen protocol](../../benchmarks/protocols/stage10g_sealed_readiness.json) · [Verified results](../../benchmarks/evidence/stage10g_sealed_readiness/summary.json)
