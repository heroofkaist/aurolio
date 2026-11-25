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
