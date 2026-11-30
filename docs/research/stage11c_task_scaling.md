# Stage 11C. Scaling the task set

Stages 10–11B ran on five development tasks and seven sealed holdout tasks. That is too few to support a claim. The Stage 10F readiness report estimates that 59 independent tasks with no losses would be needed to put a one-sided 95% upper bound below 5%. Building graders by hand does not scale to that number. Stage 11C mines test-verified repair tasks automatically from upstream Git history.

**Result:** 153 verified tasks from five repositories. 108 are training and validation tasks, and 45 are holdout tasks from two repositories that development never touches. A sandboxed end-to-end run on four mined tasks passed evidence verification.

## Method

[`tokenpilot.benchmark.mining`](../../src/tokenpilot/benchmark/mining.py) scans recent non-merge commits. It keeps a commit only if all of the following hold:

1. It changes one or two Python files inside the package, by at most 40 lines in total. Documentation may also change; any other file (build configuration, C code, CI) rejects the commit.
2. It changes at least one `unittest` test method. Test ids come from the methods whose lines the commit touched.
3. It passes a **red/green check**. On the parent tree with the commit's test files applied, the changed tests fail. On the commit itself they pass.

The agent's workspace is the parent tree with the commit's test files applied. The failing tests are visible and runnable, as in the hand-built tasks. The upstream source change is the reference fix and never enters the workspace. The task description names the failing tests and asks for a fix in the library source without touching the tests. Commit subjects are kept in the catalog for provenance but are not shown to the agent, because they often describe the fix.

Design choices:

- **Standard library only.** Tests run with `python -m unittest`, so mining needs no third-party package. The five repositories have no runtime dependencies, and their tests live outside the package, where the harness already forbids edits.
- **Sandboxed execution.** Mined tests are third-party code. They run with the bare interpreter (`-S`) and a minimal environment, inside macOS `sandbox-exec`: no network, writes only to the workspace and a scratch directory, and no reads of the home directory. This applies to mining and to every test run during a benchmark attempt (the agent's `run_tests` and the final grading). Hand-built tasks run as before.
- **Reproducible snapshots.** The [catalog](../../benchmarks/tasks/mined_catalog.json) pins the fix and parent commit of every task, plus a SHA-256 of its workspace snapshot. `aurolio materialize-tasks` rebuilds every snapshot from local clones and refuses any hash mismatch. All 153 matched. Re-running the red check reproduced all 153 red outcomes.
- **Repository-disjoint holdout.** Every task from `markdown` and `cachetools` is holdout. The remaining tasks are split 50/50 into training and validation by a hash of the task id. No algorithm decision may use holdout results.
- **Defect kind.** A task is `missing_api` when the failing test references a name that the parent tree does not define, and `behavior` otherwise.

```bash
aurolio mine-tasks --holdout-repos markdown cachetools   # clones repositories and runs their tests in the sandbox
aurolio materialize-tasks                                 # rebuilds and hash-verifies workspace snapshots
```

## Catalog

Mined on 2026-12-01 under CPython 3.14.7, scanning up to 1,500 recent non-merge commits per repository.

| Repository | Upstream head scanned | Tasks | Split | Behavior / missing API | Commit years |
| --- | --- | --- | --- | --- | --- |
| more-itertools | `b891e1ff2f13` | 77 | 41 training, 36 validation | 66 / 11 | 2019–2026 |
| idna | `2c0ef1ea01f7` | 26 | 18 training, 8 validation | 25 / 1 | 2014–2026 |
| tomli | `43a86ade8b79` | 5 | 2 training, 3 validation | 5 / 0 | 2022–2026 |
| markdown | `3d2c99c92982` | 19 | holdout | 19 / 0 | 2022–2026 |
| cachetools | `f281fbf9b3d4` | 26 | holdout | 25 / 1 | 2021–2026 |
| **Total** | | **153** | 61 / 47 / 45 | 140 / 13 | |

The median task changes 9 source lines (maximum 40). Six tasks change two source files. The median task has 1 failing test (maximum 10). The red/green checks take under 0.1 s per run.

209 candidates were rejected by the red/green check:

- 111 passed the filters but **failed the green check**, 106 of them by failing to import on the fix commit. Most are older commits that do not run on Python 3.14, and 73 of them come from `markdown`.
- 60 **failed the red check**: their tests already passed on the parent. These are usually refactors or test-only additions.
- 35 had **broken output** and 3 **timed out**.

The share and the age of the surviving tasks therefore depend on the Python version. The catalog records it.

## End-to-end smoke run

[The smoke protocol](../../benchmarks/protocols/stage11c_mined_smoke.json) took four training tasks, round-robin across repositories (two from `idna`, one from `more-itertools`, one from `tomli`). It ran them with Qwen 2.5 Coder 7B in two arms, `baseline` and `guarded_early_stop`. The [evidence bundle](../../benchmarks/evidence/stage11c_mined_smoke/summary.json) passed all ten verifier checks.

| Arm | Verified repairs | Total tokens |
| --- | --- | --- |
| Baseline | 0/4 | 28,489 |
| Guarded early stop | 0/4 | 19,936 |

The pipeline works end to end. Mined tasks pass protocol freezing and the hash checks, the agent's test runs and the grading run in the sandbox, and the evidence exports and verifies. As in Stage 11B, the 7B model repaired nothing. It found the target file in only one of the four tasks, and three attempts ended on invalid tool arguments or missing tool calls. Early stopping cut tokens by 30% at equal outcome. This run is a pipeline check, not a measurement.

## Limits

- The tasks come from five small libraries. All are dependency-free Python, and most are data-structure or parsing code. Larger applications, multi-file changes, and repositories that need dependencies are not represented.
- A test-driven description is easier to act on than an issue report, and harder in a different way: it gives no hint about intent. Results on these tasks are not comparable with SWE-bench-style issue resolution.
- Tasks from the same repository are not independent. Analyses should cluster by repository.
- The sandbox depends on macOS `sandbox-exec`. Elsewhere, mined tests would run without isolation. Linux support (namespaces or containers) is not implemented.

## Next steps

**Update:** [Stage 11D](stage11d_stronger_model.md) ran Qwen2.5-Coder 14B on the 47 validation tasks. Both arms verified 0 of 47, and early stopping cut tokens by 57%. Next are single-factor follow-ups on the turn budget, the task description and the model.

- Run the Stage 11B stronger-model protocol on mined training and validation tasks, to get a baseline that actually repairs something. That is the exit criterion Stage 11B could not meet with the 7B model.
- Use validation tasks to confirm early stopping and the edit guard out of sample.
- Freeze an evaluation protocol on the 45 holdout tasks only after those choices are fixed.
