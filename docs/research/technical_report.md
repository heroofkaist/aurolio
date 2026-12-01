# Cost per Successful Task: Evidence-Verified Measurements of Harness Interventions for Small Local Coding Agents

*Technical report draft, version of 2026-12-01. All numbers come from evidence bundles in this repository that pass `aurolio verify-evidence`, or from the frozen Stage 11A reports. Nothing here has been peer reviewed.*

## Abstract

Work on optimizing LLM agents reports savings in tokens or dollars, but savings mean little unless they are tied to task success and include every cost of the optimization. We present Aurolio, an open toolkit that measures **cost per successful task**: total cost, including failed attempts and optimizer overhead, divided by independently verified successes. Every run is exported as a hash-anchored evidence bundle that an offline verifier recomputes and audits with ten checks.

Using this methodology we ran 529 coding-repair attempts in 26 verified experiments with three local models: Qwen3 4B, Qwen2.5-Coder 7B and Qwen2.5-Coder 14B. We tested static navigation indexes, adaptive code retrieval, tool-call repair, early stopping, structured test feedback, and an edit guard. We also ran a separate study of learned context selection on lookup tasks.

Most interventions did not raise the number of verified repairs. The exceptions are adaptive retrieval, whose arms made every repair outside the direct-file control task, and selective context compaction, which cut input tokens by 26% with no paired regressions. **Early stopping** of attempts that stop making progress lowered compute per verified repair by 64% with the 7B model and by 32% with the 14B model on hand-built tasks, without losing a repair. On mined tasks, however, it cut off the only two repairs, which needed a second patch. Revised rules allow a second patch and count a rejected edit as progress. They kept every hand-built repair at 16% lower cost and preserved the late-repair path on mined tasks with 71% fewer tokens. Once interface failures were removed, the 7B model's remaining failures were wrong fixes rather than broken tool use.

To move past hand-built tasks, we contribute a pipeline that mines red/green-verified repair tasks from upstream Git history and runs their tests in a sandbox. It yields 153 tasks from five Python libraries, 45 of them in a repository-disjoint holdout. The 14B model repaired 3 of 5 hand-built tasks but at most 2 of 47 mined validation tasks, and those two only with a 20-turn budget; results on hint-rich hand-built tasks did not transfer to test-only upstream tasks. All results are small pilots; we state their limits throughout.

## 1. Introduction

Recent systems reduce agent cost by changing the environment the agent works in ([EnvOpt](https://arxiv.org/abs/2611.07372)), the harness around it ([Agency](https://arxiv.org/abs/2611.12122); [Beyond Prompts](https://github.com/airbnb/agent-harness-optimizer)), the experience it reuses ([Evolver](https://arxiv.org/abs/2611.07595); [WikiTrace](https://arxiv.org/abs/2611.14320)), or the model it calls ([RouteLLM](https://arxiv.org/abs/2406.18665)). Each optimization also has costs: indexes must be built, controllers trained, failed attempts paid for. When an optimization changes the success rate, a lower token count can hide a higher cost per useful result.

Aurolio's long-term hypothesis is that a cost-aware controller, which decides per task *whether, which and how much* optimization to apply, beats both doing nothing and applying any single optimization everywhere. This report covers the groundwork that hypothesis needs: a measurement method that cannot quietly drop failures or overhead, a set of controlled interventions with their measured effects, and a task source large enough for later confirmatory tests. Section 8 states what is still missing.

**Contributions.**

1. **Methodology.** Frozen experiment protocols, cost per successful task with every failure and all overhead in the numerator, and self-contained evidence bundles checked offline by ten automated audits (§3).
2. **Measurements.** Controlled, paired measurements of seven harness interventions on small local coding agents, including negative results and two aborted runs that the verifier correctly rejected (§5).
3. **Failure analysis.** Evidence that small-model failures move from the tool interface to repair reasoning once interface failures are handled (§6).
4. **Task mining.** A standard-library pipeline that turns upstream fixes into sandboxed, hash-verified repair tasks: 153 tasks from five repositories (§4.3).

## 2. Related work

The works above each optimize one lever. LLMLingua ([Jiang et al., 2023](https://arxiv.org/abs/2310.05736)) compresses prompts. GEPA ([Agrawal et al., 2025](https://arxiv.org/abs/2507.19457)) and MIPROv2 ([Opsahl-Ong et al., 2024](https://arxiv.org/abs/2406.11695)) search over prompts and instructions. Agent Lightning ([Luo et al., 2025](https://arxiv.org/abs/2508.03680)) trains on agent trajectories. ReproBridge ([Wang et al., 2026](https://arxiv.org/abs/2611.08452)) targets reproducible research artifacts.

This report reproduces none of these works and claims none of their results; it uses them as sources of interventions and as planned baselines. The per-work ledger in [method_provenance.md](method_provenance.md) records what Aurolio implemented itself. The test-driven task construction in §4.3 follows the fail-to-pass idea popularised by SWE-bench, restricted to the standard library and run in a sandbox.

## 3. Methodology

### 3.1 Primary metric

$$C_{\text{success}} = \frac{C_{\text{total}}}{N_{\text{successful}}}$$

$C_{\text{total}}$ includes every scheduled attempt, including failures, timeouts and budget stops, plus optimizer and controller time, artifact preparation, and data acquisition where applicable. $N_{\text{successful}}$ counts tasks that an independent grader verifies after the agent exits. When $N_{\text{successful}} = 0$ the metric is reported as undefined, never as zero. All runs are local, so cost is modeled as wall time at $2 per hour. No external API was billed.

### 3.2 Frozen protocols

Each experiment is fixed before execution in a protocol file covering tasks, arms, execution order, prompts, tool schemas with their hashes, model digest, decoding settings, recovery policies, and budgets. The protocol hash is recorded. The runner refuses to start when the installed model digest, the test-file hashes or the prompt hashes differ from the protocol. Arms differ in exactly one intervention. Execution order is counterbalanced: alternating, Latin square, or reversed second repetition. Where the harness changed between runs, a new protocol revision is frozen and every revision is reported as a separate experiment.

### 3.3 Evidence bundles and verification

Every run exports `manifest.json`, `runs.jsonl`, `summary.json`, `methodology.md` and `checksums.sha256`. The offline verifier runs ten audits:

- file set and SHA-256 integrity;
- schema;
- provenance (commit, license, configuration fingerprint);
- split isolation;
- completeness of the attempt matrix, so no attempt can be omitted;
- denominator rules;
- full recomputation of tokens, time, cost and net savings from raw runs;
- claim validity;
- a best-effort privacy scan.

The verifier also rejects runs whose token budget can no longer be verified, for example after a provider error. Two Stage 11B runs were rejected this way and are kept in the repository (§5.4).

### 3.4 Harness

The agent is a single-model tool-use loop with seven tools (`list_files`, `search_code`, `read_file`, `apply_patch`, `run_tests`, and two line-editing variants used only in Stage 8). Attempts are limited to 8 turns, run at temperature 0, and use a fixed context reservation. File access is confined to the workspace, and test files cannot be edited. A hidden or independent grader decides success after the agent exits.

## 4. Experimental setup

### 4.1 Models

Both models ran through Ollama on one Apple-silicon workstation and were pinned by digest:

- Qwen3 4B (Stages 7–8);
- Qwen2.5-Coder 7B (Stages 9–11).

### 4.2 Hand-built tasks

The first experiments used tasks built by hand:

- Seven tasks in `python-rsa` and `tinydb`, with defects injected or taken from upstream, including the direct-file control task `rsa-assert-int-bool`.
- Seven sealed holdout tasks from Click, Marshmallow, Requests and urllib3, with private graders that were audited red/green before any inference (Stage 10G).

### 4.3 Mined tasks (Stage 11C)

The miner scans up to 1,500 recent non-merge commits per repository. It keeps a commit only if:

- the commit changes one or two package source files by at most 40 lines, plus documentation at most;
- it changes `unittest` test methods;
- those tests **fail** on the parent tree with the new tests applied, and **pass** on the commit.

The workspace is the parent tree plus the commit's tests. The task description names the failing tests; the upstream commit message is withheld. Tests run with the bare interpreter inside macOS `sandbox-exec`: no network, writes only to the workspace and a scratch directory, and no reads of the home directory. Snapshots are rebuilt from clones and SHA-256 verified.

| Repository | Tasks | Split | Behavior / missing API |
| --- | --- | --- | --- |
| more-itertools | 77 | training/validation | 66 / 11 |
| idna | 26 | training/validation | 25 / 1 |
| tomli | 5 | training/validation | 5 / 0 |
| markdown | 19 | holdout | 19 / 0 |
| cachetools | 26 | holdout | 25 / 1 |
| **Total** | **153** | 61 / 47 / 45 | 140 / 13 |

209 candidates were rejected by the red/green check. Most of them, 106, were older commits that no longer import on Python 3.14. All 153 snapshot hashes and red outcomes reproduced on a second pass.

## 5. Results

### 5.1 Overview

| Stages | Model | Verified bundles | Attempts | Question |
| --- | --- | --- | --- | --- |
| 7–8 | Qwen3 4B | 9 | 28 | Harness reliability, static navigation, structured editing |
| 9–10 | Qwen2.5-Coder 7B | 6 | 94 | Stronger-model baseline, navigation cost, adaptive retrieval |
| 11B–11C | Qwen2.5-Coder 7B | 6 | 100 | Tool reliability, early stopping, test feedback, edit guard, mined tasks |
| 11D | Qwen2.5-Coder 14B | 3 | 203 | Stage 11B exit criterion; mined validation tasks; turn budget |
| 11E | Qwen2.5-Coder 14B | 2 | 104 | Revised early-stopping rules |
| **Total** | | **26** | **529** | |

Stage 11A (context selection) is a separate lookup-task study with 204 scored model requests. It is reported in §5.5.

### 5.2 Static navigation (Stages 7–9)

The Qwen3 4B pilots ran one or two tasks each and served mostly to harden the harness. The model made three verified repairs across nine bundles, all on the control task: twice with an active static catalog and once with legacy editing.

With Qwen2.5-Coder 7B (Stage 9B, two tasks), a passive catalog and a prompt-only control matched the baseline at 1/2 and roughly the same tokens (6,605–6,655). An actively injected catalog also solved 1/2 but used 19,961 tokens, three times as many. A search-first control solved 0/2. Static navigation did not pay off.

### 5.3 Adaptive retrieval (Stage 10)

| Run | Tasks × repetitions | Baseline | Cheap symbol lookup | Adaptive contextual retrieval |
| --- | --- | --- | --- | --- |
| 10A | 2 × 1 | 1/2, 6,605 tok | – | **2/2**, 10,453 tok |
| 10B | 4 × 1 | 1/4, 38,861 tok | 1/4, 54,541 tok | **2/4**, 39,926 tok |
| 10F v2 | 3 × 2 | 2/6, 35,552 tok | 2/6, 63,080 tok | **4/6**, 41,106 tok |
| 10G sealed holdout | 7 × 2 | 0/14, 57,132 tok | 2/14, 148,502 tok | 2/14, 164,166 tok |

Across all Qwen2.5-Coder 7B runs, every verified repair outside the control task came from a retrieval arm. Those repairs were `rsa-int2bytes-fill-size` (10A, 10B), `rsa-byte-size-negative` (10F) and `requests-status-code-too-early` (10G, both retrieval arms). Retrieval also cost more, so cost per verified repair was worse than baseline in 10F: $0.00786 against $0.00548. In 10G the baseline solved nothing, so the comparison is undefined.

The development runs reused exposed tasks, and 10B used a dirty working tree. Their bundles mark the comparisons ineligible for savings claims.

### 5.4 Harness interventions (Stage 11B)

All Stage 11B runs use Qwen2.5-Coder 7B on development tasks. The four-arm runs use five tasks with one repetition and a Latin-square order.

| Intervention (vs. its control) | Verified repairs | Tokens | Compute per verified repair |
| --- | --- | --- | --- |
| Tool-call reliability layer vs baseline (3 tasks × 2) | 2/6 vs 2/6 | 74,020 vs 35,552 | $0.01782 vs $0.00548 |
| **Early stopping** vs baseline | 1/5 vs 1/5 | **18,486** vs 40,685 | **$0.00615** vs $0.01696 |
| Retry with structured test feedback vs retry with raw output | 1/5 vs 1/5 | 25,048 vs 24,370 | $0.00798 vs $0.00837 |
| Edit guard + early stop vs early stop | 1/5 vs 1/5 | 18,509 vs 18,486 | $0.00620 vs $0.00623 |

- **Tool reliability.** The layer repairs tool names, argument names and types, resolves paths, types errors, and blocks repeated calls. It removed every invalid-argument abort (2 → 0) and doubled localized targets and applied patches (2 → 4 of 6). It added no repair. Keeping a failing agent alive longer made each repair 3.3 times as expensive.
- **Early stopping.** An attempt ends after five turns without an edit, after a failed test run following an edit, or after a runtime-aborted generation. The limits came from all 37 earlier successful attempts: each made its first edit by turn 4 and passed its first test run. No repair was lost. Tokens fell by 55% and compute per repair by 64%. The largest saving came from a task not used to set the limits. Grading is unaffected by stopping.
- **Structured test feedback.** The failing test, its source, the symbols it calls with their files, and a next step replaced the raw output. It reached the model and changed its behaviour: the model re-read the edited file. It added no repair. The one second patch broke on indentation.
- **Edit guard.** Before writing, the guard re-indents a multi-line edit that would not compile, or rejects it. It fixed that indentation at no cost, so the module imported, but the patch was still wrong.
- **Aborted runs.** Two runs of the tool-reliability arm stopped when Ollama returned HTTP 500 after a token-repetition loop. The verifier rejected both bundles because the token budget could no longer be verified. The fixed harness recovers from that error, and its rerun passed verification.

### 5.5 Context selection (Stage 11A)

On 18 held-out generated lookup tasks with Qwen2.5-Coder 7B, selective compaction cut input tokens by 26.0% and estimated cost per success by 20.3%, with zero paired regressions. Compacting every input broke 7 of 18 answers. A learned logistic gate chose the same inputs as a one-line heuristic on all 18 tasks, so it was not adopted. Counting the cost of collecting its training labels, the learned gate pays off only after about 195 tasks.

A separate diagnostic found that Qwen3 4B hit the output limit on all 36 unconstrained attempts. A JSON output schema raised its full-context accuracy from 0/18 to 10/18.

### 5.6 Stronger model (Stage 11D)

The protocols were frozen with Qwen2.5-Coder 14B pinned by digest before execution.

| Task set | Arm | Verified repairs | Total tokens | Compute per verified repair |
| --- | --- | --- | --- | --- |
| 5 hand-built | Baseline | **3/5** | 41,763 | $0.01138 |
| 5 hand-built | Early stop | 3/5 | 28,869 | **$0.00778** |
| 5 hand-built | Edit guard + early stop | 3/5 | 28,869 | $0.00781 |
| 47 mined (validation) | Baseline | 0/47 | 727,776 | undefined |
| 47 mined (validation) | Edit guard + early stop | 0/47 | 312,691 | undefined |
| 47 mined, 20 turns | Baseline | **2/47** | 3,317,043 | $0.9653 |
| 47 mined, 20 turns | Edit guard + early stop | 0/47 | 312,691 | undefined |

On the hand-built tasks the 14B baseline met the pre-registered Stage 11B exit criterion (at least 3 of 5). Its two new repairs, compared with the 7B model, came after one `search_code` call. Early stopping lost no repair.

On the mined tasks the exact 95% upper bound on the baseline repair rate is 7.5%. 45 of 47 baseline attempts used all 8 turns. In 14 of the 20 attempts that ended with failing tests, the model had edited the file that the upstream fix changed. A first run of the mined protocol stopped after 39 attempts, when a generation outran the turn timeout. The verifier rejected that run, and a revision with a 1,024-token output cap completed all 94 attempts.

Raising the turn limit from 8 to 20, with nothing else changed, gave the baseline its first mined repairs: 2/47, with an exact 95% interval of 0.5–14.5%. It also used 4.6 times the tokens. Both repairs came after a failed first patch: one after a failed test run and one after a rejected edit. Early stopping fires before turn 8 and therefore lost both. The pre-registered margin of 5 points was met (4.3 points), but every baseline repair was lost, which shows that an absolute margin is too lenient at low base rates.

### 5.7 Revised early stopping (Stage 11E)

Rules v2 allow a second patch after a failed test run and count a rejected edit as progress. Each protocol re-ran its own baseline, because the Ollama runtime had updated since Stage 11D.

| Task set | Arm | Verified repairs | Total tokens | Compute per verified repair |
| --- | --- | --- | --- | --- |
| 5 hand-built | Baseline | 3/5 | 41,749 | $0.01052 |
| 5 hand-built | Edit guard + early stop v2 | 3/5 | 35,669 | **$0.00880** |
| 47 mined, 20 turns | Baseline | 0/47 | 3,335,706 | undefined |
| 47 mined, 20 turns | Edit guard + early stop v2 | 1/47 | 974,562 | $0.9495 |

v2 kept every hand-built repair. On the mined tasks it repaired at turn 8, after a second patch, a task whose repair path v1 cuts off at turn 5. The repair counts there (1 vs 0) are generation variance, not an effect of the rules. Up to turn 8 the baseline made the same tool calls, and the same 20-turn baseline repaired 2/47 tasks in Stage 11D. v2 is the better default; confirming it needs repeated runs.

### 5.8 Mined-task smoke run (Stage 11C)

Four mined training tasks with Qwen2.5-Coder 7B: baseline 0/4 (28,489 tokens), guarded early stop 0/4 (19,936 tokens). The run passed verification end to end, with sandboxed tests and per-task snapshot checks. It is a pipeline check, not a measurement.

## 6. Discussion

**Small-model failures are layered.** In the sealed 10G run, 12 of 14 baseline attempts ended at the invalid-tool-argument limit. Across the 42 attempts, 20 aborted on invalid arguments and 18 hit the turn limit. Removing interface failures (§5.4) did not turn them into repairs. The remaining failures were wrong fixes: a type check that still accepted `bool`, a patch that duplicated a code block, and searches that never found the code. More harness engineering is unlikely to change this for a 7B model. A stronger model is the next variable to test.

**Cheap failure is a real optimization, but only where repairs come early.** On hand-built tasks, early stopping was the only intervention that improved cost per verified repair without losing a repair, with both the 7B and the 14B model. On mined tasks the only repairs came late, after a failed patch, and early stopping removed them. Whether to stop early depends on the task, and that is the decision a per-task controller has to make. Revised rules (§5.7) recover most of the safety at a smaller saving: −16% on hand-built tasks, against −32% for v1. Its value comes from the cost of failures, which token-only evaluations tend to ignore.

**Task source dominates.** The same 14B model repaired 3 of 5 hand-built tasks and 0 of 47 mined ones. The hand-built tasks name the function and describe the defect, and their files are short. The mined tasks name only failing tests, live in files of about 80 KB, and must be solved in 8 turns with 150-line reads. These factors are confounded here. Results on hint-rich tasks should not be read as results on upstream repair, and an optimization study must report which task source each claim comes from.

**Retrieval helps reach the code, not fix it.** Adaptive retrieval made the only non-control repairs, but it cost more per repair whenever the baseline repaired anything. This matches the hypothesis that an optimization pays off on some tasks and not others, which is what a per-task controller is meant to exploit.

**Learned control must beat simple rules.** In Stage 11A a learned gate matched a hand-written rule exactly, and its data cost needed hundreds of tasks to repay. A controller must earn its overhead against such baselines.

## 7. Threats to validity

- **Scale.** Every comparison uses 1–7 unique tasks. Intervals are not reported because they would be uninformative. All results are descriptive.
- **Task reuse.** Development tasks were reused across stages, and stop limits were chosen from earlier traces. Only the 10G holdout and two of the Stage 11B tasks are out of sample.
- **Models.** Three local models from two Qwen families, up to 14B parameters. Generalization to hosted frontier models is untested.
- **Determinism.** At temperature 0 most early turns reproduced exactly, but later turns did not. The same 14B baseline repaired 2/47 mined tasks in one run and 0/47 in the next, and identical tool sequences produced different patches. The Ollama runtime also updated between those runs. Single runs cannot resolve differences of one or two repairs; mined-task protocols need repetitions and a pinned runtime.
- **Cost model.** Compute is wall time at a fixed rate on one machine. It is not an invoice, and it is sensitive to warm-up order. The first attempt of one run took 5.5 s against 3.5 s for the same attempt elsewhere.
- **Task construction.** Mined tasks are test-driven, small, and from dependency-free libraries. They are not comparable with issue-driven benchmarks.
- **Isolation.** Process isolation relies on macOS `sandbox-exec` and workspace containment, not containers.
- **Self-reported provenance.** Evidence bundles are hash-anchored but not externally attested, and preregistration is not externally committed.

## 8. What is needed before submission

1. **Repairs on mined tasks.** Qwen2.5-Coder 14B meets the Stage 11B exit criterion on hand-built tasks (§5.6). On the mined validation tasks it repairs 2 of 47, and only with a 20-turn budget. A comparison of cost per success on upstream tasks needs more baseline repairs. The next levers are an issue-style description, revised stop rules that allow a second patch, and a stronger model.
2. **Model families.** Add at least one non-Qwen family, for example a hosted model through an API adapter.
3. **Independent evaluation.** Use the 45 mined holdout tasks, with a protocol committed externally (for example a public tag) before any holdout inference. Report task-level paired bootstrap intervals clustered by repository.
4. **Literature baselines.** Faithful or clearly labelled runs of LLMLingua, RouteLLM, and GEPA or MIPROv2.
5. **The controller.** Per-task selection among no change, retrieval, compaction and early stopping, compared with each single intervention and with hand-written rules, including its own cost.

## Reproducibility

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e .
aurolio verify-evidence benchmarks/evidence/stage11b_early_stop   # any bundle under benchmarks/evidence/
aurolio diagnose-runs benchmarks/evidence/stage10g_sealed_readiness
aurolio mine-tasks --holdout-repos markdown cachetools             # clones repositories, runs their tests in the sandbox
aurolio materialize-tasks
aurolio benchmark --protocol benchmarks/protocols/stage11b_early_stop_development.json \
  --require-clean-tree --allow-local-inference --output out/report.json --export-evidence out/evidence
```

Stage reports: [docs/research/README.md](README.md). Evidence bundles: `benchmarks/evidence/`. Frozen protocols: `benchmarks/protocols/`. Mined catalog: [`benchmarks/tasks/mined_catalog.json`](../../benchmarks/tasks/mined_catalog.json).
