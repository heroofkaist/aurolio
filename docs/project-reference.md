# Aurolio

**Same task. Less waste.**

A privacy-preserving, evidence-driven optimization engine for existing AI agents. Aurolio (formerly TokenPilot) measures the cost per successfully completed task and uses paired evidence to decide when to intervene. The research benchmark currently focuses on coding agents.

Aurolio helps teams measure and reduce the cost of AI-agent execution while keeping task quality visible. It provides an offline benchmark, token-usage cost accounting, and a controlled way to compare agent environments.

Optimizing for cost alone can hide failed or skipped work. Aurolio reports task outcomes alongside usage, estimated cost, tool calls, retries, and execution time so that efficiency comparisons remain tied to task success.

## Results so far

All runs below used local models through Ollama, with paired conditions, exact or independent graders, and every failed attempt kept in the totals. Sample sizes are small, so these are pilot results, not general claims.

| Stage | Question | Result |
| --- | --- | --- |
| [11J](../docs/research/stage11j_holdout_result.md) | Does the localizer hint's gain hold on untouched repositories? | Not shown. In a pre-registered run on the 45 holdout tasks (Python-Markdown, cachetools), neither the 14B baseline nor the hinted arm repaired any task, which the pre-registration defines as inconclusive. The hint again led the model to the right code earlier (target file read in 25/45 attempts against 14/45, patches applied 29 against 9), but every patch failed the tests, and the hint arm cost 34% more. After the run, the localizer's top file was found to be right in 23 of 34 hinted tasks, against 47/47 on validation. The 11H–11I gain is a development-set result. |
| [11H–11I](../docs/research/stage11h_localizer_hint.md) | Does the localizer's hint turn into repairs? | On the development repositories, yes, reproducibly. With a one-sentence hint from the localizer, the 14B model repaired 4/47 mined validation tasks in each of two runs, the same four tasks both times, against 5/235 over five baseline runs. Compute per verified repair fell from $1.71 to $0.53, including about 0.2 s of localizer time per attempt. That is two thirds of the perfect file hint's repairs (6/47) with no upstream information. One task, where the hint named the wrong function, was lost in both runs. |
| [11G](../docs/research/stage11g_localizer.md) | Can the right file and function be found without the upstream fix? | Yes, offline. A localizer that uses only the failing tests, the workspace and one test run ranks the changed file first in 47/47 held-out validation tasks and a changed function in its top 3 in 40/44, in milliseconds and with no model call. It ranks the right file first in all 18 attempts where the 14B agent never opened it. |
| [11F](../docs/research/stage11f_variance_hint_devstral.md) | Are the mined-task results real, what blocks the 14B model, and do results hold for another model family? | Over 3–4 repeated runs, early-stopping rules v2 and the baseline repair the same few mined tasks (2/141 vs 4/188), and v2 uses about 70% fewer tokens every time. Naming the file to fix raised 14B repairs from 1/47 to 6/47 and cut compute per repair by 80%: finding the code is the main obstacle. Devstral (Mistral family) is the stronger baseline (5/47 mined without a hint), but v2 removed all five of its repairs because Devstral edits later. Stop rules are model-specific. |
| [11E](../docs/research/stage11e_early_stop_v2.md) | Can early stopping be made safe for late repairs? | Mostly. Revised rules (second patch allowed, rejected edits count as progress) kept all 3 hand-built repairs at 16% lower cost, and on mined tasks preserved the late-repair path v1 cut off with 71% fewer tokens. Mined repair counts (1 vs 0) are within run-to-run variance; repeated runs are needed. |
| [11D turn budget](../docs/research/stage11d_stronger_model.md#turn-budget-follow-up-8-vs-20-turns) | Do more turns help on mined tasks? | Yes, a little. With 20 instead of 8 turns the 14B baseline repaired 2/47 mined tasks (first mined repairs, $0.97 per repair, 4.6× the tokens). Early stopping lost both repairs, because they came after a failed first patch, so it is not a safe default for exploration-heavy tasks. |
| [11D](../docs/research/stage11d_stronger_model.md) | Does a stronger model (Qwen2.5-Coder 14B) give a usable baseline? | On the 5 hand-built tasks, yes: baseline 3/5, which meets the Stage 11B exit criterion, and early stopping kept all 3 repairs at 32% lower compute per repair. On 47 mined test-only tasks both arms verified 0/47 (95% upper bound 7.5%); early stopping cut tokens by 57%. |
| [11C](../docs/research/stage11c_task_scaling.md) | Can the task set grow beyond hand-built tasks? | Yes. `aurolio mine-tasks` mined 153 red/green-verified repair tasks from five dependency-free Python libraries (108 development, 45 repository-disjoint holdout); their tests run sandboxed. A 4-task smoke run passed evidence verification; the 7B model repaired none. |
| [11B part 4](../docs/research/stage11b_tool_reliability.md#part-4-edit-guard) | Does an edit guard (re-indent, compile check, reject no-op edits) add repairs? | No. It re-indented the broken patch so the module imported, at no extra cost, but the fix was still wrong. Across Stage 11B the 7B model repaired only the control task; the [conclusion](../docs/research/stage11b_tool_reliability.md#stage-11b-conclusion) moves to a stronger model. |
| [11B part 3](../docs/research/stage11b_tool_reliability.md#part-3-structured-test-failure-feedback) | Does structured test-failure feedback turn a second patch into a repair? | No. Feedback reached the model and it re-read the edited file, but repairs stayed at 1/5. The failing second patch broke on indentation, so the next step is an edit guard (re-indent, compile check, reject no-op edits). |
| [11B part 2](../docs/research/stage11b_tool_reliability.md#part-2-early-stopping) | Does stopping hopeless attempts early lower cost per success? | On 5 development tasks (20 attempts, 2 tasks new to this stage) early stopping kept the same verified repairs and cut tokens by 55% and compute per repair by 64%. Stop limits were chosen from earlier traces, so independent tasks must confirm it. |
| [11B](../docs/research/stage11b_tool_reliability.md) | Does a tool-call reliability layer make the 7B coding agent a usable baseline? | Not yet. On 3 development tasks (12 attempts) it removed every invalid-argument abort and doubled localized targets and applied patches (2→4 of 6), but verified repairs stayed at 2/6 and cost per repair rose 3.3×. The layer stays off by default. |
| [11A](../docs/research/stage11a_learned_context_policy.md) | Can context be cut before a model call without losing answers? | On 18 held-out lookup tasks (Qwen2.5-Coder 7B), selective compaction cut input tokens by 26.0% and estimated cost per success by 20.3%, with zero paired regressions. Compacting every case cut more tokens but broke 7 of 18 answers. A learned gate chose the same inputs as a simple hand-written rule, so it is not adopted. |
| [11A diagnostic](../docs/research/stage11a_learned_context_policy.md#qwen3-output-format-diagnostic) | Why did Qwen3 4B fail every task? | All 36 unconstrained attempts hit the output-token limit. A JSON output schema raised full-context accuracy from 0/18 to 10/18 under the same limit. |
| [10G](../docs/research/stage10g_sealed_holdout.md) | Do retrieval aids help a 7B model repair real code? | Sealed 7-task pilot, 42 attempts. Baseline 0/14 verified repairs, both retrieval arms 2/14. 12 of 14 baseline attempts ended at the tool-error recovery limit, which makes tool-call reliability the next target. |
| [9B](../docs/research/stage9b_navigation_cost_pilot.md) | Does a static navigation index reduce cost? | No. On 2 tasks it roughly tripled tokens with no gain in success. |

A consolidated [technical report draft](../docs/research/technical_report.md) collects the methodology, all verified results and their limits. Larger, independently graded cohorts are needed before any of these numbers can support a savings claim. See the [validation plan](../docs/research/aurolio_validation_plan.md).

## Research foundation

Aurolio builds on published work on agent environments ([EnvOpt](https://arxiv.org/abs/2611.07372)), harness optimization ([Agency](https://arxiv.org/abs/2611.12122), [Beyond Prompts](https://github.com/airbnb/agent-harness-optimizer)), experience reuse ([Evolver](https://arxiv.org/abs/2611.07595)), and evidence-linked memory ([WikiTrace](https://arxiv.org/abs/2611.14320)). These works are sources of ideas and planned baselines. Aurolio has not reproduced them, and their reported results are not Aurolio results.

The hypothesis Aurolio tests is that a cost-aware controller deciding **whether, which, and how much** optimization to apply per task beats both doing nothing and applying any single optimization everywhere, once its own overhead is counted. Prior work on similar controllers has not yet been systematically surveyed, so this is not a novelty claim.

- [Research foundation](../docs/research/research_foundation.md): what each work contributes and where it is used
- [Related work and hypothesis](../docs/research/related_work.md)
- [Method provenance](../docs/research/method_provenance.md): what Aurolio implemented itself and how results compare
- [All stage reports](../docs/research/README.md) and [BibTeX](../docs/research/references.bib)

## Installation

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## CLI

The new command is `aurolio`; `tokenpilot` and `python -m tokenpilot.cli` remain compatibility entry points. Historical protocol identifiers, hashes, evidence schemas, and stored results are intentionally unchanged.

Run the offline demonstration:

```bash
aurolio demo
```

It writes comparison reports under `.tokenpilot/runs/demo/`. The demo uses a small synthetic corpus and a deterministic topic index; it makes no network requests.

### Remove repeated context before a model call

```bash
printf '%s\n' '["The return window is 30 days.","The return window is 30 days."]' \
  | aurolio compact-context --stats
```

`compact-context` accepts a JSON array of context blocks and writes the compacted array to stdout. It keeps blocks marked `"pinned": true` and preserves the order and exact text of retained blocks. Pass a file path to use it in a pipeline, or call `aurolio.compact_context` from Python. [CLI and Python examples](../docs/agent-sdk.md#compact-context-before-a-model-call)

### Make tool calls reliable and diagnose failures

`aurolio.ToolCallGuard` repairs unambiguous tool calls, resolves paths against the workspace, returns typed errors with hints, and blocks repeated calls. `aurolio.AttemptMonitor` ends attempts that stop making progress. [SDK guide](../docs/agent-sdk.md#make-tool-calls-reliable)

```bash
aurolio diagnose-runs benchmarks/evidence/stage10g_sealed_readiness
```

`diagnose-runs` summarises why recorded attempts failed: failure reasons, failed tool-call rate, recovery turns, repeated actions, and typed tool errors.

### Evaluate your own tasks with Ollama

Start Ollama with a local model installed, then run:

```bash
aurolio evaluate-ollama examples/ollama-eval.json --model qwen2.5-coder:7b --structured
```

The command runs each exact-answer case with full and deduplicated context, alternating which condition runs first. Its JSON report shows grade changes, input and output tokens, elapsed time, and optional estimated cost per success. Replace the example file with your own cases to check a workload before enabling an optimization in the SDK. See the [Ollama evaluation guide](../docs/local-ollama-evaluation.md).

### Agent SDK and local dashboard

```bash
aurolio runtime-demo
aurolio dashboard
```

The runtime demo exercises all seven strategies on deterministic coding, research, and support fixtures. Open the [local dashboard](http://127.0.0.1:8765/) to inspect verified benchmarks and recent SDK runs. From a repository checkout the panel starts with the archived Stage 10G results. Use `--bundle PATH` to load a specific evidence bundle and `--database PATH` to read activity from your SDK database.

Use the [SDK guide](../docs/agent-sdk.md) to wrap an existing agent, evaluate strategies on isolated tasks, and collect cost and quality metrics.

### Run a sealed benchmark

Use `aurolio benchmark --protocol … --sealed-bundle … --preflight-only` to check a frozen protocol and its local private grader bundle. The [Stage 10G guide](../docs/research/stage10g_sealed_holdout.md) shows the authorization, execution and verification commands.

### Verify Benchmark Evidence

Aurolio produces self-contained, auditable Evidence Bundles for benchmark runs. Verify an evidence bundle completely offline without network access or model execution:

```bash
python -m tokenpilot.cli verify-evidence examples/evidence/offline_pilot_bundle
```

Add `--json` for programmatic verification output:

```bash
python -m tokenpilot.cli verify-evidence examples/evidence/offline_pilot_bundle --json
```

The verifier executes 10 independent audits:
1. `check_bundle_directory`: Confirms presence of all required files (`manifest.json`, `runs.jsonl`, `summary.json`, `methodology.md`, `checksums.sha256`); forbids symlinks and path-traversing paths.
2. `check_checksums_sha256`: Fail-closed cryptographic anchor requiring the exact set of four bundle files; rejects empty files, duplicates, unknown files, malformed hex, and symlinks.
3. `check_schema_version`: Validates versioned format (`tokenpilot-evidence-v1`).
4. `check_provenance_metadata`: Validates repository commit, license, model identifier, test provenance, and independently re-hashes the frozen configuration fingerprint; rejects unverified preregistration claims without external commitment.
5. `check_split_isolation`: Proves pairwise split disjointness (train/validation/holdout), verifies all holdout runs evaluate holdout tasks, and confirms holdout isolation; rejects contaminated or single-task benchmark claims.
6. `check_run_completeness`: Cross-checks raw runs against the mandatory attempt matrix; verifies every recorded attempt against the complete expected 5-tuple `(attempt_id, task_id, condition, repetition, split)`, and rejects missing runs, duplicate attempt IDs, or omitted failures/timeouts.
7. `check_denominators`: Enforces mathematical integrity on cost-per-successful-task (strictly `null` when 0 tasks pass, exactly matches duration compute / passed tasks when tasks pass).
8. `check_economic_recalculation`: Recomputes every token count, tool call, wall-clock compute cost, gross savings, overhead subtraction, and net savings across all treatment conditions (`tokenpilot`, `static_catalog`, `no_change`) directly from raw per-run logs; rejects forged claims for `static_catalog` and fails closed if treatment arms are missing.
9. `check_claim_validity`: Validates candidate identity hashes against canonical definitions, rejects fraudulent positive claims with negative net economics, and verifies local compute accounting ($0.00 external API billing).
10. `check_privacy_audit`: Performs best-effort heuristic scanning across all exported text files for private reasoning leaks (`<think>` blocks, thinking fields) and credential patterns (`sk-ant-`, `Bearer`, `ghp_`, `AKIA`, private keys).

### Data Origin Classification

Every evidence bundle is explicitly classified under `data_origin`:
- `synthetic_fixture`: Deterministic simulated run logs or synthetic fixtures for schema testing and verifier validation (e.g. `examples/evidence/offline_pilot_bundle`). Does not represent actual model execution.
- `observed_local`: Local model inference executed on macOS/Linux workstation. Self-reported telemetry; does not provide cryptographic hardware attestation.
- `externally_attested`: Reserved for future schema versions with hardware enclave or independent external cryptographic attestation. Rejected in schema v1.

> [!NOTE]
> **Epistemological Distinction & Trust Notice**:
> - **Mathematically Verifiable**: Exact sums of tokens, durations, tool counts, strict cost-per-successful-task denominators, optimization overhead subtraction, and net economic deltas.
> - **Cryptographically Integrity-Checked**: SHA-256 hashes anchor the exact 4-file bundle post-export against tampering, proving internal consistency between runs.jsonl, summary.json, and manifest.json.
> - **Self-Reported (Cannot Be Independently Authenticated)**: Physical execution on local silicon GPU (requires hardware enclave attestation); completeness relative to all prior exploratory probes (survivorship bias); declared attempt matrix completeness does NOT prove genuine prior preregistration; external cryptographic attestation is rejected in v1; secret scanning is best-effort pattern matching, not a formal confidentiality proof.

Run the deterministic offline optimizer:

```bash
aurolio optimize --config config/optimization/offline.json
```

It runs the deterministic fixture agent through the local tool executor, records sanitized tool events, proposes metadata-navigation candidates, screens them on training tasks, selects only candidates that preserve validation quality and reduce the input-token proxy, then re-runs training on the selected environment before evaluating the held-out split once. The report includes a static-index comparison, rollback and measured local-compute overhead. The JSON report is written under `.tokenpilot/runs/optimization.json`. Preview the split and limits without running the optimizer with `tokenpilot optimize --dry-run`.

Exercise the same optimizer with the offline mock-researcher path:

```bash
aurolio optimize --config config/optimization/llm-mock.json
```

The mock uses fixed local proposals, not model-generated output, and makes no provider requests. It is useful for testing proposal validation, candidate evaluation, and rollback without credentials or network access.

Preview the configured standard-versus-optimized Anthropic experiment without making a request:

```bash
aurolio experiment --dry-run
```

The experiment uses the versioned price card and reports usage, estimated cost, task success, tool calls, retries, and measured overhead. A live run requires an `ANTHROPIC_API_KEY` environment variable and an explicit `--confirm-paid` flag:

```bash
export ANTHROPIC_API_KEY=...
aurolio experiment --confirm-paid
```

The checked-in synthetic comparison config uses two trials and alternates which arm runs first. Live runs still require explicit spending limits and `--confirm-paid`.

For a single-task standard-arm smoke check, preview the exact bounded configuration first:

```bash
aurolio smoke --dry-run
```

Only run the live smoke command after reviewing its USD 0.50 reserved exposure, four-request, token, retry, and duration limits and explicitly authorizing provider use:

```bash
aurolio smoke --confirm-paid
```

Live requests may incur provider charges. The local limits are conservative exposure controls, not guarantees of the provider's final bill. Dry runs are network-free and are the recommended first step.

## Current capabilities

- Offline baseline-versus-index benchmark with a task-specific grader.
- Provider-usage accounting and Decimal list-price estimates from an explicit price card.
- Anthropic Messages API adapter with cache usage, retry, and request timing records.
- Confirm-gated one-task Anthropic smoke runner with token-count preflight, shared exposure limits, and serialized usage/cost validation.
- Optional tool telemetry that stores hashed arguments and output-size proxies, not prompts or raw tool results.
- Optional JSON tool-result whitespace compaction with semantic-equivalence checks and separate byte/proxy measurements.
- Offline experiment runner that compares both arms on the same immutable corpus snapshot and task set.
- Deterministic offline optimizer with disjoint training, validation, and holdout splits; actual local tool-executor telemetry; candidate training screens; static-index comparisons; quality-gated selection; rollback; and configurable evaluation, up-to-two-iteration, duration, and local-compute limits.
- Offline mock-researcher mode that exercises the optimizer's structured proposal and candidate-validation path without model or provider traffic.
- Versioned Evidence Bundle exporter (`manifest.json`, `runs.jsonl`, `summary.json`, `methodology.md`, `checksums.sha256`) with SHA-256 integrity anchoring.
- Standalone offline evidence verifier (`aurolio verify-evidence <dir>`) with 10 automated mathematical, split-isolation, provenance, and privacy checks.
- Synthetic fixtures for repeatable local tests.

## Limitations

- Offline token counts are proxies, not provider tokenization or billing.
- The optimizer's agent is a deterministic fixture simulation, not a real LLM. Its tool events are recorded from actual local executor calls, but are not real model-generated agent trajectories.
- Mock-researcher proposals are fixed test data, not LLM output. The Anthropic researcher adapter is mock-tested, but live researcher mode is disabled.
- Validation and holdout results from the offline optimizer are fixture-evaluation results, not evidence of production generalization.
- The optimizer reports measured local wall-clock overhead, but does not estimate API dollars from proxy tokens.
- The optimizer currently supports at most two optimization iterations and a single offline fixture grader.
- A list-price estimate is not an invoice amount.
- The synthetic benchmark does not establish production performance or savings.
- The experiment runner is implemented but has not been validated using paid live requests.
- Local compute is included in net-cost calculations only when a local hourly rate is configured.
- The offline demo is not the same as the live API experiment; its token counts remain proxies.
- Process isolation on macOS and local developer workstations relies on application-level directory containment (`resolve()`, symlink rejection, path prefix matching) and disposable temporary working copies; it does not provide Linux cgroups, seccomp filtering, or kernel namespace virtualization. Production evaluation of untrusted agent models requires containerized sandboxes or microVMs with restricted networking.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tokenpilot.cli demo
```

## Roadmap

Stage 11B added a tool-call reliability layer (`aurolio.ToolCallGuard`, `aurolio diagnose-runs`) and early stopping (`aurolio.AttemptMonitor`). Early stopping lowered compute per verified repair by 64% on development tasks. The reliability layer, structured test feedback (`aurolio.test_feedback`) and the edit guard (`aurolio.edit_guard`) did not raise the number of repairs: with interface failures removed, Qwen 2.5 Coder 7B still writes wrong fixes. Stage 11C grew the task set to 153 mined, test-verified tasks. Stage 11D met the Stage 11B exit criterion with Qwen2.5-Coder 14B on the hand-built tasks (3/5), but the same model verified 0 of 47 mined validation tasks. The next step is to identify why: turn budget, task description or model. Later stages cover context, tool, and cache optimization, environment evolution, experience learning, an adaptive controller, and a validation study with 100+ tasks across several model families. Targets and exit criteria for every stage are in [ROADMAP.md](../ROADMAP.md).
