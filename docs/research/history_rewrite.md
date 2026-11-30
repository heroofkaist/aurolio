# Commit history rewrite (2026-12-01)

On 2026-12-01 the `main` branch history was rewritten to remove `Co-authored-by: Copilot` trailers from seven early commits (2026-11-13). Only commit messages changed: every commit's tree, author, and date are identical, so the code at each point in history is unchanged.

Evidence bundles record the Aurolio commit they were produced from in `tokenpilot_git_commit`. Those hashes refer to the original history, which is kept under the tag [`archive/pre-copilot-removal`](https://github.com/heroofkaist/aurolio/tree/archive/pre-copilot-removal). The table maps each original commit to its rewritten equivalent on `main`.

| Original commit | Rewritten commit | Subject |
| --- | --- | --- |
| `b55deef015a4` | `02f086ce76b7` | chore: initialize TokenPilot private project |
| `fc051a1ce03e` | `dbae4c2521ee` | feat: add versioned Anthropic usage pricing |
| `47dd55c0242c` | `05d9964363e7` | feat: add Anthropic Messages agent adapter |
| `877ec0b219f8` | `a9760532fa16` | fix: validate malformed SDK usage data |
| `18eafb6941ba` | `3d573661b608` | feat: add controlled Anthropic experiment runner |
| `60bb00ea811e` | `37b839b3e2a2` | feat: implement safe offline iterative optimizer |
| `afd081bcbcf7` | `0400608eaecb` | feat: complete Stage 4 offline optimizer |
| `2ba73ca88b5b` | `0408b064f6f1` | Merge pull request #1 from heroofkaist/stage4/iterative-optimizer |
| `0ea9c17c741e` | `0e05b1298ee5` | feat: add Stage 5A bounded proposal researcher and validation |
| `92ec9a5dca79` | `753e8dc8b0f3` | feat: harden Stage 5A researcher preflight, limits, and shared budget |
| `4b7169490894` | `65b4e35e045d` | Merge pull request #2 from heroofkaist/stage5/llm-researcher |
| `cd39e27ffb2a` | `c9b8bfe9d61e` | feat(stage5b): implement live researcher integration and smoke readiness |
| `e878f1a388e3` | `61185087b8b7` | fix(stage5b): enforce holdout isolation, split metric separation, and remove retired Claude models |
| `7fd0d866c56f` | `c6ae3df60c91` | Merge pull request #3 from heroofkaist/stage5b/live-researcher-readiness |
| `ed0a87c93f2c` | `236ddc60d897` | feat(stage5c): implement local Qwen3 4B researcher via Ollama with zero paid API calls |
| `c6b2e7335b13` | `fcbcaf72e401` | fix(stage5c): harden Ollama runtime dependencies, telemetry validation, deadlines, and empty proposals |
| `259f8a45651d` | `ceaed0c8de0f` | fix(researcher): eliminate TypeError retry in LLMResearcher to prevent duplicated requests |
| `479e759213a1` | `af91d6885c43` | Merge pull request #4 from heroofkaist/stage5c/local-ollama-researcher |
| `412573ff3895` | `52dfe5bcb3a0` | Stage 6A: Local coding-agent benchmark and scientific integrity (#5) |
| `a78cf554b686` | `f7e7ef32c8a3` | Stage 6B.1: Verifiable evidence bundles and hardened offline auditor (#7) |
| `3507219932cf` | `e1a21277fb11` | Stage 6B.2: Multi-repository real coding benchmarks and observed local evidence (#9) |
| `1219336cfeeb` | `e343220e5aff` | Stage 6B.3: Adaptive optimization gate and verified per-task treatment provenance (#12) |
| `62602063eed2` | `357ec970d175` | Stage 7.1: Frozen empirical benchmark protocol and evidence readiness (#14) |
| `25b9a01d79f4` | `a074e7fdc296` | Stage 7.2: Active STATIC navigation with auditable pilot evidence (#15) |
| `52de7e17b9b4` | `816b94b5863f` | feat: Stage 7.3 - coding agent reliability, tool-call discipline, and recovery |
| `b9a8a1c7dabc` | `043a61aae277` | fix: address PR #16 review - fail-closed parser, frozen recovery policy, and prompt de-hinting |
| `6cb3b2134fa6` | `7ebd296936d2` | Fix text-to-tool fail-closed boundary and historical protocol replay |
| `ba2595418d60` | `99cc2e585746` | test: tolerate microcent rounding jitter in gate ablation compute cost test |
| `86228dbd0969` | `ca3b799c64dc` | feat: Stage 7.4 - real coding-agent reliability & cost benchmark |
| `748aa4e52a56` | `3933d64cc6f7` | feat(stage7.5): native tool dispatch reliability and verified repair protocol |
| `d81e25aa4f31` | `98aff6a56fd7` | docs(stage7.5): record verified repair evidence bundle and dispatch report |
| `cf25d01ffb3d` | `157c67b59c03` | feat(stage7.6): reliability replication, tool origin tracking & causal ablation protocol |
| `e346c8d04a1f` | `736251dd8b57` | docs(stage7.6): record causal ablation evidence bundle, errata ledger & research report |
| `987cb109a820` | `3b3707858c96` | feat(stage8a): 4-arm navigation ablation, telemetry tracking & provenance filtering |
| `9e06d48ea646` | `e3699a4c0291` | docs(stage8a): record navigation readiness report & 4-arm ablation evidence |
| `8afa6b0d4481` | `23e18e17098a` | feat: Stage 8B - repair reliability, leakage-free prompts, robust patch executor, and 4-arm navigation ablation |
| `1314a27e7262` | `09de9e55b7e3` | docs: Stage 8B empirical report, verified evidence bundle, and research findings |
| `ddc12c3b59bc` | `51e9e61087d8` | feat(agent): implement structured line editing and reliable small-model repair |
| `799e26b73757` | `63f3543033a4` | fix(benchmark): support structured_editing decision in runner and evidence audit |
| `34293e593c4d` | `c359d7acac50` | docs(research): add stage 8b1 structured editing empirical benchmark report and evidence |
| `759c48b5b030` | `0ddcd856ff81` | feat(stage8b2): small-model reliability audit and replace_lines_v2 |
| `d95bbd67096f` | `17260e8411d3` | fix(runner): add structured_v2_editing to pure repo conditions in prepare_benchmark_workspace |
| `d935acb67f60` | `4183be143334` | docs(research): stage8b2 small-model reliability report and evidence bundle |
| `6577a5481cf4` | `5dff41cee60b` | feat(stage9a): stronger model integration and adapter readiness |
| `234cbece0284` | `2b42373d16c0` | fix(tests): import httpx2 directly for environment compatibility |
| `fe45cdf7002c` | `ee0e82615056` | feat(stage9a1): stronger-model baseline protocol, pinned digest, and tool extraction |
| `24e26a646bce` | `4c919a15c1c5` | docs(research): stage9a1 stronger model empirical baseline report and verified evidence bundle |
| `a446936d3ba3` | `8bc0c6a86cbb` | feat(stage9b): implement 5-arm navigation cost protocol and three-tier tool provenance |
| `1de2d2a9af75` | `f844b42bec18` | docs(stage9b): add 5-arm causal navigation cost report and verified evidence bundle |
| `d6651141ae09` | `f20aeaed6b98` | feat(stage10a): implement triggered adaptive navigation recovery and offline test suite |
| `c19ec0b3313a` | `1f6f40027b92` | fix(stage10a): support adaptive navigation recovery treatment decisions in runner and evidence recalculation |
| `46080e588738` | `708f9df8d2a6` | docs(stage10a): document adaptive navigation recovery findings and add verified evidence bundle |
| `acd1fb2a53c7` | `57a749e27098` | feat(optimization): Stage 10B independent generalization readiness & economic validation |
| `69895e38652e` | `7d0266584107` | feat(audit): Stage 10C independent holdout readiness & commercial decision gate |
| `69dc4615b539` | `e71d2b236976` | fix(cli): allow offline preflight without live model daemon and mock urlopen in unit test |
| `d972b7b55e9f` | `44699dd20dda` | feat(benchmark): stage 10d prospective multi-repo benchmark, hardened preflight gates, and isolation audit |
| `c5f2f52bd38d` | `8972f0cf946c` | feat(benchmark): stage 10d.1 provenance remediation, red-green grader audit, and split isolation integration |
| `4b52e68dfc1d` | `060b8836b0c3` | fix(aurolio): bound navigation scanning and fail closed on recovery output budgets |
| `7dfc30973a19` | `c660cb914f8e` | refactor(branding): introduce Aurolio with legacy compatibility |
| `5e13add6b869` | `2cf53d31422e` | refactor(branding): introduce Aurolio with legacy compatibility |
| `24ccdc087eef` | `bab99de07963` | refactor(branding): introduce Aurolio with legacy compatibility |
| `82dc667bcb67` | `4158b66945e2` | test(aurolio): strengthen recovery and grader regression checks |
| `2d9e8255adbe` | `978a7351db12` | test(aurolio): strengthen recovery and grader regression checks |
| `5d09c336aae5` | `9ce94f4b08a0` | refactor(cli): expose Aurolio product name |
| `7ef06edec201` | `b6b448b47c43` | docs(research): restore research lineage and freeze evidence-driven product gates |
| `aa2709437271` | `f2912a850d1e` | feat(benchmark): audit prospective Aurolio graders offline |
| `438805a4a4a9` | `ba5009398a74` | fix(benchmark): correct prospective provenance and net cost accounting |
| `ccfdd365adb4` | `10ee5e21e1ed` | Merge pull request #31 from heroofkaist/aurolio/stage10e-product-hardening |
| `9503f68932bc` | `dedbf152d821` | Merge remote-tracking branch 'origin/stage10d/prospective-benchmark-construction' into codex/aurolio-prospective-graders |
| `aa3ead949e4f` | `c0123e53e283` | research(benchmark): freeze Stage 10F three-arm development protocol |
| `32ed1cbce4ef` | `2397a5c441e1` | fix(benchmark): reserve model context before spending token budgets |
| `e3b96655de49` | `b1ee0054a920` | research(benchmark): record Stage 10F results and holdout readiness |
| `815e90e02ce0` | `11f25c4d9dc2` | feat(benchmark): run private graders on frozen upstream holdouts |
| `c65ca52ede8b` | `c8cd50a82863` | research(benchmark): freeze seven-task paired sealed readiness pilot |
| `558a98a82202` | `a6f6fd833130` | research(benchmark): archive verified sealed holdout results |
| `d787f2664f17` | `d7a3b9fd55b2` | feat(aurolio): add a general agent runtime and evidence dashboard |
| `885e524b0a21` | `26a058d32ac0` | research: freeze paired supervised context policy pilot |
| `f5bcc453a685` | `290c4a5589bf` | research: freeze qwen3 structured decoding diagnostic |
| `d259abb7f92f` | `af96e2518297` | research: archive context policy and qwen3 diagnostic results |
| `5fb2b962d072` | `78d113ca7800` | feat(aurolio): add a local Ollama workload evaluation command |
| `e7c56bab96cd` | `44ad7a3f3aaa` | Merge pull request #32 from heroofkaist/codex/aurolio-release |
| `6e690a9967e4` | `61cb3737948f` | feat(aurolio): expose reusable context compaction |
| `6a8ee1c22bdf` | `0c112360e6d1` | Merge pull request #33 from heroofkaist/codex/aurolio-context-compaction |
| `78f2a46fe9bf` | `a76818833fa3` | docs: add results summary to README and fix report metadata |
| `648903bff14d` | `fbc3dda4dbe3` | docs(research): publish research foundation, provenance ledger, and roadmap |
| `c7ecef643938` | `fc9fde9b8142` | docs: drop CITATION.cff and citing section |
| `b7f6e2de7b97` | `62f103c06e74` | Merge pull request #34 from heroofkaist/docs/research-foundation |
