# Research and software provenance

**EnvOpt** — Alex Dimakis, *EnvOpt: Automated Optimization for Agent Environments*, arXiv:2611.07372v1 (2026): https://arxiv.org/html/2611.07372v1 . Target for future replication, **NOT implemented in the current toy starter**.

**Agency** — Jongseok Park et al., *System Optimizations for Cost-Efficient Agent Harnesses*, arXiv:2611.12122 (2026): https://arxiv.org/abs/2611.12122 . The toy topic index is conceptually related to metadata-assisted search, **not** an Agency code reproduction.

**Airbnb Agent Harness Optimizer** — https://github.com/airbnb/agent-harness-optimizer/tree/0d7652b42296c8df07532fa3787fc956250741e7 . Reviewed README and LICENSE at commit `0d7652b42296c8df07532fa3787fc956250741e7`; the repository reports Apache-2.0. It optimizes harness prompts and middleware, unlike EnvOpt's environment focus. Reference only; **no source code copied and no dependencies imported**.

**Current implementation** — original demonstration code authored for TokenPilot; no third-party research repository code imported.

**First metering milestone** — original TokenPilot usage-cost accounting using explicit provider-reported usage categories and a supplied price card. It uses no provider SDK, API calls, credentials, or real project data. Cost outputs are list-price estimates, not actual invoices. The future direct Anthropic Messages API adapter is designed but not implemented.

The EnvOpt reproduction specification and first metering plan are in [`research/envopt_replication_spec.md`](research/envopt_replication_spec.md) and [`docs/superpowers/plans/2026-11-13-envopt-metering.md`](docs/superpowers/plans/2026-11-13-envopt-metering.md).

The future adapter's usage-field and pricing design references Anthropic's official [Messages API](https://platform.claude.com/docs/en/api/messages), [prompt caching guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), and [API pricing](https://platform.claude.com/docs/en/about-claude/pricing). The official Python SDK schema was checked at commit `5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9` (Apache-2.0); no SDK code was copied or dependency added.

Before importing code from any source, pin the commit, audit LICENSE/NOTICE and dependency licenses, and record files copied, modifications and attribution. Citations alone do not grant code reuse permission.
