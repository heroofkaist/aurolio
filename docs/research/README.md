# Aurolio research

Research documentation for Aurolio: where its ideas come from, what it has measured, and what it plans to test.

## Start here

- [Technical report draft](technical_report.md): consolidated methodology, results and limits across all stages.
- [Research foundation](research_foundation.md): the published work Aurolio builds on and the stage where each idea is used.
- [Related work and hypothesis](related_work.md): the gap Aurolio studies, its hypothesis, and what would refute it.
- [Method provenance](method_provenance.md): for each cited work, what Aurolio implemented itself and how its results compare.
- [References (BibTeX)](references.bib)
- [Validation plan](aurolio_validation_plan.md) and [roadmap](../../ROADMAP.md)

## Stage reports

Reports are listed newest first. Early reports use the former name TokenPilot. Historical file names, protocol identifiers, and hashes are kept unchanged so evidence bundles stay verifiable.

| Stage | Report | Question |
| --- | --- | --- |
| 11J | [Holdout result](stage11j_holdout_result.md), [pre-registration](stage11j_holdout_preregistration.md) | Does the localizer hint's gain hold on the untouched holdout repositories? |
| 11H–11I | [Localizer hint in a model run](stage11h_localizer_hint.md) | Does the deployable localizer's hint turn into verified repairs, and does that reproduce? |
| 11G | [Fault localizer, offline](stage11g_localizer.md) | Can the file and function to fix be found from the failing tests alone? |
| 11F | [Variance, file hint, Devstral](stage11f_variance_hint_devstral.md) | Are the mined-task differences real, is localization the bottleneck, and do results hold for a second model family? |
| 11E | [Revised early stopping](stage11e_early_stop_v2.md) | Do revised stop rules keep late repairs while still saving cost? |
| 11D | [Qwen2.5-Coder 14B baseline](stage11d_stronger_model.md) | Does a stronger model meet the Stage 11B exit criterion, and can it solve mined tasks? |
| 11C | [Task set scaling](stage11c_task_scaling.md) | Can test-verified repair tasks be mined automatically from upstream history? |
| 11B | [Tool-call reliability, early stopping, test feedback, edit guard](stage11b_tool_reliability.md) | Can harness changes make the 7B coding agent a usable baseline, and which of them lower cost per success? |
| 11A | [Supervised context selection](stage11a_learned_context_policy.md) | Can a learned gate decide when to compact context? |
| 10G | [Sealed holdout](stage10g_sealed_holdout.md) | Do retrieval aids help a 7B model repair real code? |
| 10F | [Holdout readiness](stage10f_holdout_readiness.md), [paired development](stage10f_paired_development.md) | Is the holdout ready, and does the paired harness work end to end? |
| 10E | [Prospective graders](stage10e_prospective_graders.md) | Are the independent graders correct (red-green audit)? |
| 10D | [Prospective benchmark](stage10d_prospective_benchmark.md) | Multi-repository benchmark construction and fail-closed preflight. |
| 10C | [Independent evaluation readiness](stage10c_independent_evaluation_readiness.md) | Holdout readiness and decision gate. |
| 10B | [Generalization readiness](stage10b_generalization_readiness.md) | Does adaptive recovery generalize beyond one task? |
| 10A | [Navigation recovery](stage10a_navigation_recovery.md) | Does triggered navigation recovery help? |
| 9B | [Navigation cost pilot](stage9b_navigation_cost_pilot.md) | Does a static navigation index reduce cost? |
| 9A.1 | [Stronger-model baseline](stage9a1_stronger_model_baseline_report.md) | Baseline with a stronger coding model. |
| 9A | [Stronger-model readiness](stage9a_stronger_model_readiness.md) | Integration of a stronger model. |
| 8B.2 | [Small-model reliability](stage8b2_small_model_reliability_report.md) | Experimental integrity and small-model reliability. |
| 8B.1 | [Structured editing](stage8b1_structured_editing_report.md) | Does structured line editing make repairs reliable? |
| 8B | [Repair reliability](stage8b_repair_reliability_report.md) | Leakage-free navigation validation. |
| 8A | [Navigation benchmark readiness](stage8a_navigation_benchmark_readiness.md) | Attribution of navigation optimizations. |
| 7.6 | [Reliability ablation](stage7_6_reliability_ablation_report.md) | Replication and causal ablation. |
| 7.5 | [Tool dispatch](stage7_5_tool_dispatch_report.md) | Native tool dispatch and first verified repair. |
| — | [Historical evidence errata](errata_historical_evidence.md) | Corrections to earlier evidence. |
| — | [Commit history rewrite](history_rewrite.md) | Map from commit hashes recorded in evidence bundles to the current history. |
