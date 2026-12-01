"""Aurolio CLI for offline demos and explicitly authorized experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

from .anthropic_agent import (
    AnthropicMessagesAgent,
    create_live_client,
)
from .benchmark import prospective_audit
from .benchmark.tasks import validate_split_isolation
from .budget import ExperimentBudgetGuard
from .core import demo
from .experiment import (
    EXACT_MATCH_GRADER,
    load_experiment_config,
    run_experiment,
    run_smoke,
)
from .optimization.engine import load_optimization_config, run_optimization
from .researcher_smoke import load_researcher_smoke_config, run_researcher_smoke

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="aurolio")
    commands = parser.add_subparsers(dest="command", required=True)

    demo_parser = commands.add_parser("demo", help="Run the offline baseline-vs-index demo")
    demo_parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    demo_parser.add_argument("--output", type=Path, default=Path(".tokenpilot") / "runs" / "demo")

    experiment_parser = commands.add_parser(
        "experiment", help="Run a configured standard-vs-optimized agent experiment"
    )
    experiment_parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "config"
        / "experiments"
        / "synthetic-two-arm.json",
    )
    experiment_parser.add_argument("--dry-run", action="store_true")
    experiment_parser.add_argument("--confirm-paid", action="store_true")
    experiment_parser.add_argument(
        "--output", type=Path, default=Path(".tokenpilot") / "runs" / "experiment.json"
    )

    smoke_parser = commands.add_parser(
        "smoke", help="Run one explicitly authorized Anthropic tool-use smoke task"
    )
    smoke_parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "config"
        / "experiments"
        / "anthropic-smoke.json",
    )
    smoke_parser.add_argument("--dry-run", action="store_true")
    smoke_parser.add_argument("--confirm-paid", action="store_true")
    smoke_parser.add_argument(
        "--output", type=Path, default=Path(".tokenpilot") / "runs" / "anthropic-smoke.json"
    )

    researcher_smoke_parser = commands.add_parser(
        "researcher-smoke",
        help="Run one explicitly authorized researcher proposal-generation smoke task",
    )
    researcher_smoke_parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "config"
        / "experiments"
        / "researcher-smoke.json",
    )
    researcher_smoke_parser.add_argument("--provider", type=str, default=None)
    researcher_smoke_parser.add_argument("--model", type=str, default=None)
    researcher_smoke_parser.add_argument(
        "--endpoint", type=str, default="http://127.0.0.1:11434"
    )
    researcher_smoke_parser.add_argument("--dry-run", action="store_true")
    researcher_smoke_parser.add_argument("--confirm-paid", action="store_true")
    researcher_smoke_parser.add_argument("--allow-local-inference", action="store_true")
    researcher_smoke_parser.add_argument(
        "--output",
        type=Path,
        default=Path(".tokenpilot") / "runs" / "researcher-smoke.json",
    )

    optimize_parser = commands.add_parser(
        "optimize", help="Run the configured offline environment optimizer"
    )
    optimize_parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "config"
        / "optimization"
        / "offline.json",
    )
    optimize_parser.add_argument("--dry-run", action="store_true")
    optimize_parser.add_argument("--allow-local-inference", action="store_true")
    optimize_parser.add_argument(
        "--output", type=Path, default=Path(".tokenpilot") / "runs" / "optimization.json"
    )

    benchmark_parser = commands.add_parser(
        "benchmark", help="Run the local coding-agent benchmark comparison across conditions"
    )
    benchmark_parser.add_argument("--model", type=str, default="qwen3:4b")
    benchmark_parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:11434")
    benchmark_parser.add_argument("--allow-local-inference", action="store_true")
    benchmark_parser.add_argument(
        "--condition",
        choices=["all", "baseline", "static", "tokenpilot"],
        default="all",
        help="Condition(s) to evaluate (default: all)",
    )
    benchmark_parser.add_argument(
        "--task",
        type=str,
        default="all",
        help="Task ID to evaluate or 'all' (default: all)",
    )
    benchmark_parser.add_argument(
        "--train-task",
        type=str,
        default=None,
        help="Task ID for training split (default: rsa-assert-int-bool)",
    )
    benchmark_parser.add_argument(
        "--validation-task",
        type=str,
        default=None,
        help="Task ID for validation split (default: rsa-byte-size-negative)",
    )
    benchmark_parser.add_argument(
        "--holdout-task",
        type=str,
        default=None,
        help="Task ID for holdout split (default: rsa-int2bytes-fill-size)",
    )
    benchmark_parser.add_argument(
        "--require-sealed-holdout",
        action="store_true",
        help="Enforce strict holdout isolation; fail if splits overlap or holdout is not sealed",
    )
    benchmark_parser.add_argument(
        "--adaptive-gate",
        action="store_true",
        help="Enable Adaptive Optimization Gate to intercept unbeneficial researcher invocation",
    )
    benchmark_parser.add_argument(
        "--target-reuse-n",
        type=int,
        default=100,
        help="Target workload reuse scenario N for gate break-even analysis (default: 100)",
    )
    benchmark_parser.add_argument("--max-turns", type=int, default=8)
    benchmark_parser.add_argument("--timeout", type=float, default=180.0)
    benchmark_parser.add_argument("--repetitions", type=int, default=1)
    benchmark_parser.add_argument(
        "--protocol",
        type=Path,
        default=None,
        help="Path to frozen experiment protocol JSON file to execute",
    )
    benchmark_parser.add_argument(
        "--protocol-preset",
        "--preset",
        dest="protocol_preset",
        choices=[
            "stage7-pilot",
            "stage7-active-static-pilot",
            "stage7-reliable-pilot",
            "stage7-cost-benchmark",
            "stage7-5-verified-repair",
            "stage7-6-reliability-ablation",
            "stage8a-navigation-ablation",
            "stage8b-repair-reliability",
            "stage8b1-structured-editing",
            "stage8b2-small-model-reliability",
            "stage9a-stronger-model-baseline",
            "stage9a1-stronger-model-baseline",
            "stage9b-navigation-cost-pilot",
            "stage10a-adaptive-recovery-pilot",
            "stage10b-development-pilot",
            "stage10b-holdout-evaluation",
            "stage10d-prospective-benchmark",
        ],
        default=None,
        help="Execute under a frozen protocol preset (e.g. stage7-pilot, stage7-active-static-pilot, stage7-reliable-pilot, stage7-cost-benchmark, stage7-5-verified-repair, stage7-6-reliability-ablation, stage8a-navigation-ablation, stage8b-repair-reliability, stage8b1-structured-editing, stage8b2-small-model-reliability, stage9a-stronger-model-baseline, stage9a1-stronger-model-baseline, stage9b-navigation-cost-pilot, stage10a-adaptive-recovery-pilot, stage10b-development-pilot, stage10b-holdout-evaluation, stage10d-prospective-benchmark)",
    )
    benchmark_parser.add_argument(
        "--allow-legacy-replay",
        action="store_true",
        help="Allow replaying historical protocols lacking recovery policy versions under strict legacy semantics (0 recoveries)",
    )
    benchmark_parser.add_argument(
        "--sealed-bundle", type=Path,
        help="Local private grader bundle for a frozen holdout protocol",
    )
    benchmark_parser.add_argument(
        "--export-evidence",
        type=Path,
        default=None,
        help="Export a verifiable evidence bundle to directory (manifest, runs, summary, methodology, checksums)",
    )
    benchmark_parser.add_argument(
        "--require-clean-tree",
        action="store_true",
        help="Enforce that the repository working tree has no uncommitted modifications; fail closed before inference if dirty",
    )
    benchmark_parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Execute preflight integrity, environment, and model checks without running model inference",
    )
    benchmark_parser.add_argument(
        "--authorize-holdout-evaluation",
        action="store_true",
        help="Explicit operator authorization required to execute benchmarks containing sealed holdout tasks",
    )
    benchmark_parser.add_argument(
        "--allow-offline",
        action="store_true",
        help="Allow preflight check to pass without a running local model daemon (only valid for non-holdout development protocols)",
    )
    benchmark_parser.add_argument("--dry-run", action="store_true")
    benchmark_parser.add_argument(
        "--output",
        type=Path,
        default=Path(".tokenpilot") / "runs" / "benchmark.json",
    )

    protocol_parser = commands.add_parser(
        "protocol", help="Manage and verify frozen benchmark experiment protocols"
    )
    protocol_sub = protocol_parser.add_subparsers(dest="protocol_action", required=True)

    proto_inspect = protocol_sub.add_parser("inspect", help="Inspect a frozen protocol JSON")
    proto_inspect.add_argument("path", type=Path, help="Path to protocol JSON file")

    proto_export = protocol_sub.add_parser("export", help="Export a frozen protocol JSON")
    proto_export.add_argument(
        "--preset",
        "--protocol-preset",
        dest="preset",
        choices=[
            "stage7-pilot",
            "stage7-active-static-pilot",
            "stage7-reliable-pilot",
            "stage7-cost-benchmark",
            "stage7-5-verified-repair",
            "stage7-6-reliability-ablation",
            "stage8a-navigation-ablation",
            "stage8b-repair-reliability",
            "stage8b1-structured-editing",
            "stage8b2-small-model-reliability",
            "stage9a-stronger-model-baseline",
            "stage9a1-stronger-model-baseline",
            "stage9b-navigation-cost-pilot",
            "stage10a-adaptive-recovery-pilot",
            "stage10b-development-pilot",
            "stage10b-holdout-evaluation",
            "stage10d-prospective-benchmark",
        ],
        default="stage7-pilot",
    )
    proto_export.add_argument("--output", type=Path, required=True, help="Output JSON path")
    proto_export.add_argument("--task", type=str, default="rsa-int2bytes-fill-size")
    proto_export.add_argument("--repetitions", type=int, default=1)
    proto_export.add_argument("--max-turns", type=int, default=8)
    proto_export.add_argument("--timeout", type=float, default=180.0)

    proto_val = protocol_sub.add_parser("validate", help="Validate test file hashes against frozen protocol")
    proto_val.add_argument("path", type=Path, help="Path to protocol JSON file")

    verify_parser = commands.add_parser(
        "verify-evidence",
        help="Independently verify Aurolio evidence bundle mathematical, file, and privacy integrity",
    )
    verify_parser.add_argument("bundle", type=Path, help="Directory path to evidence bundle")
    verify_parser.add_argument(
        "--json", action="store_true", help="Output verification result as JSON"
    )

    audit_parser = commands.add_parser(
        "audit-graders", help="Verify prospective graders against local upstream revisions"
    )
    prospective_audit.add_arguments(audit_parser)
    commands.add_parser("runtime-demo", help="Exercise the general agent SDK with offline fixtures")
    compact_parser = commands.add_parser(
        "compact-context", help="Remove duplicate unpinned blocks from a local JSON context array",
    )
    compact_parser.add_argument(
        "input", nargs="?", default="-", help="Input JSON file or - for standard input",
    )
    compact_parser.add_argument(
        "--stats", action="store_true", help="Write block counts and removed UTF-8 bytes to stderr",
    )
    local_eval_parser = commands.add_parser(
        "evaluate-ollama", help="Measure context deduplication against an installed local model",
    )
    local_eval_parser.add_argument("cases", type=Path, help="JSON file with exact-answer cases")
    local_eval_parser.add_argument("--model", required=True, help="Exact installed Ollama model tag")
    local_eval_parser.add_argument("--structured", action="store_true",
                                   help="Require a JSON answer in both comparison arms")
    local_eval_parser.add_argument("--hourly-rate", type=float,
                                   help="Optional local compute estimate in USD per hour")
    mine_parser = commands.add_parser(
        "mine-tasks",
        help="Mine test-verified repair tasks from upstream Git history (clones repositories, runs their tests)",
    )
    mine_parser.add_argument("--repos", nargs="*", help="Repository names from the default list (default: all)")
    mine_parser.add_argument("--cache", type=Path, default=Path(".tokenpilot/mining-cache"))
    mine_parser.add_argument("--max-commits", type=int, default=1500)
    mine_parser.add_argument("--max-source-lines", type=int, default=40)
    mine_parser.add_argument("--holdout-repos", nargs="*", default=[])
    mine_parser.add_argument("--output", type=Path, default=Path("benchmarks/tasks/mined_catalog.json"))
    materialize_parser = commands.add_parser(
        "materialize-tasks", help="Write and hash-verify agent workspace snapshots for a mined task catalog",
    )
    materialize_parser.add_argument("--catalog", type=Path, default=Path("benchmarks/tasks/mined_catalog.json"))
    materialize_parser.add_argument("--cache", type=Path, default=Path(".tokenpilot/mining-cache"))
    materialize_parser.add_argument("--snapshots", type=Path, default=Path(".tokenpilot/task-snapshots"))
    diagnose_parser = commands.add_parser(
        "diagnose-runs", help="Summarise why recorded coding-agent attempts failed",
    )
    diagnose_parser.add_argument(
        "runs", type=Path, help="Evidence bundle directory or runs.jsonl file",
    )
    localize_parser = commands.add_parser(
        "localize", help="Rank source files and functions likely to need a fix for failing tests",
    )
    localize_parser.add_argument("workspace", type=Path)
    localize_parser.add_argument("--tests", nargs="+", required=True, help="Failing unittest ids")
    localize_parser.add_argument("--package-dir", action="append", help="Source directory (repeatable)")
    localize_parser.add_argument("--test-output", type=Path, help="File with one run of the failing tests")
    eval_localizer_parser = commands.add_parser(
        "eval-localizer", help="Evaluate the localizer offline on mined development tasks (no model calls)",
    )
    eval_localizer_parser.add_argument("--catalog", type=Path, default=Path("benchmarks/tasks/mined_catalog.json"))
    eval_localizer_parser.add_argument("--cache", type=Path, default=Path(".tokenpilot/mining-cache"))
    eval_localizer_parser.add_argument("--snapshots", type=Path, default=Path(".tokenpilot/task-snapshots"))
    eval_localizer_parser.add_argument("--splits", nargs="+", default=["training", "validation"],
                                       choices=["training", "validation"])
    eval_localizer_parser.add_argument("--output", type=Path, help="Write the full per-task report here")
    dashboard_parser = commands.add_parser(
        "dashboard", help="View verified benchmark evidence and local SDK activity",
    )
    dashboard_parser.add_argument("--port", type=int, default=8765)
    dashboard_parser.add_argument(
        "--bundle", action="append", type=Path,
        help="Include a verified evidence bundle (repeat to compare sources)",
    )
    dashboard_parser.add_argument(
        "--database", type=Path, default=Path(".tokenpilot/aurolio-runtime.sqlite"),
        help="Read local SDK telemetry from this database",
    )

    args = parser.parse_args(argv)
    if args.command == "compact-context":
        from aurolio.context import compact_json_context

        try:
            if args.input == "-":
                raw = getattr(sys.stdin, "buffer", sys.stdin).read()
            else:
                raw = Path(args.input).read_bytes()
            data = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            compacted, stats = compact_json_context(data, stats=args.stats)
        except (OSError, ValueError, TypeError, RecursionError) as error:
            compact_parser.error(str(error))
        print(json.dumps(compacted, separators=(",", ":")))
        if args.stats:
            print(json.dumps(stats), file=sys.stderr)
        return

    if args.command == "evaluate-ollama":
        import httpx2

        from aurolio.local_eval import evaluate, load_cases

        try:
            result = evaluate(load_cases(args.cases), args.model, structured=args.structured,
                              hourly_rate=args.hourly_rate)
        except (OSError, ValueError, TypeError, AttributeError, KeyError, httpx2.HTTPError) as error:
            local_eval_parser.error(f"Evaluation preflight failed: {error}")
        print(json.dumps(result, indent=2, allow_nan=False))
        if not result["complete"]:
            raise SystemExit(1)
        return

    if args.command == "mine-tasks":
        import platform

        from .benchmark.mining import DEFAULT_REPOS, assign_splits, mine_repo, write_catalog

        specs = [r for r in DEFAULT_REPOS if not args.repos or r.name in args.repos]
        unknown = set(args.repos or ()) - {r.name for r in specs}
        if unknown:
            mine_parser.error(f"unknown repositories: {sorted(unknown)}")
        found = []
        for spec in specs:
            mined = mine_repo(spec, args.cache, max_commits=args.max_commits,
                              max_source_lines=args.max_source_lines,
                              log=lambda line: print(line, file=sys.stderr, flush=True))
            print(f"{spec.name}: {len(mined)} verified candidates", file=sys.stderr, flush=True)
            found.extend(mined)
        assign_splits(found, args.holdout_repos)
        write_catalog(args.output, found, specs, holdout_repos=args.holdout_repos,
                      python_version=platform.python_version())
        print(json.dumps({"catalog": str(args.output), "tasks": len(found)}, indent=2))
        return

    if args.command == "materialize-tasks":
        from .benchmark.mining import RepoSpec, ensure_clone, load_catalog, materialize

        data = load_catalog(args.catalog)
        repos = {r["name"]: RepoSpec(**{**r, "package_dirs": tuple(r["package_dirs"]),
                                        "test_dirs": tuple(r["test_dirs"])}) for r in data["repositories"]}
        mismatched = []
        for entry in data["tasks"]:
            repo = ensure_clone(repos[entry["repo"]], args.cache)
            digest = materialize(repo, entry, args.snapshots / entry["task_id"])
            if digest != entry["snapshot_sha256"]:
                mismatched.append(entry["task_id"])
        print(json.dumps({"materialized": len(data["tasks"]), "hash_mismatches": mismatched}, indent=2))
        if mismatched:
            raise SystemExit(1)
        return

    if args.command == "diagnose-runs":
        from aurolio.diagnostics import diagnose_runs, load_runs

        try:
            report = diagnose_runs(load_runs(args.runs))
        except (OSError, ValueError, TypeError) as error:
            diagnose_parser.error(str(error))
        print(json.dumps(report, indent=2))
        return

    if args.command == "localize":
        from aurolio.localizer import localize

        output = args.test_output.read_text(encoding="utf-8", errors="replace") if args.test_output else None
        result = localize(args.workspace, args.tests, package_dirs=args.package_dir, test_output=output)
        print(json.dumps({**result.to_dict(), "hint": result.hint()}, indent=2))
        return

    if args.command == "eval-localizer":
        from .benchmark.localization_eval import evaluate_catalog

        report = evaluate_catalog(args.catalog, args.cache, args.snapshots, splits=args.splits,
                                  log=lambda line: print(line, file=sys.stderr, flush=True))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
        return

    if args.command == "runtime-demo":
        from aurolio.offline import run_demo

        print(json.dumps(run_demo(), indent=2))
        return

    if args.command == "dashboard":
        from aurolio.dashboard import create_server

        bundles = args.bundle
        if bundles is None:
            evidence_path = Path("benchmarks/evidence")
            bundles = sorted(
                (item for item in evidence_path.glob("*") if (item / "summary.json").is_file()),
                reverse=True,
            )
            bundles.sort(key=lambda item: item.name != "stage10g_sealed_readiness")
        try:
            server = create_server(args.port, bundles, args.database)
        except (OSError, OverflowError) as error:
            dashboard_parser.error(str(error))
        with server:
            print(f"Aurolio dashboard http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return

    if args.command == "audit-graders":
        if prospective_audit.run(args, audit_parser):
            raise SystemExit(1)
        return

    if args.command == "verify-evidence":
        from .evidence import verify_evidence_bundle

        bundle_dir = args.bundle.resolve()
        result = verify_evidence_bundle(bundle_dir)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(result.format_report())
        if not result.valid:
            raise SystemExit(1)
        return

    if args.command == "protocol":
        if args.protocol_action == "export":
            from .benchmark.protocol import (
                create_stage7_5_verified_repair_protocol,
                create_stage7_6_reliability_ablation_protocol,
                create_stage7_active_static_pilot_protocol,
                create_stage7_cost_benchmark_protocol,
                create_stage7_pilot_protocol,
                create_stage7_reliable_pilot_protocol,
                create_stage8a_navigation_ablation_protocol,
                create_stage8b1_structured_editing_protocol,
                create_stage8b2_small_model_reliability_protocol,
                create_stage8b_repair_reliability_protocol,
                create_stage9a1_stronger_model_baseline_protocol,
                create_stage9a_stronger_model_baseline_protocol,
                create_stage9b_navigation_cost_pilot_protocol,
                create_stage10a_adaptive_recovery_protocol,
                create_stage10b_development_pilot_protocol,
                create_stage10b_holdout_evaluation_protocol,
                create_stage10d_prospective_benchmark_protocol,
            )
            from .benchmark.tasks import get_task_by_id

            target_task = get_task_by_id(args.task, prospective=True)
            if args.preset == "stage10d-prospective-benchmark":
                chosen_model = getattr(args, "model", None)
                if not chosen_model or chosen_model == "qwen3:4b":
                    chosen_model = "qwen2.5-coder:7b"
                proto = create_stage10d_prospective_benchmark_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                    model=chosen_model,
                )
            elif args.preset == "stage10b-development-pilot":
                chosen_model = getattr(args, "model", None)
                if not chosen_model or chosen_model == "qwen3:4b":
                    chosen_model = "qwen2.5-coder:7b"
                proto = create_stage10b_development_pilot_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                    model=chosen_model,
                )
            elif args.preset == "stage10b-holdout-evaluation":
                chosen_model = getattr(args, "model", None)
                if not chosen_model or chosen_model == "qwen3:4b":
                    chosen_model = "qwen2.5-coder:7b"
                proto = create_stage10b_holdout_evaluation_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                    model=chosen_model,
                )
            elif args.preset == "stage10a-adaptive-recovery-pilot":
                chosen_model = getattr(args, "model", None)
                if not chosen_model or chosen_model == "qwen3:4b":
                    chosen_model = "qwen2.5-coder:7b"
                proto = create_stage10a_adaptive_recovery_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                    model=chosen_model,
                )
            elif args.preset == "stage9b-navigation-cost-pilot":
                chosen_model = getattr(args, "model", None)
                if not chosen_model or chosen_model == "qwen3:4b":
                    chosen_model = "qwen2.5-coder:7b"
                proto = create_stage9b_navigation_cost_pilot_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                    model=chosen_model,
                )
            elif args.preset == "stage9a1-stronger-model-baseline":
                chosen_model = getattr(args, "model", None)
                if not chosen_model or chosen_model == "qwen3:4b":
                    chosen_model = "qwen2.5-coder:7b"
                proto = create_stage9a1_stronger_model_baseline_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                    model=chosen_model,
                )
            elif args.preset == "stage9a-stronger-model-baseline":
                chosen_model = getattr(args, "model", None)
                if not chosen_model or chosen_model == "qwen3:4b":
                    chosen_model = "qwen2.5-coder:7b"
                proto = create_stage9a_stronger_model_baseline_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                    model=chosen_model,
                )
            elif args.preset == "stage8b2-small-model-reliability":
                proto = create_stage8b2_small_model_reliability_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            elif args.preset == "stage8b1-structured-editing":
                proto = create_stage8b1_structured_editing_protocol(
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            elif args.preset == "stage8b-repair-reliability":
                proto = create_stage8b_repair_reliability_protocol(
                    task=target_task,
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            elif args.preset == "stage8a-navigation-ablation":
                proto = create_stage8a_navigation_ablation_protocol(
                    task=target_task,
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            elif args.preset == "stage7-6-reliability-ablation":
                proto = create_stage7_6_reliability_ablation_protocol(
                    task=target_task,
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            elif args.preset == "stage7-5-verified-repair":
                proto = create_stage7_5_verified_repair_protocol(
                    task=target_task,
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            elif args.preset == "stage7-cost-benchmark":
                proto = create_stage7_cost_benchmark_protocol(
                    task=target_task,
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            elif args.preset == "stage7-reliable-pilot":
                proto = create_stage7_reliable_pilot_protocol(
                    task=target_task,
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            elif args.preset == "stage7-active-static-pilot":
                proto = create_stage7_active_static_pilot_protocol(
                    task=target_task,
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            else:
                proto = create_stage7_pilot_protocol(
                    task=target_task,
                    repetitions=args.repetitions,
                    max_turns=args.max_turns,
                    timeout_seconds=args.timeout,
                )
            out_p = proto.save(args.output)
            print(
                json.dumps(
                    {
                        "path": str(out_p),
                        "protocol_hash": proto.protocol_hash,
                        "protocol_id": proto.protocol_id,
                        "status": "exported",
                    },
                    indent=2,
                )
            )
            return

        if args.protocol_action == "inspect":
            from .benchmark.protocol import ExperimentProtocol

            proto = ExperimentProtocol.load(args.path)
            print(json.dumps(proto.to_dict(), indent=2))
            return

        if args.protocol_action == "validate":
            from .benchmark.protocol import ExperimentProtocol

            proto = ExperimentProtocol.load(args.path)
            violations = proto.validate_test_integrity()
            prompt_violations = proto.validate_prompt_integrity()
            all_violations = violations + prompt_violations
            if all_violations:
                print(f"Validation failed with {len(all_violations)} errors:")
                for v in all_violations:
                    print(f"  [ERROR] {v}")
                raise SystemExit(1)
            print(
                f"Protocol '{proto.protocol_id}' test and prompt integrity validated successfully (hash: {proto.protocol_hash})."
            )
            return

    if args.command == "demo":
        result = demo(args.project.resolve(), args.output.resolve())
        print(json.dumps(result, indent=2))
        print(f"\nReports written to: {args.output.resolve()}")
        return

    if args.command == "benchmark":
        from .benchmark.protocol import ExperimentProtocol, create_stage7_pilot_protocol
        from .benchmark.runner import BenchmarkRunner
        from .benchmark.tasks import BENCHMARK_TASKS, get_task_by_id
        from .ollama_agent import OllamaAgentConfig

        # Protocol-driven benchmark execution
        protocol: ExperimentProtocol | None = None
        preset_name = getattr(args, "protocol_preset", None)
        if preset_name in (
            "stage7-pilot",
            "stage7-active-static-pilot",
            "stage7-reliable-pilot",
            "stage7-cost-benchmark",
            "stage7-5-verified-repair",
            "stage7-6-reliability-ablation",
            "stage8a-navigation-ablation",
            "stage8b-repair-reliability",
            "stage8b1-structured-editing",
            "stage8b2-small-model-reliability",
            "stage9a-stronger-model-baseline",
            "stage9a1-stronger-model-baseline",
            "stage9b-navigation-cost-pilot",
            "stage10a-adaptive-recovery-pilot",
            "stage10b-development-pilot",
            "stage10b-holdout-evaluation",
            "stage10d-prospective-benchmark",
        ):
            if preset_name == "stage10d-prospective-benchmark":
                preset_filename = "stage10d_prospective_benchmark.json"
                pinned_task = "rsa-byte-size-negative, tinydb-queries-matches-flags"
                allowed_tasks = ("rsa-byte-size-negative", "tinydb-queries-matches-flags")
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'adaptive_contextual_retrieval')"
            elif preset_name == "stage10b-development-pilot":
                preset_filename = "stage10b_development_pilot.json"
                pinned_task = "rsa-assert-int-bool, rsa-int2bytes-fill-size, tinydb-operations-increment-type, tinydb-queries-matches-flags"
                allowed_tasks = (
                    "rsa-assert-int-bool",
                    "rsa-int2bytes-fill-size",
                    "tinydb-operations-increment-type",
                    "tinydb-queries-matches-flags",
                )
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'minimal_error_hint', 'cheap_symbol_lookup', 'adaptive_contextual_retrieval')"
            elif preset_name == "stage10b-holdout-evaluation":
                preset_filename = "stage10b_holdout_evaluation.json"
                pinned_task = "rsa-byte-size-negative, tinydb-storage-readonly-write"
                allowed_tasks = ("rsa-byte-size-negative", "tinydb-storage-readonly-write")
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'minimal_error_hint', 'cheap_symbol_lookup', 'adaptive_contextual_retrieval')"
            elif preset_name == "stage10a-adaptive-recovery-pilot":
                preset_filename = "stage10a_adaptive_recovery_pilot.json"
                pinned_task = "rsa-assert-int-bool, rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-assert-int-bool", "rsa-int2bytes-fill-size")
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'minimal_error_hint', 'adaptive_contextual_retrieval')"
            elif preset_name == "stage9b-navigation-cost-pilot":
                preset_filename = "stage9b_navigation_cost_pilot.json"
                pinned_task = "rsa-assert-int-bool, rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-assert-int-bool", "rsa-int2bytes-fill-size")
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'passive_static', 'active_static', 'prompt_control', 'search_first_control')"
            elif preset_name == "stage9a1-stronger-model-baseline":
                preset_filename = "stage9a1_stronger_model_baseline.json"
                pinned_task = "rsa-assert-int-bool, rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-assert-int-bool", "rsa-int2bytes-fill-size")
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline',)"
            elif preset_name == "stage9a-stronger-model-baseline":
                preset_filename = "stage9a_stronger_model_baseline.json"
                pinned_task = "rsa-assert-int-bool, rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-assert-int-bool", "rsa-int2bytes-fill-size")
                pinned_turns = ("6", "8")
                pinned_timeouts = ("120", "120.0", "180", "180.0")
                expected_conds = "('baseline',)"
            elif preset_name == "stage8b2-small-model-reliability":
                preset_filename = "stage8b2_small_model_reliability.json"
                pinned_task = "rsa-assert-int-bool, rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-assert-int-bool", "rsa-int2bytes-fill-size")
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('legacy_editing', 'structured_editing', 'structured_v2_editing')"
            elif preset_name == "stage8b1-structured-editing":
                preset_filename = "stage8b1_structured_editing.json"
                pinned_task = "rsa-assert-int-bool, rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-assert-int-bool", "rsa-int2bytes-fill-size")
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('legacy_editing', 'structured_editing')"
            elif preset_name == "stage8b-repair-reliability":
                preset_filename = "stage8b_repair_reliability.json"
                pinned_task = "rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-int2bytes-fill-size",)
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'passive_static', 'active_static', 'prompt_control')"
            elif preset_name == "stage8a-navigation-ablation":
                preset_filename = "stage8a_navigation_ablation.json"
                pinned_task = "rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-int2bytes-fill-size",)
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'passive_static', 'active_static', 'prompt_control')"
            elif preset_name == "stage7-pilot":
                preset_filename = "stage7_pilot.json"
                pinned_task = "rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-int2bytes-fill-size",)
                pinned_turns = "6"
                pinned_timeouts = ("120", "120.0")
                expected_conds = "('baseline', 'static')"
            elif preset_name == "stage7-active-static-pilot":
                preset_filename = "stage7_active_static_pilot.json"
                pinned_task = "rsa-int2bytes-fill-size"
                allowed_tasks = ("rsa-int2bytes-fill-size",)
                pinned_turns = "6"
                pinned_timeouts = ("120", "120.0")
                expected_conds = "('baseline', 'active_static')"
            elif preset_name == "stage7-6-reliability-ablation":
                preset_filename = "stage7_6_reliability_ablation.json"
                pinned_task = "rsa-assert-int-bool"
                allowed_tasks = ("rsa-assert-int-bool",)
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'static', 'active_static')"
            elif preset_name == "stage7-5-verified-repair":
                preset_filename = "stage7_5_verified_repair.json"
                pinned_task = "rsa-assert-int-bool"
                allowed_tasks = ("rsa-assert-int-bool",)
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'active_static')"
            elif preset_name == "stage7-cost-benchmark":
                preset_filename = "stage7_cost_benchmark.json"
                pinned_task = "rsa-assert-int-bool"
                allowed_tasks = ("rsa-assert-int-bool",)
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'active_static')"
            else:  # stage7-reliable-pilot
                preset_filename = "stage7_reliable_pilot.json"
                pinned_task = "rsa-assert-int-bool"
                allowed_tasks = ("rsa-assert-int-bool",)
                pinned_turns = "8"
                pinned_timeouts = ("180", "180.0")
                expected_conds = "('baseline', 'active_static')"

            pilot_json = Path(__file__).resolve().parents[2] / "benchmarks" / "protocols" / preset_filename
            if not pilot_json.is_file():
                raise FileNotFoundError(f"Checked-in protocol preset file missing at: {pilot_json}")

            raw_args = list(sys.argv[1:] if argv is None else argv)
            conflicts: list[str] = []

            def _get_flag(flag: str) -> str | None:
                for i, a in enumerate(raw_args):
                    if a == flag and i + 1 < len(raw_args):
                        return raw_args[i + 1]
                    if a.startswith(f"{flag}="):
                        return a.split("=", 1)[1]
                return None

            user_task = _get_flag("--task")
            if user_task is not None and user_task != "all" and user_task not in allowed_tasks:
                conflicts.append(f"--task '{user_task}' (preset pins '{pinned_task}')")

            user_rep = _get_flag("--repetitions")
            if user_rep is not None and user_rep != "1":
                conflicts.append(f"--repetitions {user_rep} (preset pins 1)")

            user_turns = _get_flag("--max-turns")
            is_turn_mismatch = (
                user_turns not in pinned_turns
                if isinstance(pinned_turns, tuple)
                else user_turns != pinned_turns
            )
            if user_turns is not None and is_turn_mismatch:
                expected_disp = ", ".join(pinned_turns) if isinstance(pinned_turns, tuple) else pinned_turns
                conflicts.append(f"--max-turns {user_turns} (preset pins {expected_disp})")

            user_timeout = _get_flag("--timeout")
            if user_timeout is not None and user_timeout not in pinned_timeouts:
                conflicts.append(f"--timeout {user_timeout} (preset pins {pinned_timeouts[0]})")

            user_cond = _get_flag("--condition")
            if user_cond is not None and user_cond != "all":
                conflicts.append(f"--condition '{user_cond}' (preset evaluates {expected_conds})")

            if conflicts:
                raise ValueError(
                    f"Conflicting options for --protocol-preset {preset_name}: {'; '.join(conflicts)}. "
                    "The named preset loads only the exact checked-in protocol. To execute a modified or newly "
                    "generated protocol, use 'tokenpilot protocol export' followed by '--protocol <path>'."
                )

            protocol = ExperimentProtocol.load(pilot_json)
        elif getattr(args, "protocol", None) is not None:
            protocol = ExperimentProtocol.load(args.protocol.resolve())

        sealed_tasks = {}
        if args.sealed_bundle:
            if protocol is None or not any(t.independent_audit_sha256 for t in protocol.tasks):
                raise ValueError("--sealed-bundle requires a frozen protocol with private graders")
            from urllib.parse import urlsplit

            from .benchmark.sealed_holdout import load_sealed_tasks

            endpoint = urlsplit(protocol.ollama_endpoint)
            if (
                endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "::1"}
                or endpoint.username is not None or endpoint.path not in {"", "/"}
                or endpoint.query or endpoint.fragment
            ):
                raise ValueError("A sealed holdout requires a numeric loopback Ollama endpoint")
            sealed_tasks = load_sealed_tasks(args.sealed_bundle)

        if protocol is not None:
            allow_local_inference = bool(args.allow_local_inference)
            if not allow_local_inference and not args.dry_run and not getattr(args, "preflight_only", False):
                raise PermissionError(
                    "Live benchmark execution requires explicit authorization via --allow-local-inference flag."
                )

            is_legacy_protocol = (
                "recovery_policy_version" not in protocol.runtime_config
                or protocol.runtime_config.get("recovery_policy_version") == "legacy"
            )
            allow_legacy_replay = getattr(args, "allow_legacy_replay", False)

            if is_legacy_protocol and not allow_legacy_replay and not args.dry_run:
                raise RuntimeError(
                    f"Historical protocol '{protocol.protocol_id}' lacks explicit recovery policy versions. "
                    "Replaying historical protocols in the upgraded harness cannot silently adopt new recovery semantics. "
                    "To execute under strict historical legacy semantics (0 recoveries), pass '--allow-legacy-replay'. "
                    "To evaluate with upgraded recovery semantics, export a new protocol using 'tokenpilot protocol export'."
                )

            agent_kwargs: dict[str, Any] = {
                "model": protocol.target_model,
                "endpoint": protocol.ollama_endpoint,
                "max_turns": int(protocol.runtime_config.get("max_turns", args.max_turns)),
                "timeout_seconds": float(protocol.runtime_config.get("timeout_seconds", args.timeout)),
                "allow_local_inference": allow_local_inference,
                "temperature": float(protocol.runtime_config.get("temperature", 0.0)),
                "max_tokens": int(protocol.runtime_config.get("max_tokens", 4096)),
                "think": bool(protocol.runtime_config.get("think", False)),
            }
            if is_legacy_protocol:
                agent_kwargs["recovery_policy_version"] = "legacy"
                agent_kwargs["parser_policy_version"] = "legacy"
                agent_kwargs["max_truncation_recoveries"] = 0
                agent_kwargs["max_no_tool_recoveries"] = 0
                agent_kwargs["max_invalid_arg_recoveries"] = 0
            else:
                if "max_truncation_recoveries" in protocol.runtime_config:
                    agent_kwargs["max_truncation_recoveries"] = int(protocol.runtime_config["max_truncation_recoveries"])
                if "max_no_tool_recoveries" in protocol.runtime_config:
                    agent_kwargs["max_no_tool_recoveries"] = int(protocol.runtime_config["max_no_tool_recoveries"])
                if "max_invalid_arg_recoveries" in protocol.runtime_config:
                    agent_kwargs["max_invalid_arg_recoveries"] = int(protocol.runtime_config["max_invalid_arg_recoveries"])
                if "recovery_policy_version" in protocol.runtime_config:
                    agent_kwargs["recovery_policy_version"] = str(protocol.runtime_config["recovery_policy_version"])
                if "parser_policy_version" in protocol.runtime_config:
                    agent_kwargs["parser_policy_version"] = str(protocol.runtime_config["parser_policy_version"])
            agent_config = OllamaAgentConfig(**agent_kwargs)

            cfg_mismatches = protocol.validate_runtime_config(agent_config)
            test_violations = protocol.validate_test_integrity(
                sealed_tasks=sealed_tasks
            ) if sealed_tasks else protocol.validate_test_integrity()
            prompt_violations = protocol.validate_prompt_integrity()

            # Holdout detection and execution gate
            is_holdout = any(t.split == "holdout" for t in protocol.tasks) or "holdout" in str(preset_name)
            require_clean = bool(getattr(args, "require_clean_tree", False) or is_holdout)

            from .evidence import get_git_metadata

            project_root = Path(__file__).resolve().parents[2]
            git_meta = get_git_metadata(project_root)

            # Query local model status upfront
            model_accessible = False
            model_digest_matches = False
            observed_digest = None
            target_digest = getattr(protocol, "model_digest", None) or protocol.runtime_config.get("model_digest")
            try:
                import urllib.request

                with urllib.request.urlopen(
                    f"{agent_config.endpoint.rstrip('/')}/api/tags", timeout=5.0
                ) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    for m in data.get("models", []):
                        if m.get("name") == agent_config.model or m.get("model") == agent_config.model:
                            model_accessible = True
                            observed_digest = m.get("digest")
                            if (not target_digest) or (observed_digest == target_digest):
                                model_digest_matches = True
                            break
            except (OSError, ValueError, TimeoutError) as preflight_err:
                logger.debug("Ollama model preflight query failed: %s", preflight_err)

            clean_tree = not git_meta["is_dirty"]
            git_commit = git_meta.get("git_commit")
            head_valid = bool(git_commit and git_commit != "unknown" and len(git_commit) == 40)
            tree_valid = bool(clean_tree and head_valid) if require_clean else clean_tree

            digest_conflict = bool(
                model_accessible
                and target_digest
                and not model_digest_matches
            )
            allow_offline = bool(getattr(args, "allow_offline", False)) and not is_holdout

            if allow_offline:
                model_valid = not digest_conflict
            else:
                model_valid = bool(
                    model_accessible
                    and (model_digest_matches or not target_digest)
                )

            operator_authorized = bool(getattr(args, "authorize_holdout_evaluation", False))
            auth_valid = operator_authorized if is_holdout else True

            allow_legacy_replay = bool(getattr(args, "allow_legacy_replay", False))
            valid_splits = {"training", "development", "validation", "holdout"}
            split_violations = validate_split_isolation(protocol.tasks, allow_legacy=allow_legacy_replay)
            splits_valid = (
                all(getattr(t, "split", "") in valid_splits for t in protocol.tasks)
                and len(split_violations) == 0
            )

            budgets_valid = protocol.has_bounded_resources()

            expected_hash = protocol.compute_protocol_hash()
            hash_valid = expected_hash == protocol.protocol_hash
            cfg_valid = len(cfg_mismatches) == 0
            tests_valid = len(test_violations) == 0
            prompts_valid = len(prompt_violations) == 0

            all_preflight_passed = bool(
                hash_valid
                and cfg_valid
                and tests_valid
                and prompts_valid
                and (tree_valid if require_clean else True)
                and model_valid
                and auth_valid
                and splits_valid
                and budgets_valid
            )

            if getattr(args, "preflight_only", False):
                preflight_result = {
                    "status": "PREFLIGHT_PASSED" if all_preflight_passed else "PREFLIGHT_FAILED",
                    "protocol_id": protocol.protocol_id,
                    "protocol_hash": protocol.protocol_hash,
                    "protocol_hash_valid": hash_valid,
                    "git_commit": git_commit,
                    "git_head_valid": head_valid,
                    "working_tree_clean": clean_tree,
                    "require_clean_tree": require_clean,
                    "tree_valid": tree_valid,
                    "target_model": agent_config.model,
                    "model_accessible": model_accessible,
                    "model_digest_matches": model_digest_matches,
                    "observed_model_digest": observed_digest,
                    "expected_model_digest": target_digest,
                    "model_valid": model_valid,
                    "config_valid": cfg_valid,
                    "tests_valid": tests_valid,
                    "prompts_valid": prompts_valid,
                    "is_holdout_protocol": is_holdout,
                    "operator_authorized": operator_authorized,
                    "auth_valid": auth_valid,
                    "splits_valid": splits_valid,
                    "budgets_valid": budgets_valid,
                    "allow_offline": allow_offline,
                    "tasks": [t.task_id for t in protocol.tasks],
                    "splits": {t.task_id: getattr(t, "split", "unknown") for t in protocol.tasks},
                    "violations": {
                        "cfg_mismatches": cfg_mismatches,
                        "test_violations": test_violations,
                        "prompt_violations": prompt_violations,
                        "split_violations": split_violations,
                    },
                    "budgets": protocol.budgets,
                }
                print(json.dumps(preflight_result, indent=2))
                if not all_preflight_passed:
                    raise SystemExit(1)
                return

            if require_clean and not tree_valid and not args.dry_run:
                raise RuntimeError(
                    "Cannot execute benchmark evaluation: Aurolio working tree has uncommitted modifications "
                    "or unknown git HEAD. Holdout evaluation and clean-tree execution require a clean, committed git state. "
                    "Commit all modified and untracked files before running inference."
                )

            if is_holdout and not operator_authorized and not args.dry_run:
                raise PermissionError(
                    f"Protocol '{protocol.protocol_id}' contains sealed holdout tasks. "
                    "Executing holdout evaluation requires explicit operator authorization via '--authorize-holdout-evaluation'. "
                    "To inspect protocol integrity without live model inference, pass '--preflight-only' or '--dry-run'."
                )

            if not model_valid and not args.dry_run:
                raise RuntimeError(
                    f"Cannot execute benchmark evaluation: target model '{agent_config.model}' is not accessible "
                    f"or digest does not match pinned protocol digest '{target_digest}'."
                )

            if args.dry_run:
                print(
                    json.dumps(
                        {
                            "acceptance_criteria": protocol.acceptance_criteria,
                            "attempt_matrix": [a.to_dict() for a in protocol.attempt_matrix],
                            "benchmark": "frozen-protocol",
                            "budgets": protocol.budgets,
                            "conditions": list(protocol.conditions),
                            "execution_order": [list(x) for x in protocol.execution_order],
                            "preflight_validation": {
                                "config_mismatches": cfg_mismatches,
                                "config_valid": cfg_valid,
                                "test_violations": test_violations,
                                "tests_valid": tests_valid,
                                "prompt_violations": prompt_violations,
                                "prompts_valid": prompts_valid,
                                "tree_valid": tree_valid,
                                "model_valid": model_valid,
                                "auth_valid": auth_valid,
                                "splits_valid": splits_valid,
                                "split_violations": split_violations,
                                "budgets_valid": budgets_valid,
                            },
                            "protocol_hash": protocol.protocol_hash,
                            "protocol_id": protocol.protocol_id,
                            "runtime_config": protocol.runtime_config,
                            "tasks": [t.to_dict() for t in protocol.tasks],
                        },
                        indent=2,
                    )
                )
                return

            if cfg_mismatches:
                raise ValueError(
                    f"Runtime configuration mismatch with frozen protocol: {'; '.join(cfg_mismatches)}"
                )
            if test_violations:
                raise ValueError(
                    f"Test suite integrity mismatch with frozen protocol: {'; '.join(test_violations)}"
                )
            if prompt_violations:
                raise ValueError(
                    f"Prompt template integrity mismatch with frozen protocol: {'; '.join(prompt_violations)}"
                )
            if split_violations:
                raise ValueError(
                    f"Benchmark split isolation violation: {'; '.join(split_violations)}"
                )
            if not hash_valid:
                raise ValueError(
                    f"Protocol hash mismatch: expected {protocol.protocol_hash}, computed {expected_hash}"
                )

            if not budgets_valid:
                raise ValueError("Frozen protocol requires positive finite resource budgets")

            runner = BenchmarkRunner(agent_config)
            report = runner.run_protocol(
                protocol, require_sealed_holdout=args.require_sealed_holdout, sealed_tasks=sealed_tasks,
            )

            if args.output:
                out_path = args.output.resolve()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

            if args.export_evidence:
                from .evidence import export_evidence_bundle

                export_evidence_bundle(report, args.export_evidence, config=agent_config)

            print(
                f"Protocol execution complete. Tasks: {len(report.tasks)}, Runs: {len(report.runs)}, "
                f"Protocol: {protocol.protocol_id}"
            )
            return

        tasks_to_run = (
            BENCHMARK_TASKS
            if args.task == "all"
            else (get_task_by_id(args.task),)
        )
        conditions_to_run = (
            ("baseline", "static", "tokenpilot")
            if args.condition == "all"
            else (args.condition,)
        )

        if args.dry_run:
            print(
                json.dumps(
                    {
                        "benchmark": "local-coding-agent",
                        "model": args.model,
                        "endpoint": args.endpoint,
                        "conditions": list(conditions_to_run),
                        "tasks": [t.task_id for t in tasks_to_run],
                        "max_turns": args.max_turns,
                        "timeout_seconds": args.timeout,
                        "repetitions": args.repetitions,
                        "allow_local_inference": args.allow_local_inference,
                    },
                    indent=2,
                )
            )
            return

        if not args.allow_local_inference and not args.dry_run:
            raise PermissionError(
                "Live benchmark execution requires explicit authorization via --allow-local-inference flag."
            )

        agent_config = OllamaAgentConfig(
            model=args.model,
            endpoint=args.endpoint,
            max_turns=args.max_turns,
            timeout_seconds=args.timeout,
            allow_local_inference=args.allow_local_inference,
        )
        train_tasks = (get_task_by_id(args.train_task),) if args.train_task else None
        validation_tasks = (get_task_by_id(args.validation_task),) if args.validation_task else None
        holdout_tasks = (get_task_by_id(args.holdout_task),) if args.holdout_task else None

        all_selected_tasks = []
        if train_tasks:
            all_selected_tasks.extend(train_tasks)
        if validation_tasks:
            all_selected_tasks.extend(validation_tasks)
        if holdout_tasks:
            all_selected_tasks.extend(holdout_tasks)
        if not all_selected_tasks:
            all_selected_tasks = list(tasks_to_run)

        split_violations = validate_split_isolation(all_selected_tasks)
        if split_violations and (
            args.require_sealed_holdout
            or any(getattr(t, "split", "") == "holdout" for t in all_selected_tasks)
        ):
            raise ValueError(
                f"Benchmark split isolation violation: {'; '.join(split_violations)}"
            )

        runner = BenchmarkRunner(
            agent_config,
            tasks=tasks_to_run if not (train_tasks or validation_tasks or holdout_tasks) else None,
            train_tasks=train_tasks,
            validation_tasks=validation_tasks,
            holdout_tasks=holdout_tasks,
        )
        report = runner.run_comparison(
            conditions=conditions_to_run,
            repetitions=args.repetitions,
            require_sealed_holdout=args.require_sealed_holdout,
            use_adaptive_gate=args.adaptive_gate,
            target_reuse_n=args.target_reuse_n,
        )
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        report_dict = report.to_dict()
        output.write_text(json.dumps(report_dict, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report_dict, indent=2))
        print(f"\nBenchmark report written to: {output}")
        if args.export_evidence:
            from .evidence import export_evidence_bundle

            evidence_dir = args.export_evidence.resolve()
            export_evidence_bundle(
                report,
                output_dir=evidence_dir,
                config=agent_config,
                repo_source=Path(__file__).resolve().parents[2],
            )
            print(f"Evidence bundle exported to: {evidence_dir}")
        return

    project_root = Path(__file__).resolve().parents[2]
    config_path = args.config.resolve()
    if args.command == "optimize":
        optimization_config = load_optimization_config(config_path, project_root=project_root)
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "optimization": f"{optimization_config.researcher_mode}-offline",
                        "researcher_mode": optimization_config.researcher_mode,
                        "config_path": str(config_path),
                        "config_sha256": optimization_config.config_sha256,
                        "training_task_ids": list(optimization_config.training_task_ids),
                        "validation_task_ids": list(optimization_config.validation_task_ids),
                        "holdout_task_ids": list(optimization_config.holdout_task_ids),
                        "max_candidates": optimization_config.max_candidates,
                        "max_iterations": optimization_config.max_iterations,
                        "max_evaluations": optimization_config.max_evaluations,
                        "max_duration_seconds": optimization_config.max_duration_seconds,
                        "max_researcher_proposals_per_response": (
                            optimization_config.max_researcher_proposals_per_response
                        ),
                        "max_researcher_calls": optimization_config.max_researcher_calls,
                        "max_researcher_context_bytes": (
                            optimization_config.max_researcher_context_bytes
                        ),
                        "max_researcher_input_tokens": (
                            optimization_config.max_researcher_input_tokens
                        ),
                        "max_researcher_output_tokens": (
                            optimization_config.max_researcher_output_tokens
                        ),
                        "max_researcher_tokens_per_response": (
                            optimization_config.max_researcher_tokens_per_response
                        ),
                        "max_researcher_response_bytes": (
                            optimization_config.max_researcher_response_bytes
                        ),
                        "max_researcher_exposure_usd": (
                            str(optimization_config.max_researcher_exposure_usd)
                        ),
                        "local_compute_usd_per_hour": (
                            str(optimization_config.local_compute_usd_per_hour)
                            if optimization_config.local_compute_usd_per_hour is not None
                            else None
                        ),
                        "max_local_compute_usd": (
                            str(optimization_config.max_local_compute_usd)
                            if optimization_config.max_local_compute_usd is not None
                            else None
                        ),
                        "paid_api_requests_executed": False,
                    },
                    indent=2,
                )
            )
            return
        if (
            optimization_config.researcher_mode == "ollama"
            and not args.allow_local_inference
        ):
            parser.error(
                "local inference requires --allow-local-inference; use --dry-run for an offline preview"
            )
        report = run_optimization(
            optimization_config,
            allow_local_inference=args.allow_local_inference,
        )
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"\nReport written to: {output}")
        return

    if args.command == "researcher-smoke":
        smoke_config = load_researcher_smoke_config(
            config_path,
            project_root=project_root,
            provider=args.provider,
            model=args.model,
            endpoint=args.endpoint,
        )
        if args.dry_run:
            pricing_data = (
                {
                    "provider": smoke_config.price_card.provider,
                    "model": smoke_config.price_card.model,
                    "service_variant": smoke_config.price_card.service_variant,
                    "effective_date": smoke_config.price_card.effective_date,
                    "source_url": smoke_config.price_card.source_url,
                    "rates_usd_per_million": {
                        "uncached_input": str(
                            smoke_config.price_card.uncached_input_usd_per_million
                        ),
                        "cache_write_5m": str(
                            smoke_config.price_card.cache_write_5m_usd_per_million
                        ),
                        "cache_write_1h": str(
                            smoke_config.price_card.cache_write_1h_usd_per_million
                        ),
                        "cache_read": str(
                            smoke_config.price_card.cache_read_usd_per_million
                        ),
                        "output": str(smoke_config.price_card.output_usd_per_million),
                    },
                }
                if smoke_config.price_card is not None
                else None
            )
            print(
                json.dumps(
                    {
                        "experiment": "researcher-smoke",
                        "config_path": str(config_path),
                        "config_sha256": smoke_config.config_sha256,
                        "provider": smoke_config.provider,
                        "model": smoke_config.model,
                        "training_task_ids": list(smoke_config.training_task_ids),
                        "pricing": pricing_data,
                        "researcher_limits": {
                            "max_proposals_per_response": (
                                smoke_config.max_proposals_per_response
                            ),
                            "max_calls": smoke_config.max_calls,
                            "max_context_bytes": smoke_config.max_context_bytes,
                            "max_response_bytes": smoke_config.max_response_bytes,
                            "max_input_tokens": smoke_config.max_input_tokens,
                            "max_output_tokens": smoke_config.max_output_tokens,
                            "max_reserved_exposure_usd": (
                                str(smoke_config.max_reserved_exposure_usd)
                            ),
                        },
                        "safety_limits": {
                            "budget_usd": str(smoke_config.safety_limits.budget_usd),
                            "max_requests": smoke_config.safety_limits.max_requests,
                            "max_input_tokens": smoke_config.safety_limits.max_input_tokens,
                            "max_output_tokens": smoke_config.safety_limits.max_output_tokens,
                            "max_retries": smoke_config.safety_limits.max_retries,
                            "max_duration_seconds": (
                                smoke_config.safety_limits.max_duration_seconds
                            ),
                        },
                        "paid_api_requests_executed": False,
                    },
                    indent=2,
                )
            )
            return
        if smoke_config.provider == "anthropic" and not args.confirm_paid:
            parser.error(
                "live experiments require --confirm-paid; use --dry-run for an offline preview"
            )
        elif smoke_config.provider == "ollama" and not args.allow_local_inference:
            parser.error(
                "local inference requires --allow-local-inference; use --dry-run for an offline preview"
            )
        report = run_researcher_smoke(
            smoke_config,
            confirm_paid=args.confirm_paid,
            allow_local_inference=args.allow_local_inference,
        )
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"\nReport written to: {output}")
        if not report["passed"]:
            raise SystemExit(1)
        return

    config = load_experiment_config(config_path, project_root=project_root)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "experiment": (
                        "anthropic-smoke" if args.command == "smoke" else "standard-vs-optimized"
                    ),
                    "config_path": str(config_path),
                    "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    "model": config.agent_config.model,
                    "task_ids": list(config.task_ids),
                    "grader_version": config.grader_version,
                    "trial_count": config.trial_count,
                    "cache_condition": config.cache_condition,
                    "telemetry_enabled": config.telemetry_enabled,
                    "price_version": config.price_card.pricing_version,
                    "agent": {
                        "max_tokens": config.agent_config.max_tokens,
                        "timeout_seconds": config.agent_config.timeout_seconds,
                        "max_retries": config.agent_config.max_retries,
                        "max_turns": config.agent_config.max_turns,
                        "cache_enabled": config.agent_config.cache_enabled,
                        "cache_ttl": config.agent_config.cache_ttl,
                        "compact_tool_outputs": config.agent_config.compact_tool_outputs,
                        "system_prompt_sha256": hashlib.sha256(
                            config.agent_config.system_prompt.encode("utf-8")
                        ).hexdigest(),
                    },
                    "corpus_path": str(config.corpus_path),
                    "tasks_path": str(config.tasks_path),
                    "expected_reuse_runs": config.expected_reuse_runs,
                    "local_compute_usd_per_hour": (
                        str(config.local_compute_usd_per_hour)
                        if config.local_compute_usd_per_hour is not None
                        else None
                    ),
                    "safety_limits": (
                        {
                            "budget_usd": str(config.safety_limits.budget_usd),
                            "max_requests": config.safety_limits.max_requests,
                            "max_input_tokens": config.safety_limits.max_input_tokens,
                            "max_output_tokens": config.safety_limits.max_output_tokens,
                            "max_retries": config.safety_limits.max_retries,
                            "max_duration_seconds": (
                                config.safety_limits.max_duration_seconds
                            ),
                        }
                        if config.safety_limits is not None
                        else None
                    ),
                    "pricing": {
                        "provider": config.price_card.provider,
                        "model": config.price_card.model,
                        "service_variant": config.price_card.service_variant,
                        "effective_date": config.price_card.effective_date,
                        "source_url": config.price_card.source_url,
                        "rates_usd_per_million": {
                            "uncached_input": str(
                                config.price_card.uncached_input_usd_per_million
                            ),
                            "cache_write_5m": str(
                                config.price_card.cache_write_5m_usd_per_million
                            ),
                            "cache_write_1h": str(
                                config.price_card.cache_write_1h_usd_per_million
                            ),
                            "cache_read": str(config.price_card.cache_read_usd_per_million),
                            "output": str(config.price_card.output_usd_per_million),
                        },
                    },
                    "paid_api_requests_executed": False,
                },
                indent=2,
            )
        )
        return
    if not args.confirm_paid:
        parser.error(
            "live experiments require --confirm-paid; use --dry-run for an offline preview"
        )
    if config.safety_limits is None:
        parser.error("live runs require explicit safety_limits in the experiment config")

    budget_guard = ExperimentBudgetGuard(config.safety_limits, config.price_card)
    client = create_live_client(config.agent_config, confirm_paid=True)
    if args.command == "smoke":
        report = run_smoke(
            config,
            lambda agent_config, prices, tools: AnthropicMessagesAgent(
                agent_config,
                prices,
                tools,
                client=client,
                budget_guard=budget_guard,
            ),
            EXACT_MATCH_GRADER,
            budget_guard=budget_guard,
        )
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"\nReport written to: {output}")
        if not report["validation"]["passed"]:
            raise SystemExit(1)
        return

    report = run_experiment(
        config,
        lambda agent_config, prices, tools: AnthropicMessagesAgent(
            agent_config,
            prices,
            tools,
            client=client,
            budget_guard=budget_guard,
        ),
        EXACT_MATCH_GRADER,
        budget_guard=budget_guard,
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    print(f"\nReport written to: {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, PermissionError) as error:
        print(f"tokenpilot: {error}", file=sys.stderr)
        raise SystemExit(2) from error
