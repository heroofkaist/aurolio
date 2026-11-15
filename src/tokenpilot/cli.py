"""TokenPilot CLI for offline demos and explicitly authorized experiments."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from .anthropic_agent import (
    AnthropicMessagesAgent,
    create_live_client,
)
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tokenpilot")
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
        "--export-evidence",
        type=Path,
        default=None,
        help="Export a verifiable evidence bundle to directory (manifest, runs, summary, methodology, checksums)",
    )
    benchmark_parser.add_argument("--dry-run", action="store_true")
    benchmark_parser.add_argument(
        "--output",
        type=Path,
        default=Path(".tokenpilot") / "runs" / "benchmark.json",
    )

    verify_parser = commands.add_parser(
        "verify-evidence",
        help="Independently verify TokenPilot evidence bundle mathematical, file, and privacy integrity",
    )
    verify_parser.add_argument("bundle", type=Path, help="Directory path to evidence bundle")
    verify_parser.add_argument(
        "--json", action="store_true", help="Output verification result as JSON"
    )

    args = parser.parse_args(argv)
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

    if args.command == "demo":
        result = demo(args.project.resolve(), args.output.resolve())
        print(json.dumps(result, indent=2))
        print(f"\nReports written to: {args.output.resolve()}")
        return

    if args.command == "benchmark":
        from .benchmark.runner import BenchmarkRunner
        from .benchmark.tasks import BENCHMARK_TASKS, get_task_by_id
        from .ollama_agent import OllamaAgentConfig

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
