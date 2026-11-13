"""TokenPilot CLI for offline demos and explicitly authorized experiments."""
import argparse
import json
import sys
from pathlib import Path

from .anthropic_agent import (
    AnthropicMessagesAgent,
    create_live_client,
)
from .core import demo
from .experiment import load_experiment_config, run_experiment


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

    args = parser.parse_args(argv)
    if args.command == "demo":
        result = demo(args.project.resolve(), args.output.resolve())
        print(json.dumps(result, indent=2))
        print(f"\nReports written to: {args.output.resolve()}")
        return

    project_root = Path(__file__).resolve().parents[2]
    config_path = args.config.resolve()
    config = load_experiment_config(config_path, project_root=project_root)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "experiment": "standard-vs-optimized",
                    "model": config.agent_config.model,
                    "task_ids": list(config.task_ids),
                    "grader_version": config.grader_version,
                    "cache_condition": config.cache_condition,
                    "price_version": config.price_card.pricing_version,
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

    client = create_live_client(config.agent_config, confirm_paid=True)
    report = run_experiment(
        config,
        lambda agent_config, prices, tools: AnthropicMessagesAgent(
            agent_config, prices, tools, client=client
        ),
        lambda answer, expected: answer.strip().casefold() == expected.strip().casefold(),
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
