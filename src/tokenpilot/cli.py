"""TokenPilot offline starter CLI."""
import argparse
import json
from pathlib import Path
from .core import demo


def main() -> None:
    parser = argparse.ArgumentParser(prog="tokenpilot")
    parser.add_argument("command", choices=["demo"], help="Run an offline baseline vs index experiment")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(".tokenpilot") / "runs" / "demo")
    args = parser.parse_args()
    if args.command == "demo":
        result = demo(args.project.resolve(), args.output.resolve())
        print(json.dumps(result, indent=2))
        print(f"\nReports written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
