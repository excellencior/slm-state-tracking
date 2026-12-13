#!/usr/bin/env python3
"""
AQA-Bench Experiment Runner.

Run evaluations using the composable config framework.

Usage:
    # Run specific tasks
    python main.py --model qwen35_4b --tasks bfs dfs --difficulty normal --thinking -n 300

    # Run with resume after crash
    python main.py --model qwen35_4b --tasks bfs --difficulty hard --thinking -n 300 --resume

    # Run all tasks at both difficulties
    python main.py --model qwen35_4b --all --thinking -n 300

    # Print vLLM serve command for a model
    python main.py --model qwen35_4b --print-server-command

    # List available models
    python main.py --list-models
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="AQA-Bench Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Model selection ──────────────────────────────────────────
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model config name (e.g., qwen35_4b, gemma4_e4b)",
    )

    # ── Task selection ───────────────────────────────────────────
    parser.add_argument(
        "--tasks", nargs="+", default=None,
        choices=["bfs", "dfs", "binary_search"],
        help="Tasks to evaluate",
    )
    parser.add_argument(
        "--difficulty", nargs="+", default=["normal"],
        choices=["normal", "hard"],
        help="Difficulty level(s) (default: normal)",
    )
    parser.add_argument(
        "--thinking", action="store_true", default=False,
        help="Enable thinking mode",
    )
    parser.add_argument(
        "--all", action="store_true", default=False,
        help="Run all tasks at both difficulties",
    )
    parser.add_argument(
        "--condition", type=str, default="raw",
        choices=["raw", "recency_repeat", "registry", "vi"],
        help="State injection condition (default: raw = no injection)",
    )
    parser.add_argument(
        "--history-policy", type=str, default="retain",
        choices=["retain", "clear_injection"],
        help="Whether injected state remains in the future transcript",
    )

    # ── Evaluation parameters ────────────────────────────────────
    parser.add_argument(
        "-n", "--num_instances", type=int, default=300,
        help="Number of instances per task (default: 300)",
    )
    parser.add_argument(
        "--resume", action="store_true", default=False,
        help="Resume from last checkpoint and skip completed tasks",
    )
    parser.add_argument(
        "--save_period", type=int, default=1,
        help="Save checkpoint every N instances (default: 1)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory (default: results/<model>_<timestamp>)",
    )

    # ── Server / utility ─────────────────────────────────────────
    parser.add_argument(
        "--api_base", type=str, default="http://localhost:8000/v1",
        help="vLLM server API base URL (default: http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--print-server-command", action="store_true", default=False,
        help="Print the vLLM serve command for the model and exit",
    )
    parser.add_argument(
        "--list-models", action="store_true", default=False,
        help="List available model configs and exit",
    )

    args = parser.parse_args()

    # ── Utility commands ─────────────────────────────────────────

    if args.list_models:
        from experiment.models import MODELS
        print("Available models:")
        for name, cls in MODELS.items():
            cfg = cls()
            print(f"  {name:<15} → {cfg.model_id}")
        return

    if args.model is None:
        parser.error("--model is required (use --list-models to see options)")

    if args.print_server_command:
        from experiment.server import get_server_config
        server = get_server_config(args.model)
        print(server.serve_command())
        return

    # ── Build experiment ─────────────────────────────────────────

    from experiment.models import get_model_config
    from experiment.runner import Experiment

    model_config = get_model_config(args.model)
    model_config.api_base = args.api_base

    # When running in Docker, MODEL_PATH env var tells us the vLLM-served model name
    import os
    model_path = os.environ.get("MODEL_PATH")
    if model_path:
        model_config.model_id = f"/models/{model_path}"

    exp = Experiment(
        model=model_config,
        num_instances=args.num_instances,
    )

    # Register tasks
    if args.all:
        exp.add_all_tasks(thinking=args.thinking, condition=args.condition)
    elif args.tasks:
        for diff in args.difficulty:
            for task in args.tasks:
                exp.add_task(task, difficulty=diff, thinking=args.thinking,
                             condition=args.condition,
                             history_policy=args.history_policy)
    else:
        parser.error("Specify --tasks or --all")

    # Execute
    exp.run(
        resume=args.resume,
        save_period=args.save_period,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
