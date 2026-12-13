"""Simple command-line interface for the complete LLM-Judge workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from setup.llm_judge.agy_runner import DEFAULT_MODEL, finalize_existing, run_test
from setup.llm_judge.extract import extract_campaign
from setup.llm_judge.pipeline import (
    campaign_status,
    prepare_campaign,
    run_campaign,
    validate_campaign,
)
from setup.llm_judge.sampling import (
    COMBINED_FOLLOWUP_DESIGN,
    LEGACY_DESIGN,
    RETRY_OBSERVATION_DESIGN,
    MEMORY_V2_DESIGN,
    MEMORY_HISTORY_NEUTRAL_DESIGN,
    build_sample_manifest,
    write_sample_manifest,
)
from setup.llm_judge.repeat_selection import DEFAULT_REPEAT_SEED


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "long_horizon_results/by_cell"
DEFAULT_CAMPAIGNS = PROJECT_ROOT / "long_horizon_results/llm_judge/campaigns"


def _campaign_name(seed: int, sample_size: int, design: str) -> str:
    prefix = {
        RETRY_OBSERVATION_DESIGN: "retry_observation_",
        MEMORY_V2_DESIGN: "memory_v2_",
        MEMORY_HISTORY_NEUTRAL_DESIGN: "memory_history_neutral_",
        COMBINED_FOLLOWUP_DESIGN: "combined_followup_",
    }.get(design, "")
    return f"{prefix}paired_seed_{seed}_n{sample_size}"


def sample(args: argparse.Namespace) -> int:
    manifest = build_sample_manifest(
        args.results_root,
        seed=args.seed,
        sample_size=args.sample_size,
        reserve_size=args.reserve_size,
        design=args.design,
    )
    campaign_dir = args.campaign_dir or DEFAULT_CAMPAIGNS / _campaign_name(
        args.seed, args.sample_size, args.design
    )
    output = campaign_dir / "sampling_manifest.json"
    if output.exists() and not args.force:
        raise FileExistsError(f"Refusing to replace existing sample manifest: {output}")
    write_sample_manifest(output, manifest)
    print(json.dumps({"manifest": str(output), "selected": manifest["selected_trajectories"]}, indent=2))
    return 0


def prepare(args: argparse.Namespace) -> int:
    campaign_dir = args.campaign_dir or args.manifest.parent
    result = prepare_campaign(args.manifest, args.results_root, campaign_dir)
    print(json.dumps(result, indent=2))
    return 0


def status(args: argparse.Namespace) -> int:
    print(json.dumps(campaign_status(args.campaign_dir), indent=2))
    return 0


def validate(args: argparse.Namespace) -> int:
    errors = validate_campaign(args.campaign_dir)
    if errors:
        print("\n".join(errors))
        return 1
    print("LLM-Judge campaign passed package, blinding, hash, and judgment validation.")
    return 0


def run(args: argparse.Namespace) -> int:
    result = run_campaign(
        args.campaign_dir,
        model=args.model,
        agy=args.agy,
        timeout=args.timeout,
        effort=args.effort,
        limit=args.limit,
        repeat_pass=args.repeat_pass,
        repeat_fraction=args.repeat_fraction,
        repeat_seed=args.repeat_seed,
        timeout_retries=args.timeout_retries,
        retry_delay=args.retry_delay,
        workers=args.workers,
        cell_filters={
            "model": args.source_model,
            "task": args.task,
            "difficulty": args.difficulty,
            "condition": args.condition,
            "history_policy": args.history_policy,
        },
    )
    print(json.dumps(result, indent=2))
    if result["state"] in {"quota_exhausted", "transient_unavailable"}:
        return 75
    return 1 if result["state"] == "stopped_on_error" else 0


def extract(args: argparse.Namespace) -> int:
    output_dir = args.output_dir or (
        args.campaign_dir.parent.parent / "analysis" / args.campaign_dir.name
    )
    result = extract_campaign(args.campaign_dir, output_dir)
    print(json.dumps(result, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="./setup/judge", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    sampling = commands.add_parser("sample", help="Create a deterministic paired sample")
    sampling.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    sampling.add_argument("--seed", type=int, default=20260915)
    sampling.add_argument("--sample-size", type=int, default=20)
    sampling.add_argument("--reserve-size", type=int, default=20)
    sampling.add_argument(
        "--design",
        choices=(LEGACY_DESIGN, COMBINED_FOLLOWUP_DESIGN, MEMORY_V2_DESIGN,
                 MEMORY_HISTORY_NEUTRAL_DESIGN, RETRY_OBSERVATION_DESIGN),
        default=LEGACY_DESIGN,
    )
    sampling.add_argument("--campaign-dir", type=Path)
    sampling.add_argument("--force", action="store_true")
    sampling.set_defaults(func=sample)

    preparation = commands.add_parser("prepare", help="Build blinded judge packages")
    preparation.add_argument("manifest", type=Path)
    preparation.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    preparation.add_argument("--campaign-dir", type=Path)
    preparation.set_defaults(func=prepare)

    campaign_status_parser = commands.add_parser("status", help="Report campaign progress")
    campaign_status_parser.add_argument("campaign_dir", type=Path)
    campaign_status_parser.set_defaults(func=status)

    validation = commands.add_parser("validate", help="Audit packages and available judgments")
    validation.add_argument("campaign_dir", type=Path)
    validation.set_defaults(func=validate)

    execution = commands.add_parser("run", help="Run a resumable AGY judge campaign")
    execution.add_argument("campaign_dir", type=Path)
    execution.add_argument("--model", default=DEFAULT_MODEL)
    execution.add_argument("--agy", default="agy")
    execution.add_argument("--timeout", default="15m")
    execution.add_argument("--workers", type=int, default=1, help="Concurrent AGY calls")
    execution.add_argument(
        "--timeout-retries",
        type=int,
        default=3,
        help="Automatically retry each AGY hard timeout this many times",
    )
    execution.add_argument(
        "--retry-delay",
        type=float,
        default=5.0,
        help="Seconds to wait before retrying an AGY hard timeout",
    )
    execution.add_argument("--effort", choices=("low", "medium", "high"), default=None)
    execution.add_argument("--limit", type=int, help="Maximum new calls in this invocation")
    execution.add_argument("--repeat-pass", action="store_true", help="Run deterministic reliability repeats as attempt 2")
    execution.add_argument("--repeat-fraction", type=float, default=0.10)
    execution.add_argument("--repeat-seed", type=int, default=DEFAULT_REPEAT_SEED)
    execution.add_argument("--source-model", choices=("qwen3-1.7b", "qwen3.5-2b", "qwen3.5-4b", "gemma-4-e4b-it"))
    execution.add_argument("--task", choices=("bfs", "dfs"))
    execution.add_argument("--difficulty", choices=("normal", "hard"))
    execution.add_argument("--condition")
    execution.add_argument("--history-policy")
    execution.set_defaults(func=run)

    extraction = commands.add_parser(
        "extract", help="Audit and extract completed judgments into analysis tables"
    )
    extraction.add_argument("campaign_dir", type=Path)
    extraction.add_argument("--output-dir", type=Path)
    extraction.set_defaults(func=extract)

    test = commands.add_parser("test", help="Run or prepare one trajectory through AGY")
    test.add_argument("results", type=Path)
    test.add_argument("--trajectory-index", type=int, default=0)
    test.add_argument("--output-dir", type=Path)
    test.add_argument("--model", default=DEFAULT_MODEL)
    test.add_argument("--effort", choices=("low", "medium", "high"), default=None)
    test.add_argument("--agy", default="agy")
    test.add_argument("--timeout", default="15m")
    test.add_argument("--prepare-only", action="store_true")
    test.set_defaults(func=run_test)

    finalize = commands.add_parser("finalize", help="Extract a judgment from an existing AGY stream")
    finalize.add_argument("output_dir", type=Path)
    finalize.set_defaults(func=finalize_existing)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
