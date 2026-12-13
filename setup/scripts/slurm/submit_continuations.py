#!/usr/bin/env python3
"""Submit a single-GPU, dependency-chained continuation campaign from a login node.

This utility only submits jobs when ``--submit`` is supplied. It never runs
GPU work itself. Chaining is globally serial because the confirmed hardware is
one 96 GB GPU, not two schedulable GPU lanes.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def sbatch(command: list[str], submit: bool) -> str:
    printable = " ".join(command)
    print(printable)
    if not submit:
        return "DRYRUN"
    output = subprocess.check_output(command, text=True).strip()
    # --parsable may append a cluster name after a semicolon.
    return output.split(";", 1)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--prompt-profile")
    parser.add_argument("--generation-profile")
    parser.add_argument(
        "--segments-per-bundle",
        type=int,
        required=True,
        help="Measured continuation count; do not guess or reserve speculative jobs.",
    )
    parser.add_argument(
        "--segment-instances",
        type=int,
        required=True,
        help="Measured safe completed-instance budget per 23:30 segment.",
    )
    parser.add_argument("--bundle-indices", type=int, nargs="+", default=list(range(16)))
    parser.add_argument(
        "--script",
        type=Path,
        help="Override the production run_bundle.sbatch (used by continuation dry run).",
    )
    parser.add_argument(
        "--smoke-instances",
        type=int,
        help="Use a separate small smoke manifest for a continuation dry run.",
    )
    parser.add_argument("--selection-start", type=int, default=0)
    parser.add_argument("--selection-instances", type=int)
    parser.add_argument("--submit", action="store_true", help="Actually invoke sbatch.")
    args = parser.parse_args()

    if args.segments_per_bundle <= 0 or args.segment_instances <= 0:
        parser.error("segment counts must be positive")
    if args.smoke_instances is not None and args.smoke_instances <= 0:
        parser.error("--smoke-instances must be positive")
    if args.selection_start < 0:
        parser.error("--selection-start must be non-negative")
    if args.selection_instances is not None and args.selection_instances <= 0:
        parser.error("--selection-instances must be positive")
    if args.smoke_instances is not None and args.selection_instances is not None:
        parser.error("--smoke-instances and --selection-instances are mutually exclusive")
    if not args.project_root.joinpath("AQA-Bench").is_dir():
        parser.error("--project-root must contain AQA-Bench")
    if any(index < 0 or index > 15 for index in args.bundle_indices):
        parser.error("bundle indices must be in 0..15")

    script = args.script or (args.project_root / "setup/scripts/slurm/run_bundle.sbatch")
    if not script.is_file():
        parser.error(f"Slurm script not found: {script}")
    previous_job: str | None = None
    job_user = os.environ.get("USER", "user7")
    for round_index in range(args.segments_per_bundle):
        for bundle_index in args.bundle_indices:
            require_resume = int(round_index > 0)
            command = ["sbatch", "--parsable", f"--job-name=slm-b{bundle_index:02d}-s{round_index:03d}"]
            if previous_job is not None:
                # A failed runner stops the chain. A clean segment and a clean
                # completion both exit zero; later no-op jobs exit immediately.
                command.append(f"--dependency=afterok:{previous_job}")
            exported = (
                f"NONE,USER={job_user},PATH=/usr/bin:/bin,"
                f"PROJECT_ROOT={args.project_root.resolve()},"
                f"DATA_ROOT={args.data_root.resolve()},"
                f"BUNDLE_INDEX={bundle_index},"
                f"SEGMENT_INSTANCES={args.segment_instances},"
                f"REQUIRE_RESUME_MARKER={require_resume}"
            )
            if args.smoke_instances is not None:
                exported += f",SMOKE_INSTANCES={args.smoke_instances}"
            if args.selection_start:
                exported += f",SELECTION_START={args.selection_start}"
            if args.selection_instances is not None:
                exported += f",SELECTION_INSTANCES={args.selection_instances}"
            if args.model_root is not None:
                exported += f",LHM_MODEL_ROOT={args.model_root.resolve()}"
            if args.python is not None:
                exported += f",LHM_PYTHON={args.python.resolve()}"
            if args.prompt_profile is not None:
                exported += f",PROMPT_PROFILE={args.prompt_profile}"
            if args.generation_profile is not None:
                exported += f",GENERATION_PROFILE={args.generation_profile}"
            command.extend([f"--export={exported}", str(script)])
            previous_job = sbatch(command, args.submit)

    if args.submit:
        print(f"Submitted globally serial chain ending at job {previous_job}.")
    else:
        print("Dry run only. Review the command order, then rerun with --submit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
