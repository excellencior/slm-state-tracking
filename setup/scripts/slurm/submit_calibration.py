#!/usr/bin/env python3
"""Submit serial Raw/retain prompt and decoding calibration jobs."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from itertools import product
from pathlib import Path


PROFILE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument(
        "--bundle-indices",
        type=int,
        nargs="+",
        required=True,
        help="Normal/retain and hard/retain bundles for one model, e.g. 0 2.",
    )
    parser.add_argument("--instances", type=int, required=True)
    parser.add_argument("--prompt-profiles", nargs="+", required=True)
    parser.add_argument("--generation-profiles", nargs="+", required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()

    bundle_set = set(args.bundle_indices)
    if len(args.bundle_indices) != 2 or len(bundle_set) != 2:
        parser.error("--bundle-indices must contain exactly two distinct bundles")
    first_bundle = min(bundle_set)
    if first_bundle not in {0, 4, 8, 12} or bundle_set != {first_bundle, first_bundle + 2}:
        parser.error(
            "--bundle-indices must be one model's normal/retain and hard/retain pair: "
            "0 2, 4 6, 8 10, or 12 14"
        )
    if args.instances <= 0:
        parser.error("--instances must be positive")
    profiles = [*args.prompt_profiles, *args.generation_profiles]
    if any(not PROFILE_RE.fullmatch(profile) for profile in profiles):
        parser.error("profile IDs may contain only letters, digits, dot, underscore, and hyphen")
    if not args.project_root.joinpath("AQA-Bench").is_dir():
        parser.error("--project-root must contain AQA-Bench")
    script = args.project_root / "setup/scripts/slurm/calibration_matrix.sbatch"
    if not script.is_file():
        parser.error(f"Slurm script not found: {script}")

    job_user = os.environ.get("USER", "user7")
    previous_job: str | None = None
    for bundle_index, prompt_profile, generation_profile in product(
        args.bundle_indices, args.prompt_profiles, args.generation_profiles
    ):
        command = [
            "sbatch",
            "--parsable",
            f"--job-name=slm-cal-b{bundle_index:02d}-{prompt_profile}-{generation_profile}",
        ]
        if previous_job:
            command.append(f"--dependency=afterok:{previous_job}")
        exported = (
            f"NONE,USER={job_user},PATH=/usr/bin:/bin,"
            f"PROJECT_ROOT={args.project_root.resolve()},DATA_ROOT={args.data_root.resolve()},"
            f"BUNDLE_INDEX={bundle_index},CALIBRATION_INSTANCES={args.instances},"
            f"PROMPT_PROFILE={prompt_profile},GENERATION_PROFILE={generation_profile}"
        )
        if args.model_root is not None:
            exported += f",LHM_MODEL_ROOT={args.model_root.resolve()}"
        if args.python is not None:
            exported += f",LHM_PYTHON={args.python.resolve()}"
        command.extend([f"--export={exported}", str(script)])
        print(" ".join(command))
        if args.submit:
            previous_job = subprocess.check_output(command, text=True).strip().split(";", 1)[0]
        else:
            previous_job = "DRYRUN"

    if args.submit:
        print(f"Submitted serial calibration chain ending at job {previous_job}.")
    else:
        print("Dry run only. Review the commands, then rerun with --submit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
