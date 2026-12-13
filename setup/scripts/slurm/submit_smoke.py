#!/usr/bin/env python3
"""Submit selected production-loop smoke bundles in serial one-GPU order."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--bundle-indices", type=int, nargs="+", default=list(range(16)))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    script = args.project_root / "setup/scripts/slurm/smoke_matrix.sbatch"
    if not args.project_root.joinpath("AQA-Bench").is_dir():
        parser.error("--project-root must contain AQA-Bench")
    if any(index < 0 or index > 15 for index in args.bundle_indices):
        parser.error("--bundle-indices must be in 0..15")
    previous_job: str | None = None
    job_user = os.environ.get("USER", "user7")
    for bundle_index in args.bundle_indices:
        command = ["sbatch", "--parsable", f"--job-name=slm-smoke-b{bundle_index:02d}"]
        if previous_job:
            command.append(f"--dependency=afterok:{previous_job}")
        exported = (
            f"NONE,USER={job_user},PATH=/usr/bin:/bin,"
            f"PROJECT_ROOT={args.project_root.resolve()},DATA_ROOT={args.data_root.resolve()},"
            f"BUNDLE_INDEX={bundle_index}"
        )
        if args.model_root is not None:
            exported += f",LHM_MODEL_ROOT={args.model_root.resolve()}"
        if args.python is not None:
            exported += f",LHM_PYTHON={args.python.resolve()}"
        command.extend(
            [
                f"--export={exported}",
                str(script),
            ]
        )
        print(" ".join(command))
        if args.submit:
            previous_job = subprocess.check_output(command, text=True).strip().split(";", 1)[0]
        else:
            previous_job = "DRYRUN"
    print("Dry run only." if not args.submit else f"Submitted serial smoke chain ending at {previous_job}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
