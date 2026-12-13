#!/usr/bin/env python3
"""Project storage consumption conservatively before a full scheduled campaign."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())


def completed_trajectory_count(run_dir: Path) -> int:
    total = 0
    for path in run_dir.glob("**/results_final.json"):
        try:
            total += len(json.loads(path.read_text(encoding="utf-8")).get("single_results", []))
        except (OSError, json.JSONDecodeError):
            continue
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--expected-trajectories", type=int, required=True)
    parser.add_argument("--limit-gb", type=float, default=80.0)
    parser.add_argument(
        "--cache-root",
        type=Path,
        action="append",
        default=[],
        help="Model/cache directories whose actual bytes must be included.",
    )
    args = parser.parse_args()

    if args.expected_trajectories <= 0 or args.limit_gb <= 0:
        parser.error("expected trajectories and limit must be positive")
    sample_count = completed_trajectory_count(args.sample_run_dir)
    if sample_count < 100:
        parser.error(
            f"Need at least 100 completed representative trajectories, found {sample_count}"
        )
    sample_bytes = directory_bytes(args.sample_run_dir)
    bytes_per_trajectory = sample_bytes / sample_count
    projected_trace_bytes = int(bytes_per_trajectory * args.expected_trajectories)
    data_root = args.data_root.resolve()
    existing_data_bytes = directory_bytes(data_root)
    cache_bytes = sum(directory_bytes(path) for path in args.cache_root)
    external_cache_bytes = sum(
        directory_bytes(path)
        for path in args.cache_root
        if not path.resolve().is_relative_to(data_root)
    )
    # Caches under DATA_ROOT already contribute to existing_data_bytes. Count
    # only external cache roots a second time, otherwise this gate is falsely
    # pessimistic by an entire model cache.
    projected_total = existing_data_bytes + projected_trace_bytes + external_cache_bytes
    limit_bytes = int(args.limit_gb * 1024**3)
    filesystem = shutil.disk_usage(args.data_root)
    report = {
        "sample_run_dir": str(args.sample_run_dir),
        "sample_trajectories": sample_count,
        "sample_bytes": sample_bytes,
        "bytes_per_trajectory": bytes_per_trajectory,
        "expected_trajectories": args.expected_trajectories,
        "projected_trace_bytes": projected_trace_bytes,
        "cache_bytes": cache_bytes,
        "external_cache_bytes": external_cache_bytes,
        "existing_data_bytes": existing_data_bytes,
        "projected_total_bytes": projected_total,
        "limit_bytes": limit_bytes,
        "filesystem_free_bytes": filesystem.free,
        "passes_80gb_gate": projected_total <= limit_bytes,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passes_80gb_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
