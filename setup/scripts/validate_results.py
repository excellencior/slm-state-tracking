#!/usr/bin/env python3
"""Validate completed cells, graph IDs, and objective metrics."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from setup.manifest import atomic_write_json, load_json


REQUIRED_OBJECTIVE_FIELDS = {
    "completed",
    "completion",
    "valid_moves",
    "valid_move_rate",
    "traversal_correctness",
    "failure_type",
    "rounds",
    "error_streaks",
    "recoveries_after_error",
    "recovery_rate",
    "attempts",
}


def _cell_path(run_dir: Path, manifest: dict[str, Any], cell: dict[str, Any]) -> Path:
    return (
        run_dir
        / "cells"
        / cell["task"]
        / cell["difficulty"]
        / cell["condition"]
        / cell["history_policy"]
        / "results_final.json"
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def validate_run(run_dir: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    manifest_path = run_dir / "manifest.resolved.json"
    if not manifest_path.is_file():
        return {}, [f"Missing manifest: {manifest_path}"]
    manifest = load_json(manifest_path)
    expected_paths = {_cell_path(run_dir, manifest, cell) for cell in manifest["cells"]}
    actual_paths = set(run_dir.glob("**/results_final.json"))
    missing = expected_paths - actual_paths
    extra = actual_paths - expected_paths
    errors.extend(f"Missing result: {path}" for path in sorted(missing))
    errors.extend(f"Unexpected result: {path}" for path in sorted(extra))

    summaries: list[dict[str, Any]] = []
    for cell in manifest["cells"]:
        path = _cell_path(run_dir, manifest, cell)
        if not path.is_file():
            continue
        result = load_json(path)
        trajectories = result.get("single_results")
        if not isinstance(trajectories, list):
            errors.append(f"{path}: single_results must be a list")
            continue
        expected_indices = cell["dataset"]["indices"]
        actual_indices = [record.get("env", {}).get("dataset_index") for record in trajectories]
        if len(trajectories) != len(expected_indices):
            errors.append(
                f"{path}: expected {len(expected_indices)} trajectories, found {len(trajectories)}"
            )
        if actual_indices != expected_indices:
            errors.append(f"{path}: dataset indices do not match the resolved manifest")

        objectives = []
        for index, record in enumerate(trajectories):
            objective = record.get("objective")
            if not isinstance(objective, dict):
                errors.append(f"{path}: trajectory {index} has no objective record")
                continue
            absent = REQUIRED_OBJECTIVE_FIELDS - set(objective)
            if absent:
                errors.append(f"{path}: trajectory {index} missing objective fields {sorted(absent)}")
            objectives.append(objective)
        failure_counts = Counter(item.get("failure_type") for item in objectives)
        summaries.append(
            {
                "task": cell["task"],
                "difficulty": cell["difficulty"],
                "condition": cell["condition"],
                "history_policy": cell["history_policy"],
                "trajectories": len(trajectories),
                "completion_rate": _mean([float(item.get("completion", 0)) for item in objectives]),
                "valid_move_rate": _mean(
                    [float(item.get("valid_move_rate", 0)) for item in objectives]
                ),
                "traversal_correctness": _mean(
                    [float(item.get("traversal_correctness", 0)) for item in objectives]
                ),
                "mean_rounds": _mean([float(item.get("rounds", 0)) for item in objectives]),
                "recovery_rate": _mean(
                    [float(item.get("recovery_rate", 0)) for item in objectives]
                ),
                "failure_counts": dict(sorted(failure_counts.items(), key=lambda item: str(item[0]))),
            }
        )
    report = {
        "run_dir": str(run_dir),
        "run_id": manifest.get("run_id"),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "cells": summaries,
    }
    return report, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reports = []
    errors: list[str] = []
    for run_dir in args.run_dir:
        report, run_errors = validate_run(run_dir.resolve())
        reports.append(report)
        errors.extend(run_errors)

    payload = {
        "status": "FAIL" if errors else "PASS",
        "runs": reports,
        "errors": errors,
    }
    if args.output:
        atomic_write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
