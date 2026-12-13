"""Prepare the final deterministic judge sample for currently complete retry cells."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from setup.llm_judge.pipeline import prepare_campaign, validate_campaign
from setup.llm_judge.sampling import (
    MEMORY_V2_MODEL_NAMES,
    RETRY_OBSERVATION_ARMS,
    RETRY_OBSERVATION_DESIGN,
    SAMPLE_SCHEMA,
    _append_rows,
    _rank,
    write_sample_manifest,
)

SEED = 20260915
SAMPLE_SIZE = 20
RESERVE_SIZE = 20


def prepare_partial(results_root: Path, campaign_dir: Path) -> int:
    results_root = results_root.resolve()
    campaign_dir = campaign_dir.resolve()
    if (campaign_dir / "campaign.json").exists():
        errors = validate_campaign(campaign_dir)
        if errors:
            raise ValueError("Existing partial campaign failed validation: " + "; ".join(errors))
        count = json.loads((campaign_dir / "campaign.json").read_text())["package_count"]
        print(f"Reusing existing partial campaign: {count} packages")
        return count

    catalog = defaultdict(list)
    declared_ids = defaultdict(list)
    seen_cells = set()
    for manifest_path in sorted(results_root.glob("*/manifests/bundle-*.json")):
        variant = manifest_path.relative_to(results_root).parts[0]
        manifest = json.loads(manifest_path.read_text())
        model = MEMORY_V2_MODEL_NAMES[manifest["bundle"]["model"]]
        run_root = results_root / variant / "results" / "v1" / manifest["run_id"]
        for cell in manifest["cells"]:
            task, difficulty, history = cell["task"], cell["difficulty"], cell["history_policy"]
            if (variant, history) not in RETRY_OBSERVATION_ARMS:
                raise ValueError(f"Unexpected arm: {variant}/{history}")
            key = (model, task, difficulty, variant, history)
            if key in seen_cells:
                raise ValueError(f"Duplicate cell: {key}")
            seen_cells.add(key)
            indices = cell["dataset"]["indices"]
            declared_ids[(task, difficulty)].append(set(indices))
            source = run_root / "cells" / task / difficulty / cell["condition"] / history / "results_final.json"
            if source.is_file():
                _append_rows(catalog, results_root, source, key,
                             f"manifest_{min(indices):03d}_{max(indices):03d}")
                observed = [row["dataset_index"] for row in catalog[key]]
                if len(observed) != 200 or set(observed) != set(indices):
                    raise ValueError(f"Incomplete or mismatched result cell: {source}")

    if len(seen_cells) != 64 or set(declared_ids) != {
        (task, difficulty) for task in ("bfs", "dfs") for difficulty in ("normal", "hard")
    }:
        raise ValueError(f"Expected all 64 frozen cell declarations; found {len(seen_cells)}")
    selections = {}
    chosen = {}
    for (task, difficulty), populations in sorted(declared_ids.items()):
        if any(population != populations[0] for population in populations):
            raise ValueError(f"Unpaired frozen dataset IDs: {task}/{difficulty}")
        ranked = sorted(populations[0], key=lambda value: (_rank(SEED, task, difficulty, value), value))
        primary = sorted(ranked[:SAMPLE_SIZE])
        reserve = sorted(ranked[SAMPLE_SIZE:SAMPLE_SIZE + RESERVE_SIZE])
        selections[f"{task}/{difficulty}"] = {"primary": primary, "reserve": reserve}
        chosen[(task, difficulty)] = set(primary)

    trajectories = []
    for key, rows in sorted(catalog.items()):
        model, task, difficulty, condition, history = key
        for row in rows:
            if row["dataset_index"] not in chosen[(task, difficulty)]:
                continue
            blind_id = hashlib.sha256(
                f"{SEED}\0{row['source_sha256']}\0{row['trajectory_index']}\0{row['dataset_index']}".encode()
            ).hexdigest()[:24]
            trajectories.append({"blind_id": blind_id, "model": model, "task": task,
                                 "difficulty": difficulty, "condition": condition,
                                 "history_policy": history, **row})
    trajectories.sort(key=lambda row: hashlib.sha256(f"{SEED}\0{row['blind_id']}".encode()).hexdigest())
    if len(trajectories) != 20 * len(catalog):
        raise ValueError("Partial selection did not yield 20 cases per complete cell")
    manifest = {
        "schema_version": SAMPLE_SCHEMA,
        "design": "paired_stratified_problem_id_sample",
        "experiment_design": RETRY_OBSERVATION_DESIGN,
        "seed": SEED,
        "sample_size_per_task_difficulty": SAMPLE_SIZE,
        "reserve_size_per_task_difficulty": RESERVE_SIZE,
        "population_cases_per_cell": 200,
        "population_cells": len(catalog),
        "population_trajectories": 200 * len(catalog),
        "selected_trajectories": len(trajectories),
        "results_root_hint": str(results_root),
        "selection_method": "ascending SHA-256 rank of seed, task, difficulty, and dataset_index",
        "selections": selections,
        "trajectories": trajectories,
        "partial_preparation": True,
    }
    manifest_path = campaign_dir / "sampling_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Partial manifest already exists without campaign: {manifest_path}")
    write_sample_manifest(manifest_path, manifest)
    prepare_campaign(manifest_path, results_root, campaign_dir)
    errors = validate_campaign(campaign_dir)
    if errors:
        raise ValueError("Prepared campaign failed validation: " + "; ".join(errors))
    print(f"Prepared {len(trajectories)} exact-sample judgments from {len(catalog)} complete cells")
    return len(trajectories)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("campaign_dir", type=Path)
    args = parser.parse_args()
    prepare_partial(args.results_root, args.campaign_dir)
