"""Deterministic paired sampling over supported experiment result trees."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from setup.manifest import atomic_write_json


EXPECTED_MODELS = {
    "qwen3-1.7b",
    "qwen3.5-2b",
    "qwen3.5-4b",
    "gemma-4-e4b-it",
}
EXPECTED_TASKS = {"bfs", "dfs"}
EXPECTED_DIFFICULTIES = {"normal", "hard"}
EXPECTED_CONDITIONS = {
    "raw",
    "prose_state_reminder_psr",
    "structured_state_reminder_ssr",
    "state_report_verification_and_correction_srvc",
}
EXPECTED_HISTORIES = {"retain", "clear_injection"}
MEMORY_V2_DESIGN = "memory_responsibility_v2"
MEMORY_HISTORY_NEUTRAL_DESIGN = "memory_history_neutral_v3"
RETRY_OBSERVATION_DESIGN = "retry_observation_v1"
RETRY_OBSERVATION_ARMS = {
    ("raw_anchor", "retain"), ("raw_anchor", "no_history"),
    ("oracle_anchor", "retain"), ("oracle_anchor", "no_history"),
}
COMBINED_FOLLOWUP_DESIGN = "combined_followup_h100"
LEGACY_DESIGN = "state_support_v1"
MEMORY_V2_ARMS = {
    ("raw_anchor", "retain"),
    ("raw_anchor", "no_history"),
    ("oracle_anchor", "retain"),
    ("oracle_anchor", "no_history"),
    ("free_history", "retain"),
    ("free_memory_only", "memory_only"),
    ("fixed_history", "retain"),
    ("fixed_memory_only", "memory_only"),
}
MEMORY_HISTORY_NEUTRAL_ARMS = {
    ("free_history", "retain"),
    ("free_memory_only", "memory_only"),
    ("fixed_history", "retain"),
    ("fixed_memory_only", "memory_only"),
}
MEMORY_V2_MODEL_NAMES = {
    "qwen3_17b": "qwen3-1.7b",
    "qwen35_2b": "qwen3.5-2b",
    "qwen35_4b": "qwen3.5-4b",
    "gemma4_e4b": "gemma-4-e4b-it",
}
COMBINED_FOLLOWUP_ARMS = {
    ("raw", "retain"),
    ("raw", "clear_injection"),
    ("recency_repeat", "retain"),
    ("recency_repeat", "clear_injection"),
    ("registry", "retain"),
    ("registry", "clear_injection"),
    ("vi", "retain"),
    ("vi", "clear_injection"),
    ("model_memory_injection", "retain"),
    ("model_memory_only", "memory_only"),
}
SAMPLE_SCHEMA = "llm_judge_paired_sample"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rank(seed: int, task: str, difficulty: str, dataset_index: int) -> str:
    value = f"{seed}\0{task}\0{difficulty}\0{dataset_index}".encode()
    return hashlib.sha256(value).hexdigest()


def _parse_result_path(results_root: Path, path: Path) -> tuple[str, ...]:
    parts = path.relative_to(results_root).parts
    if len(parts) != 7 or parts[-1] != "results_final.json":
        raise ValueError(f"Unexpected by-cell result path: {path}")
    return parts[:6]


def _append_rows(
    catalog: dict[tuple[str, ...], list[dict[str, Any]]],
    results_root: Path,
    path: Path,
    cell: tuple[str, ...],
    case_selection: str,
) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("single_results")
    if not isinstance(rows, list):
        raise ValueError(f"Missing single_results list: {path}")
    source_hash = sha256_file(path)
    for index, row in enumerate(rows):
        dataset_index = row.get("env", {}).get("dataset_index")
        if not isinstance(dataset_index, int):
            raise ValueError(f"Missing integer dataset_index at {path}:{index}")
        catalog[cell].append(
            {
                "dataset_index": dataset_index,
                "trajectory_index": index,
                "source": path.relative_to(results_root).as_posix(),
                "source_sha256": source_hash,
                "case_selection": case_selection,
            }
        )


def catalog_results(results_root: Path) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    """Read every cell shard and index trajectories by dataset ID."""
    results_root = results_root.resolve()
    catalog: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(results_root.glob("*/*/*/*/*/*/results_final.json")):
        model, task, difficulty, condition, history, case_selection = _parse_result_path(
            results_root, path
        )
        cell = (model, task, difficulty, condition, history)
        _append_rows(catalog, results_root, path, cell, case_selection)
    return dict(catalog)


def catalog_memory_v2_results(
    results_root: Path,
    *,
    arms: set[tuple[str, str]] = MEMORY_V2_ARMS,
) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    """Index model-memory H100 campaigns through their resolved manifests."""
    results_root = results_root.resolve()
    catalog: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    manifests = sorted(results_root.glob("*/manifests/bundle-*.json"))
    if not manifests:
        raise ValueError(f"No memory-v2 bundle manifests found under {results_root}")
    for manifest_path in manifests:
        variant = manifest_path.relative_to(results_root).parts[0]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_model = manifest.get("bundle", {}).get("model")
        try:
            model = MEMORY_V2_MODEL_NAMES[raw_model]
        except KeyError as error:
            raise ValueError(f"Unknown memory-v2 model {raw_model!r}: {manifest_path}") from error
        run_root = results_root / variant / "results" / "v1" / manifest["run_id"]
        for declared in manifest.get("cells", []):
            task = declared["task"]
            difficulty = declared["difficulty"]
            history = declared["history_policy"]
            arm = (variant, history)
            if arm not in arms:
                raise ValueError(f"Unexpected memory-v2 arm {arm}: {manifest_path}")
            path = (
                run_root
                / "cells"
                / task
                / difficulty
                / declared["condition"]
                / history
                / "results_final.json"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
            indices = declared.get("dataset", {}).get("indices", [])
            case_selection = f"manifest_{min(indices):03d}_{max(indices):03d}"
            _append_rows(
                catalog,
                results_root,
                path,
                (model, task, difficulty, variant, history),
                case_selection,
            )
    return dict(catalog)


def catalog_combined_followup_results(
    results_root: Path,
) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    """Index the completed 32k symmetric-state and model-memory campaign."""
    results_root = results_root.resolve()
    catalog: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    manifests = sorted(results_root.glob("*/manifests/bundle-*.json"))
    if not manifests:
        raise ValueError(f"No combined-followup bundle manifests found under {results_root}")
    for manifest_path in manifests:
        variant = manifest_path.relative_to(results_root).parts[0]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_model = manifest.get("bundle", {}).get("model")
        try:
            model = MEMORY_V2_MODEL_NAMES[raw_model]
        except KeyError as error:
            raise ValueError(f"Unknown follow-up model {raw_model!r}: {manifest_path}") from error
        run_root = results_root / variant / "results" / "v1" / manifest["run_id"]
        for declared in manifest.get("cells", []):
            task = declared["task"]
            difficulty = declared["difficulty"]
            history = declared["history_policy"]
            source_condition = declared["condition"]
            condition = {
                "memory_injection": "model_memory_injection",
                "memory_only": "model_memory_only",
            }.get(variant, source_condition)
            arm = (condition, history)
            if arm not in COMBINED_FOLLOWUP_ARMS:
                raise ValueError(f"Unexpected combined-followup arm {arm}: {manifest_path}")
            path = (
                run_root / "cells" / task / difficulty / source_condition / history
                / "results_final.json"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
            indices = declared.get("dataset", {}).get("indices", [])
            case_selection = f"manifest_{min(indices):03d}_{max(indices):03d}"
            _append_rows(
                catalog,
                results_root,
                path,
                (model, task, difficulty, condition, history),
                case_selection,
            )
    return dict(catalog)


def validate_catalog(
    catalog: dict[tuple[str, ...], list[dict[str, Any]]], *, design: str = LEGACY_DESIGN
) -> dict[str, list[int]]:
    if design == MEMORY_V2_DESIGN:
        arms = MEMORY_V2_ARMS
    elif design == MEMORY_HISTORY_NEUTRAL_DESIGN:
        arms = MEMORY_HISTORY_NEUTRAL_ARMS
    elif design == RETRY_OBSERVATION_DESIGN:
        arms = RETRY_OBSERVATION_ARMS
    elif design == COMBINED_FOLLOWUP_DESIGN:
        arms = COMBINED_FOLLOWUP_ARMS
    else:
        arms = {
            (condition, history)
            for condition in EXPECTED_CONDITIONS
            for history in EXPECTED_HISTORIES
        }
    expected_cells = {
        (model, task, difficulty, condition, history)
        for model in EXPECTED_MODELS
        for task in EXPECTED_TASKS
        for difficulty in EXPECTED_DIFFICULTIES
        for condition, history in arms
    }
    actual_cells = set(catalog)
    if actual_cells != expected_cells:
        missing = sorted(expected_cells - actual_cells)
        extra = sorted(actual_cells - expected_cells)
        raise ValueError(f"Cell inventory mismatch; missing={missing}, extra={extra}")

    ids_by_stratum: dict[str, list[int]] = {}
    for task in sorted(EXPECTED_TASKS):
        for difficulty in sorted(EXPECTED_DIFFICULTIES):
            cell_sets = []
            for cell, rows in catalog.items():
                if cell[1:3] != (task, difficulty):
                    continue
                ids = [row["dataset_index"] for row in rows]
                if len(ids) != 200 or len(set(ids)) != 200:
                    raise ValueError(f"Expected 200 unique cases in {cell}, found {len(set(ids))}")
                cell_sets.append(set(ids))
            common = set.intersection(*cell_sets)
            union = set.union(*cell_sets)
            if len(common) != 200 or common != union:
                raise ValueError(
                    f"Cases are not fully paired for {task}/{difficulty}: "
                    f"common={len(common)}, union={len(union)}"
                )
            ids_by_stratum[f"{task}/{difficulty}"] = sorted(common)
    return ids_by_stratum


def build_sample_manifest(
    results_root: Path,
    *,
    seed: int,
    sample_size: int,
    reserve_size: int = 0,
    design: str = LEGACY_DESIGN,
) -> dict[str, Any]:
    if design not in {LEGACY_DESIGN, MEMORY_V2_DESIGN,
                      MEMORY_HISTORY_NEUTRAL_DESIGN, COMBINED_FOLLOWUP_DESIGN,
                      RETRY_OBSERVATION_DESIGN}:
        raise ValueError(f"Unsupported judge design: {design}")
    if design == MEMORY_V2_DESIGN:
        catalog = catalog_memory_v2_results(results_root)
    elif design == MEMORY_HISTORY_NEUTRAL_DESIGN:
        catalog = catalog_memory_v2_results(results_root, arms=MEMORY_HISTORY_NEUTRAL_ARMS)
    elif design == RETRY_OBSERVATION_DESIGN:
        catalog = catalog_memory_v2_results(results_root, arms=RETRY_OBSERVATION_ARMS)
    elif design == COMBINED_FOLLOWUP_DESIGN:
        catalog = catalog_combined_followup_results(results_root)
    else:
        catalog = catalog_results(results_root)
    populations = validate_catalog(catalog, design=design)
    if sample_size < 1 or reserve_size < 0:
        raise ValueError("sample_size must be positive and reserve_size non-negative")
    if sample_size + reserve_size > 200:
        raise ValueError("sample_size + reserve_size cannot exceed 200")

    selections: dict[str, dict[str, list[int]]] = {}
    selected_by_stratum: dict[tuple[str, str], set[int]] = {}
    for key, population in sorted(populations.items()):
        task, difficulty = key.split("/")
        ranked = sorted(population, key=lambda value: (_rank(seed, task, difficulty, value), value))
        primary = sorted(ranked[:sample_size])
        reserve = sorted(ranked[sample_size : sample_size + reserve_size])
        selections[key] = {"primary": primary, "reserve": reserve}
        selected_by_stratum[(task, difficulty)] = set(primary)

    trajectories = []
    for cell, rows in sorted(catalog.items()):
        model, task, difficulty, condition, history = cell
        wanted = selected_by_stratum[(task, difficulty)]
        for row in rows:
            if row["dataset_index"] not in wanted:
                continue
            blind_id = hashlib.sha256(
                (
                    f"{seed}\0{row['source_sha256']}\0{row['trajectory_index']}\0"
                    f"{row['dataset_index']}"
                ).encode()
            ).hexdigest()[:24]
            trajectories.append(
                {
                    "blind_id": blind_id,
                    "model": model,
                    "task": task,
                    "difficulty": difficulty,
                    "condition": condition,
                    "history_policy": history,
                    **row,
                }
            )
    trajectories.sort(key=lambda row: hashlib.sha256(f"{seed}\0{row['blind_id']}".encode()).hexdigest())
    arm_count = {
        RETRY_OBSERVATION_DESIGN: len(RETRY_OBSERVATION_ARMS),
        MEMORY_V2_DESIGN: len(MEMORY_V2_ARMS),
        MEMORY_HISTORY_NEUTRAL_DESIGN: len(MEMORY_HISTORY_NEUTRAL_ARMS),
        COMBINED_FOLLOWUP_DESIGN: len(COMBINED_FOLLOWUP_ARMS),
    }.get(design, 8)
    expected_count = sample_size * len(EXPECTED_MODELS) * len(EXPECTED_TASKS) * len(EXPECTED_DIFFICULTIES) * arm_count
    if len(trajectories) != expected_count:
        raise ValueError(f"Expected {expected_count} selected trajectories, found {len(trajectories)}")

    return {
        "schema_version": SAMPLE_SCHEMA,
        "design": "paired_stratified_problem_id_sample",
        "experiment_design": design,
        "seed": seed,
        "sample_size_per_task_difficulty": sample_size,
        "reserve_size_per_task_difficulty": reserve_size,
        "population_cases_per_cell": 200,
        "population_cells": len(catalog),
        "population_trajectories": sum(len(rows) for rows in catalog.values()),
        "selected_trajectories": len(trajectories),
        "results_root_hint": str(results_root.resolve()),
        "selection_method": "ascending SHA-256 rank of seed, task, difficulty, and dataset_index",
        "selections": selections,
        "trajectories": trajectories,
    }


def write_sample_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, manifest)
