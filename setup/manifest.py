"""Immutable, hash-checked manifests for scheduled long-horizon runs."""

from __future__ import annotations

import hashlib
import json
import random
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

import yaml


CONDITIONS = ("raw", "recency_repeat", "registry", "vi")
HISTORY_POLICIES = ("retain", "clear_injection", "no_history")
TASKS = ("bfs", "dfs")
DIFFICULTIES = ("normal", "hard")
MODEL_IDS = ("qwen3_17b", "qwen35_2b", "qwen35_4b", "gemma4_e4b")
GENERATION_FIELDS = (
    "thinking",
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "seed",
    "max_new_tokens",
    "thinking_token_budget",
    "save_period",
)


class ManifestError(ValueError):
    """Raised when a requested run would be ambiguous or non-reproducible."""


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def fingerprint(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    """Replace a JSON file atomically; an interrupted write leaves old data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        temporary_path = Path(handle.name)
    temporary_path.replace(path)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ManifestError(f"Expected a mapping in {path}")
    return payload


def load_json(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ManifestError(f"Expected a mapping in {path}")
    return payload


def _require_sequence(config: Mapping[str, Any], key: str, allowed: Iterable[str]) -> List[str]:
    value = config.get(key)
    if not isinstance(value, list) or not value:
        raise ManifestError(f"{key} must be a non-empty list")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ManifestError(f"Unknown {key}: {sorted(unknown)}")
    if len(value) != len(set(value)):
        raise ManifestError(f"{key} must not contain duplicates")
    return value


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    memory_protocol = protocol.get("protocol_version") == "traversal_model_memory_v1"
    if protocol.get("protocol_version") not in {"traversal_vi_v1", "traversal_model_memory_v1"}:
        raise ManifestError("Unknown protocol_version")
    if memory_protocol:
        memory = protocol.get("model_memory", {})
        legacy_memory = isinstance(memory, dict) and set(memory) == {"mode", "max_tokens"}
        v2_memory = isinstance(memory, dict) and set(memory) == {
            "mode", "max_tokens", "schema", "constrained_json"
        }
        if (not (legacy_memory or v2_memory)
                or memory.get("mode") not in {"injection", "memory_only"}
                or (v2_memory and memory.get("schema") not in {"free", "fixed"})
                or (v2_memory and memory.get("constrained_json") is not True)
                or type(memory.get("max_tokens")) is not int or memory["max_tokens"] <= 0):
            raise ManifestError("model_memory requires mode, schema, constrained JSON, and positive max_tokens")
        mode = memory["mode"]
        if protocol.get("history_policies") != ["retain" if mode == "injection" else "memory_only"]:
            raise ManifestError("model_memory mode and history policy must match")
        expected_prompt = (f"p1_model_memory_{mode}" if legacy_memory
                           else f"p2_{memory['schema']}_memory_{mode}")
        allowed_prompts = {expected_prompt}
        if v2_memory:
            allowed_prompts.add(f"p3_{memory['schema']}_memory_history_neutral")
        if protocol.get("prompt_id") not in allowed_prompts:
            raise ManifestError("model_memory must use its matching prompt variant")
        if protocol.get("conditions") != ["raw"] or any(protocol.get("state_injection", {}).values()):
            raise ManifestError("Model memory cannot be mixed with ground-truth injection")
        if protocol.get("dataset_selection_version") != "traversal_vi_v1":
            raise ManifestError("Model memory must retain the original graph selection")
    elif "model_memory" in protocol or "dataset_selection_version" in protocol:
        raise ManifestError("Memory settings require traversal_model_memory_v1")
    injection = protocol.get("state_injection")
    if "state_injection" in protocol and (
        not isinstance(injection, dict)
        or not injection
        or set(injection) - {"include_dfs_stack", "include_bfs_queue"}
        or any(not isinstance(value, bool) for value in injection.values())
    ):
        raise ManifestError("state_injection must contain boolean include_dfs_stack/include_bfs_queue fields")
    _require_sequence(protocol, "models", MODEL_IDS)
    _require_sequence(protocol, "tasks", TASKS)
    _require_sequence(protocol, "conditions", CONDITIONS)
    _require_sequence(protocol, "history_policies", (*HISTORY_POLICIES, "memory_only") if memory_protocol else HISTORY_POLICIES)
    difficulties = protocol.get("difficulties")
    if not isinstance(difficulties, dict) or set(difficulties) != set(DIFFICULTIES):
        raise ManifestError("difficulties must define exactly normal and hard")
    if difficulties["normal"].get("instances") != 200:
        raise ManifestError("normal must evaluate exactly 200 graphs per task")
    if difficulties["hard"].get("instances") != 200:
        raise ManifestError("hard must evaluate exactly 200 graphs per task")

    models = protocol.get("models", [])
    profiles = protocol.get("model_profiles")
    if not isinstance(profiles, dict) or set(profiles) != set(models):
        raise ManifestError("model_profiles must define exactly the selected models")
    for model_id in models:
        profile = profiles[model_id]
        if not isinstance(profile, dict) or profile.get("id") != model_id:
            raise ManifestError(f"Invalid model profile for {model_id}")
        if not isinstance(profile.get("repo_id"), str) or not profile["repo_id"].strip():
            raise ManifestError(f"model_profiles.{model_id}.repo_id must be set")
        revision = profile.get("revision")
        if revision is not None and (
            not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{7,64}", revision)
        ):
            raise ManifestError(
                f"model_profiles.{model_id}.revision must be null or a commit SHA"
            )

    prompt_profiles = protocol.get("prompt_profiles")
    if not isinstance(prompt_profiles, dict) or not prompt_profiles:
        raise ManifestError("prompt_profiles must be a non-empty mapping")
    if protocol.get("prompt_id") not in prompt_profiles:
        raise ManifestError("prompt_id must select a declared prompt profile")

    generation_profiles = protocol.get("generation_profiles")
    if not isinstance(generation_profiles, dict) or not generation_profiles:
        raise ManifestError("generation_profiles must be a non-empty mapping")
    for profile_id, generation in generation_profiles.items():
        if not isinstance(generation, dict) or set(generation) != set(GENERATION_FIELDS):
            raise ManifestError(
                f"generation profile {profile_id} must define exactly {GENERATION_FIELDS}"
            )
        if not isinstance(generation["thinking"], bool):
            raise ManifestError(f"generation profile {profile_id} thinking must be boolean")
        if not isinstance(generation["temperature"], (int, float)) or generation["temperature"] < 0:
            raise ManifestError(f"generation profile {profile_id} temperature must be non-negative")
        if not isinstance(generation["top_p"], (int, float)) or not 0 < generation["top_p"] <= 1:
            raise ManifestError(f"generation profile {profile_id} top_p must be in (0, 1]")
        if generation["top_k"] is not None and (
            not isinstance(generation["top_k"], int) or generation["top_k"] <= 0
        ):
            raise ManifestError(f"generation profile {profile_id} top_k must be null or positive")
        if not isinstance(generation["presence_penalty"], (int, float)):
            raise ManifestError(f"generation profile {profile_id} presence_penalty must be numeric")
        if not isinstance(generation["seed"], int):
            raise ManifestError(f"generation profile {profile_id} seed must be an integer")
        for key in ("max_new_tokens", "thinking_token_budget", "save_period"):
            if generation[key] is not None and (
                not isinstance(generation[key], int) or generation[key] <= 0
            ):
                raise ManifestError(f"generation profile {profile_id} {key} must be positive")
    selected_generation = protocol.get("selected_generation_profiles")
    if not isinstance(selected_generation, dict) or set(selected_generation) != set(models):
        raise ManifestError("selected_generation_profiles must define every selected model")
    unknown_generation = set(selected_generation.values()) - set(generation_profiles)
    if unknown_generation:
        raise ManifestError(f"Unknown selected generation profiles: {sorted(unknown_generation)}")

    serving = protocol.get("serving", {})
    if serving.get("tensor_parallel_size") != 1:
        raise ManifestError("Cluster policy requires tensor_parallel_size=1")
    if serving.get("gpus_per_job") != 1:
        raise ManifestError("Cluster policy requires exactly one GPU per job")
    execution = protocol.get("execution", {})
    if execution.get("retry_observation_policy", "legacy_feedback_only") not in {
        "legacy_feedback_only", "current_observation_v1"
    }:
        raise ManifestError("Unknown execution.retry_observation_policy")
    concurrency = execution.get("trajectory_concurrency")
    if not isinstance(concurrency, int) or concurrency <= 0:
        raise ManifestError("execution.trajectory_concurrency must be a positive integer")


def _dataset_path(project_root: Path, task: str, difficulty: str) -> Path:
    filename = f"{'hard_' if difficulty == 'hard' else ''}{task}_0.json"
    return project_root / "AQA-Bench" / "datasets" / filename


def _resolve_indices(
    *,
    total: int,
    count: int,
    start: int = 0,
    split_seed: int,
    protocol_version: str,
    task: str,
    difficulty: str,
) -> List[int]:
    if start < 0:
        raise ManifestError("Selection start must be non-negative")
    if start + count > total:
        raise ManifestError(
            f"Requested {difficulty} {task} selection [{start}:{start + count}] "
            f"but dataset has only {total} cases"
        )
    # Stable, task-specific permutation then prefix selection. Smaller smoke
    # and calibration selections are therefore nested within larger selections.
    # The sorted prefix is the deterministic evaluation order.
    seed_text = f"{protocol_version}:{split_seed}:{task}:{difficulty}"
    seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16], 16)
    permutation = list(range(total))
    random.Random(seed).shuffle(permutation)
    return sorted(permutation[start : start + count])


def resolve_split(
    protocol: Mapping[str, Any],
    split_definition: Mapping[str, Any],
    project_root: Path,
    instances_override: int | None = None,
    selection_start: int = 0,
) -> Dict[str, Dict[str, Any]]:
    if split_definition.get("split_version") != "traversal_v1":
        raise ManifestError("split_version must be traversal_v1")
    split_seed = split_definition.get("seed")
    if not isinstance(split_seed, int):
        raise ManifestError("split seed must be an integer")

    resolved: Dict[str, Dict[str, Any]] = {}
    for task in protocol["tasks"]:
        for difficulty in DIFFICULTIES:
            dataset_path = _dataset_path(project_root, task, difficulty)
            if not dataset_path.is_file():
                raise ManifestError(f"Dataset is missing: {dataset_path}")
            with dataset_path.open(encoding="utf-8") as handle:
                cases = json.load(handle)
            if not isinstance(cases, list):
                raise ManifestError(f"Dataset is not a list: {dataset_path}")
            expected_total = split_definition.get("expected_dataset_sizes", {}).get(difficulty)
            if expected_total is not None and expected_total != len(cases):
                raise ManifestError(
                    f"{dataset_path.name} has {len(cases)} cases; expected {expected_total}"
                )
            count = instances_override or protocol["difficulties"][difficulty]["instances"]
            key = f"{task}:{difficulty}"
            resolved[key] = {
                "dataset_path": str(dataset_path.relative_to(project_root)),
                "dataset_sha256": sha256_file(dataset_path),
                "dataset_size": len(cases),
                "indices": _resolve_indices(
                    total=len(cases),
                    count=count,
                    start=selection_start,
                    split_seed=split_seed,
                    protocol_version=protocol.get("dataset_selection_version", protocol["protocol_version"]),
                    task=task,
                    difficulty=difficulty,
                ),
            }
    return resolved


def expand_bundles(protocol: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Return the prespecified 16 model × difficulty × history bundles."""
    return [
        {"model": model, "difficulty": difficulty, "history_policy": policy}
        for model in protocol["models"]
        for difficulty in DIFFICULTIES
        for policy in protocol["history_policies"]
    ]


def resolve_prompt(
    protocol: Mapping[str, Any],
    protocol_path: Path,
    project_root: Path,
    prompt_profile: str | None = None,
) -> Dict[str, Any]:
    prompt_id = prompt_profile or protocol.get("prompt_id")
    prompt_file = protocol.get("prompt_profiles", {}).get(prompt_id)
    if prompt_file is None and prompt_id == protocol.get("prompt_id"):
        prompt_file = protocol.get("prompt_file")
    if not isinstance(prompt_id, str) or not isinstance(prompt_file, str):
        raise ManifestError("prompt_id and prompt_file must be set")
    path = (protocol_path.parent / prompt_file).resolve()
    prompt = load_yaml(path)
    if prompt.get("prompt_id") != prompt_id:
        raise ManifestError(f"Prompt ID mismatch in {path}")
    instructions = prompt.get("instructions")
    if not isinstance(instructions, dict) or set(instructions) != set(TASKS):
        raise ManifestError("Prompt must provide exactly bfs and dfs instructions")
    source = prompt.get("source", "file")
    if source == "aqa_default":
        if any(instructions[task] is not None for task in TASKS):
            raise ManifestError("aqa_default prompt instructions must be null")
        adapter_sources = {
            task: project_root / "AQA-Bench" / "aqa" / "benchmarks" / f"{task}.py"
            for task in TASKS
        }
        for source_path in adapter_sources.values():
            if not source_path.is_file():
                raise ManifestError(f"AQA default prompt source is missing: {source_path}")
        source_hashes = {task: sha256_file(source_path) for task, source_path in adapter_sources.items()}
    else:
        if not all(
            isinstance(instructions[task], str) and instructions[task].strip() for task in TASKS
        ):
            raise ManifestError("Prompt instructions must be non-empty strings")
        source_hashes = None
    return {
        "prompt_id": prompt_id,
        "prompt_path": str(path),
        "prompt_sha256": sha256_file(path),
        "source": source,
        "adapter_source_sha256": source_hashes,
        "instructions": instructions,
    }


def materialize_manifest(
    *,
    project_root: Path,
    protocol_path: Path,
    split_path: Path,
    bundle_index: int,
    smoke_instances: int | None = None,
    execution_mode: str | None = None,
    prompt_profile: str | None = None,
    generation_profile: str | None = None,
    conditions_override: Iterable[str] | None = None,
    selection_start: int = 0,
    selection_instances: int | None = None,
) -> Dict[str, Any]:
    protocol = load_yaml(protocol_path)
    split_definition = load_json(split_path)
    validate_protocol(protocol)
    bundles = expand_bundles(protocol)
    if bundle_index < 0 or bundle_index >= len(bundles):
        raise ManifestError(f"bundle_index must be in [0, {len(bundles) - 1}]")
    if smoke_instances is not None and smoke_instances <= 0:
        raise ManifestError("smoke_instances must be positive when set")
    if selection_start < 0:
        raise ManifestError("selection_start must be non-negative")
    if selection_instances is not None and selection_instances <= 0:
        raise ManifestError("selection_instances must be positive when set")
    if smoke_instances is not None and selection_instances is not None:
        raise ManifestError("smoke_instances and selection_instances are mutually exclusive")
    if execution_mode is None:
        execution_mode = "smoke" if smoke_instances else "confirmatory"
    if execution_mode not in {"smoke", "calibration", "confirmatory"}:
        raise ManifestError("execution_mode must be smoke, calibration, or confirmatory")
    if execution_mode in {"smoke", "calibration"} and smoke_instances is None:
        raise ManifestError(f"{execution_mode} mode requires an instance override")
    if execution_mode == "confirmatory" and smoke_instances is not None:
        raise ManifestError("confirmatory mode cannot use a smoke instance override")

    bundle = bundles[bundle_index]
    model_profile = protocol["model_profiles"][bundle["model"]]
    revision = model_profile.get("revision")
    if not isinstance(revision, str) or not revision.strip():
        raise ManifestError(
            f"Model {bundle['model']} has no pinned revision; resolve and record it before materializing a run"
        )
    prompt = resolve_prompt(protocol, protocol_path, project_root, prompt_profile)
    if "model_memory" in protocol:
        if prompt["prompt_id"] != protocol["prompt_id"]:
            raise ManifestError("Cannot override the model-memory prompt variant")
        prompt["instructions"] = {
            task: text.replace("{{MEMORY_TOKEN_LIMIT}}", str(protocol["model_memory"]["max_tokens"]))
            for task, text in prompt["instructions"].items()
        }
    selected_generation_profile = generation_profile or protocol["selected_generation_profiles"][bundle["model"]]
    generation_profiles = protocol["generation_profiles"]
    if selected_generation_profile not in generation_profiles:
        raise ManifestError(f"Unknown generation profile: {selected_generation_profile}")
    generation = dict(generation_profiles[selected_generation_profile])
    selected_conditions = list(conditions_override or protocol["conditions"])
    if not selected_conditions or len(selected_conditions) != len(set(selected_conditions)):
        raise ManifestError("conditions override must be non-empty and contain no duplicates")
    unknown_conditions = set(selected_conditions) - set(protocol["conditions"])
    if unknown_conditions:
        raise ManifestError(f"Unknown conditions override: {sorted(unknown_conditions)}")
    resolved_split = resolve_split(
        protocol,
        split_definition,
        project_root,
        instances_override=selection_instances or smoke_instances,
        selection_start=selection_start,
    )
    cells = []
    for condition in selected_conditions:
        for task in protocol["tasks"]:
            split = resolved_split[f"{task}:{bundle['difficulty']}"]
            cells.append(
                {
                    "condition": condition,
                    "history_policy": bundle["history_policy"],
                    "task": task,
                    "difficulty": bundle["difficulty"],
                    "dataset": split,
                }
            )

    manifest_body = {
        "schema_version": 1,
        "execution_mode": execution_mode,
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": sha256_file(protocol_path),
        "split_sha256": sha256_file(split_path),
        "bundle_index": bundle_index,
        "model": model_profile,
        "prompt": prompt,
        "bundle": bundle,
        "serving": protocol["serving"],
        "execution": protocol["execution"],
        "generation_profile": selected_generation_profile,
        "generation": generation,
        "checkpointing": protocol["checkpointing"],
        "smoke_instances_per_cell": smoke_instances,
        "selection_start": selection_start,
        "selection_instances_per_cell": selection_instances,
        "cells": cells,
    }
    if "state_injection" in protocol:
        manifest_body["state_injection"] = protocol["state_injection"]
    if "model_memory" in protocol:
        manifest_body["model_memory"] = protocol["model_memory"]
        manifest_body["dataset_selection_version"] = protocol["dataset_selection_version"]
    short_hash = fingerprint(manifest_body)[:12]
    return {
        **manifest_body,
        "run_id": (
            f"{protocol['protocol_version']}__{bundle['model']}__"
            f"{bundle['difficulty']}__{bundle['history_policy']}__"
            f"{prompt['prompt_id']}__{selected_generation_profile}__{short_hash}"
        ),
        "resolved_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": fingerprint(manifest_body),
    }


def write_or_validate_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Create a manifest once; reject a changed one at an existing path."""
    comparable = dict(manifest)
    comparable.pop("resolved_at_utc", None)
    if path.exists():
        existing = load_json(path)
        existing_comparable = dict(existing)
        existing_comparable.pop("resolved_at_utc", None)
        if existing_comparable != comparable:
            raise ManifestError(
                f"Manifest mismatch at {path}; use a new run directory rather than resuming"
            )
        return
    atomic_write_json(path, manifest)
