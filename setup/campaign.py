"""Small, named front end for the long-horizon Slurm campaign.

Routine users choose a stage and a model name. Bundle indices, paths to Slurm
scripts, dependency chains, and fixed protocol files stay internal.
"""

from __future__ import annotations

import argparse
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from setup.manifest import (
    DIFFICULTIES,
    ManifestError,
    expand_bundles,
    load_json,
    load_yaml,
    materialize_manifest,
    validate_protocol,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "setup/configs/run.yaml"
PROTOCOL_PATH = PROJECT_ROOT / "setup/configs/experiments/slm_long_horizon_vi_v1.yaml"
SPLIT_PATH = PROJECT_ROOT / "setup/configs/splits/traversal_v1.json"


class CampaignConfigError(ValueError):
    """Raised when the small user-facing run configuration is invalid."""


def _positive_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise CampaignConfigError(f"{field} must be a positive integer")
    return value


def load_campaign_config(path: Path) -> dict[str, Any]:
    config = load_yaml(path)
    allowed = {
        "model",
        "run_root",
        "model_root",
        "python",
        "storage_limit_gb",
        "burnin_instances",
        "calibration",
        "confirmatory",
    }
    unknown = set(config) - allowed
    if unknown:
        raise CampaignConfigError(f"Unknown run config fields: {sorted(unknown)}")

    protocol = load_yaml(PROTOCOL_PATH)
    validate_protocol(protocol)
    if config.get("model") not in protocol["models"]:
        raise CampaignConfigError(
            f"model must be one of: {', '.join(protocol['models'])}"
        )
    for field in ("run_root", "model_root", "python"):
        value = config.get(field)
        if not isinstance(value, str) or not value.strip():
            raise CampaignConfigError(f"{field} must be a non-empty path")
    storage_limit = config.get("storage_limit_gb")
    if (
        not isinstance(storage_limit, (int, float))
        or isinstance(storage_limit, bool)
        or storage_limit <= 0
    ):
        raise CampaignConfigError("storage_limit_gb must be positive")

    _positive_int(config.get("burnin_instances"), "burnin_instances")
    calibration = config.get("calibration")
    if not isinstance(calibration, dict):
        raise CampaignConfigError("calibration must be a mapping")
    if set(calibration) != {"instances", "prompt_profiles", "generation_profiles"}:
        raise CampaignConfigError(
            "calibration must define exactly instances, prompt_profiles, and generation_profiles"
        )
    _positive_int(calibration.get("instances"), "calibration.instances")
    for field, declared in (
        ("prompt_profiles", protocol["prompt_profiles"]),
        ("generation_profiles", protocol["generation_profiles"]),
    ):
        selected = calibration.get(field)
        if not isinstance(selected, list) or not selected:
            raise CampaignConfigError(f"calibration.{field} must be a non-empty list")
        if len(selected) != len(set(selected)):
            raise CampaignConfigError(f"calibration.{field} must not contain duplicates")
        unknown_profiles = set(selected) - set(declared)
        if unknown_profiles:
            raise CampaignConfigError(
                f"Unknown calibration.{field}: {sorted(unknown_profiles)}"
            )

    confirmatory = config.get("confirmatory")
    if not isinstance(confirmatory, dict):
        raise CampaignConfigError("confirmatory must be a mapping")
    if set(confirmatory) != {
        "prompt_profile",
        "generation_profile",
        "instances_per_cell",
        "segment_instances",
    }:
        raise CampaignConfigError(
            "confirmatory must define exactly prompt_profile, generation_profile, "
            "instances_per_cell, and segment_instances"
        )
    if confirmatory["prompt_profile"] not in protocol["prompt_profiles"]:
        raise CampaignConfigError("confirmatory.prompt_profile is not declared in the protocol")
    if confirmatory["generation_profile"] not in protocol["generation_profiles"]:
        raise CampaignConfigError(
            "confirmatory.generation_profile is not declared in the protocol"
        )
    segment_instances = confirmatory.get("segment_instances")
    if segment_instances is not None:
        _positive_int(segment_instances, "confirmatory.segment_instances")
    instances_per_cell = _positive_int(
        confirmatory.get("instances_per_cell"),
        "confirmatory.instances_per_cell",
    )
    configured_max = min(
        protocol["difficulties"][difficulty]["instances"]
        for difficulty in DIFFICULTIES
    )
    if instances_per_cell > configured_max:
        raise CampaignConfigError(
            "confirmatory.instances_per_cell cannot exceed the protocol difficulty count"
        )
    return config


def bundle_indices(protocol: Mapping[str, Any], model: str) -> list[int]:
    return [
        index
        for index, bundle in enumerate(expand_bundles(protocol))
        if bundle["model"] == model
    ]


def expected_trajectories_per_model(protocol: Mapping[str, Any]) -> int:
    cells_per_difficulty = len(protocol["tasks"]) * len(protocol["conditions"])
    return len(protocol["history_policies"]) * sum(
        cells_per_difficulty * protocol["difficulties"][difficulty]["instances"]
        for difficulty in DIFFICULTIES
    )


def select_bundle(
    protocol: Mapping[str, Any], model: str, difficulty: str, history_policy: str
) -> int:
    matches = [
        index
        for index, bundle in enumerate(expand_bundles(protocol))
        if bundle
        == {
            "model": model,
            "difficulty": difficulty,
            "history_policy": history_policy,
        }
    ]
    if len(matches) != 1:
        raise CampaignConfigError(
            f"Expected exactly one bundle for {model}/{difficulty}/{history_policy}"
        )
    return matches[0]


def _print_command(command: list[str]) -> None:
    print(shlex.join(command), flush=True)


def _run_command(command: list[str], submit: bool) -> None:
    _print_command(command)
    if submit:
        subprocess.run(command, check=True)
    else:
        print("Preview only. Add --submit after reviewing this command.")


def _export_value(values: Mapping[str, str]) -> str:
    if any("," in value for value in values.values()):
        raise CampaignConfigError("Slurm export values must not contain commas")
    return "NONE," + ",".join(f"{key}={value}" for key, value in values.items())


def _common_exports(config: Mapping[str, Any], run_root: Path) -> dict[str, str]:
    return {
        "USER": os.environ.get("USER", "user7"),
        "PATH": "/usr/bin:/bin",
        "PROJECT_ROOT": str(PROJECT_ROOT),
        "DATA_ROOT": str(run_root),
        "LHM_PYTHON": str(config["python"]),
        "LHM_MODEL_ROOT": str(config["model_root"]),
    }


def _helper(command: list[str], submit: bool) -> None:
    if submit:
        command.append("--submit")
    _print_command(command)
    subprocess.run(command, check=True)


def _show(config: Mapping[str, Any], protocol: Mapping[str, Any]) -> None:
    model = config["model"]
    selected = [
        bundle for bundle in expand_bundles(protocol) if bundle["model"] == model
    ]
    normal = protocol["difficulties"]["normal"]["instances"]
    hard = protocol["difficulties"]["hard"]["instances"]
    print(f"model: {model}")
    print(f"run root: {config['run_root']}")
    print(f"model root: {config['model_root']}")
    print(f"python: {config['python']}")
    print(f"tasks: {', '.join(protocol['tasks'])}")
    print(f"conditions: {', '.join(protocol['conditions'])}")
    print(f"history policies: {', '.join(protocol['history_policies'])}")
    print(f"protocol instances per cell: normal={normal}, hard={hard}")
    print(
        "confirmatory selection per cell: "
        f"{config['confirmatory']['instances_per_cell']}"
    )
    print(f"trajectory concurrency: {protocol['execution']['trajectory_concurrency']}")
    print(f"selected model bundles: {len(selected)}")
    print(f"confirmatory prompt: {config['confirmatory']['prompt_profile']}")
    print(f"confirmatory generation: {config['confirmatory']['generation_profile']}")
    generation = protocol["generation_profiles"][
        config["confirmatory"]["generation_profile"]
    ]
    print(
        "generation limits: "
        f"max_new_tokens={generation['max_new_tokens']}, "
        f"thinking_token_budget={generation['thinking_token_budget']}"
    )
    print(
        "sampling: "
        f"temperature={generation['temperature']}, "
        f"presence_penalty={generation['presence_penalty']}"
    )
    print(
        "serving: "
        f"gpus={protocol['serving']['gpus_per_job']}, "
        f"gpu_memory_utilization={protocol['serving']['gpu_memory_utilization']}"
    )
    print(f"storage safety limit: {config['storage_limit_gb']} GB")
    print("output layout: cells/<task>/<difficulty>/<condition>/<history_policy>/")


def _check() -> None:
    tests = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(PROJECT_ROOT / "setup/tests"),
        "-v",
    ]
    _print_command(tests)
    subprocess.run(tests, cwd=PROJECT_ROOT, check=True)
    shell_files = sorted((PROJECT_ROOT / "setup/scripts/slurm").glob("*.sbatch"))
    shell_files.append(PROJECT_ROOT / "setup/scripts/slurm/runtime_env.sh")
    shell_files.append(PROJECT_ROOT / "setup/run")
    syntax = ["bash", "-n", *(str(path) for path in shell_files)]
    _print_command(syntax)
    subprocess.run(syntax, cwd=PROJECT_ROOT, check=True)
    print("CHECK: PASS")


def _preflight(config: Mapping[str, Any], run_root: Path, submit: bool) -> None:
    command = [
        "sbatch",
        "--parsable",
        f"--export={_export_value(_common_exports(config, run_root))}",
        str(PROJECT_ROOT / "setup/scripts/slurm/gpu_preflight.sbatch"),
    ]
    _run_command(command, submit)


def _download(config: Mapping[str, Any], run_root: Path, submit: bool) -> None:
    exports = _common_exports(config, run_root)
    exports.update(
        {
            "LHM_MODEL_ROOT": str(config["model_root"]),
            "LHM_PREFETCH_MODELS": str(config["model"]),
        }
    )
    command = [
        "sbatch",
        "--parsable",
        f"--export={_export_value(exports)}",
        str(PROJECT_ROOT / "setup/scripts/slurm/prefetch_models.sbatch"),
    ]
    _run_command(command, submit)


def _smoke(
    config: Mapping[str, Any], protocol: Mapping[str, Any], run_root: Path, submit: bool
) -> None:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "setup/scripts/slurm/submit_smoke.py"),
        "--project-root",
        str(PROJECT_ROOT),
        "--data-root",
        str(run_root / "smoke" / config["model"]),
        "--model-root",
        str(config["model_root"]),
        "--python",
        str(config["python"]),
        "--bundle-indices",
        *(str(index) for index in bundle_indices(protocol, config["model"])),
    ]
    _helper(command, submit)


def _calibrate(
    config: Mapping[str, Any], protocol: Mapping[str, Any], run_root: Path, submit: bool
) -> None:
    model = config["model"]
    calibration = config["calibration"]
    indices = [
        select_bundle(protocol, model, difficulty, "retain")
        for difficulty in DIFFICULTIES
    ]
    command = [
        sys.executable,
        str(PROJECT_ROOT / "setup/scripts/slurm/submit_calibration.py"),
        "--project-root",
        str(PROJECT_ROOT),
        "--data-root",
        str(run_root / "calibration" / model),
        "--model-root",
        str(config["model_root"]),
        "--python",
        str(config["python"]),
        "--bundle-indices",
        *(str(index) for index in indices),
        "--instances",
        str(calibration["instances"]),
        "--prompt-profiles",
        *(str(value) for value in calibration["prompt_profiles"]),
        "--generation-profiles",
        *(str(value) for value in calibration["generation_profiles"]),
    ]
    _helper(command, submit)


def _burnin(
    config: Mapping[str, Any], protocol: Mapping[str, Any], run_root: Path, submit: bool
) -> None:
    model = config["model"]
    exports = _common_exports(config, run_root / "burnin" / model)
    exports.update(
        {
            "LHM_MODEL_ROOT": str(config["model_root"]),
            "BUNDLE_INDEX": str(select_bundle(protocol, model, "hard", "clear_injection")),
            "BURNIN_INSTANCES": str(config["burnin_instances"]),
            "PROMPT_PROFILE": str(config["confirmatory"]["prompt_profile"]),
            "GENERATION_PROFILE": str(config["confirmatory"]["generation_profile"]),
        }
    )
    command = [
        "sbatch",
        "--parsable",
        f"--export={_export_value(exports)}",
        str(PROJECT_ROOT / "setup/scripts/slurm/burnin_segment.sbatch"),
    ]
    _run_command(command, submit)


def _single_run_dir(stage_root: Path) -> Path:
    manifests = sorted((stage_root / "manifests").glob("bundle-*.json"))
    if len(manifests) != 1:
        raise CampaignConfigError(
            f"Expected one manifest in {stage_root / 'manifests'}, found {len(manifests)}"
        )
    manifest = load_json(manifests[0])
    return stage_root / "results/v1" / manifest["run_id"]


def _storage(
    config: Mapping[str, Any], protocol: Mapping[str, Any], run_root: Path
) -> None:
    burnin_root = run_root / "burnin" / config["model"]
    sample_run_dir = _single_run_dir(burnin_root)
    command = [
        sys.executable,
        "-m",
        "setup.scripts.resource_preflight",
        "--sample-run-dir",
        str(sample_run_dir),
        "--data-root",
        str(run_root),
        "--expected-trajectories",
        str(expected_trajectories_per_model(protocol)),
        "--limit-gb",
        str(config["storage_limit_gb"]),
        "--cache-root",
        str(config["model_root"]),
    ]
    _print_command(command)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _confirmatory(
    config: Mapping[str, Any], protocol: Mapping[str, Any], run_root: Path, submit: bool
) -> None:
    segment_instances = config["confirmatory"]["segment_instances"]
    if segment_instances is None:
        raise CampaignConfigError(
            "Set confirmatory.segment_instances in setup/configs/run.yaml from the burn-in result"
        )
    model = config["model"]
    instances_per_cell = config["confirmatory"]["instances_per_cell"]
    largest_bundle = (
        len(protocol["tasks"])
        * len(protocol["conditions"])
        * instances_per_cell
    )
    segments = math.ceil(largest_bundle / segment_instances)
    command = [
        sys.executable,
        str(PROJECT_ROOT / "setup/scripts/slurm/submit_continuations.py"),
        "--project-root",
        str(PROJECT_ROOT),
        "--data-root",
        str(run_root / "confirmatory" / model),
        "--model-root",
        str(config["model_root"]),
        "--python",
        str(config["python"]),
        "--prompt-profile",
        str(config["confirmatory"]["prompt_profile"]),
        "--generation-profile",
        str(config["confirmatory"]["generation_profile"]),
        "--bundle-indices",
        *(str(index) for index in bundle_indices(protocol, model)),
        "--segments-per-bundle",
        str(segments),
        "--segment-instances",
        str(segment_instances),
        "--selection-instances",
        str(instances_per_cell),
    ]
    _helper(command, submit)


def _extend_confirmatory(
    config: Mapping[str, Any],
    protocol: Mapping[str, Any],
    run_root: Path,
    model: str,
    from_instances: int,
    to_instances: int,
    submit: bool,
) -> None:
    """Schedule only the missing deterministic slice of a completed run."""
    if model not in protocol["models"]:
        raise CampaignConfigError(f"Unknown extension model: {model}")
    if from_instances <= 0 or to_instances <= from_instances:
        raise CampaignConfigError("extension requires 0 < from-instances < to-instances")
    configured_targets = {
        protocol["difficulties"][difficulty]["instances"] for difficulty in DIFFICULTIES
    }
    if configured_targets != {to_instances}:
        raise CampaignConfigError(
            f"Protocol difficulty counts must both equal extension target {to_instances}"
        )

    source_root = run_root / "confirmatory" / model
    source_manifests = source_root / "manifests"
    delta = to_instances - from_instances
    for bundle_index in bundle_indices(protocol, model):
        source_path = source_manifests / f"bundle-{bundle_index:02d}.json"
        if not source_path.is_file():
            raise CampaignConfigError(f"Missing completed source manifest: {source_path}")
        source = load_json(source_path)
        complete_path = source_root / "results/v1" / source["run_id"] / "complete.json"
        if not complete_path.is_file() or load_json(complete_path).get("state") != "complete":
            raise CampaignConfigError(f"Source bundle is not complete: {complete_path}")
        if source.get("prompt", {}).get("prompt_id") != config["confirmatory"]["prompt_profile"]:
            raise CampaignConfigError(f"Source prompt differs from current confirmatory prompt: {source_path}")
        if source.get("generation_profile") != config["confirmatory"]["generation_profile"]:
            raise CampaignConfigError(
                f"Source generation profile differs from current confirmatory profile: {source_path}"
            )

        extension = materialize_manifest(
            project_root=PROJECT_ROOT,
            protocol_path=PROTOCOL_PATH,
            split_path=SPLIT_PATH,
            bundle_index=bundle_index,
            execution_mode="confirmatory",
            prompt_profile=config["confirmatory"]["prompt_profile"],
            generation_profile=config["confirmatory"]["generation_profile"],
            selection_start=from_instances,
            selection_instances=delta,
        )
        target = materialize_manifest(
            project_root=PROJECT_ROOT,
            protocol_path=PROTOCOL_PATH,
            split_path=SPLIT_PATH,
            bundle_index=bundle_index,
            execution_mode="confirmatory",
            prompt_profile=config["confirmatory"]["prompt_profile"],
            generation_profile=config["confirmatory"]["generation_profile"],
            selection_start=0,
            selection_instances=to_instances,
        )
        source_by_cell = {
            (cell["condition"], cell["task"]): cell["dataset"]["indices"]
            for cell in source["cells"]
        }
        target_by_cell = {
            (cell["condition"], cell["task"]): cell["dataset"]["indices"]
            for cell in target["cells"]
        }
        for cell in extension["cells"]:
            key = (cell["condition"], cell["task"])
            old_indices = source_by_cell.get(key)
            new_indices = cell["dataset"]["indices"]
            target_indices = target_by_cell[key]
            if old_indices is None or len(old_indices) != from_instances:
                raise CampaignConfigError(f"Source cell {key} is not a {from_instances}-case run")
            if set(old_indices) & set(new_indices):
                raise CampaignConfigError(f"Extension overlaps completed indices for cell {key}")
            if set(old_indices) | set(new_indices) != set(target_indices):
                raise CampaignConfigError(f"Extension does not complete target indices for cell {key}")

    segment_instances = config["confirmatory"]["segment_instances"]
    if segment_instances is None:
        raise CampaignConfigError("Set confirmatory.segment_instances before extending")
    largest_bundle = len(protocol["tasks"]) * len(protocol["conditions"]) * delta
    segments = math.ceil(largest_bundle / segment_instances)
    extension_root = (
        run_root
        / "confirmatory_extensions"
        / model
        / f"from_{from_instances}_to_{to_instances}"
    )
    command = [
        sys.executable,
        str(PROJECT_ROOT / "setup/scripts/slurm/submit_continuations.py"),
        "--project-root",
        str(PROJECT_ROOT),
        "--data-root",
        str(extension_root),
        "--model-root",
        str(config["model_root"]),
        "--python",
        str(config["python"]),
        "--prompt-profile",
        str(config["confirmatory"]["prompt_profile"]),
        "--generation-profile",
        str(config["confirmatory"]["generation_profile"]),
        "--bundle-indices",
        *(str(index) for index in bundle_indices(protocol, model)),
        "--segments-per-bundle",
        str(segments),
        "--segment-instances",
        str(segment_instances),
        "--selection-start",
        str(from_instances),
        "--selection-instances",
        str(delta),
    ]
    print(
        f"Extension verified: {model} adds {delta} disjoint cases per cell "
        f"to reach {to_instances}."
    )
    print(f"Extension output: {extension_root}")
    _helper(command, submit)


def _confirmatory_runs(
    config: Mapping[str, Any], run_root: Path
) -> tuple[Path, list[tuple[dict[str, Any], Path]]]:
    model_root = run_root / "confirmatory" / config["model"]
    manifests = sorted((model_root / "manifests").glob("bundle-*.json"))
    if len(manifests) != 4:
        raise CampaignConfigError(
            f"Expected four confirmatory manifests in {model_root / 'manifests'}, "
            f"found {len(manifests)}"
        )
    runs = []
    for manifest_path in manifests:
        manifest = load_json(manifest_path)
        runs.append((manifest, model_root / "results/v1" / manifest["run_id"]))
    return model_root, runs


def _validate(config: Mapping[str, Any], run_root: Path) -> None:
    model_root, runs = _confirmatory_runs(config, run_root)
    command = [sys.executable, "-m", "setup.scripts.validate_results"]
    for _, run_dir in runs:
        command.extend(["--run-dir", str(run_dir)])
    command.extend(
        [
            "--output",
            str(model_root / "validation.json"),
        ]
    )
    _print_command(command)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _archive(config: Mapping[str, Any], run_root: Path) -> None:
    model_root, runs = _confirmatory_runs(config, run_root)
    validation_path = model_root / "validation.json"
    if not validation_path.is_file() or load_json(validation_path).get("status") != "PASS":
        raise CampaignConfigError("Run ./setup/run validate successfully before archiving")
    archive_root = model_root / "archives"
    for manifest, run_dir in runs:
        bundle = manifest["bundle"]
        output = archive_root / (
            f"{bundle['difficulty']}__{bundle['history_policy']}.jsonl.zst"
        )
        command = [
            sys.executable,
            "-m",
            "setup.scripts.archive_traces",
            "--run-dir",
            str(run_dir),
            "--output",
            str(output),
        ]
        _print_command(command)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    subparsers.add_parser("show", help="Show the resolved, human-readable run plan.")
    subparsers.add_parser("check", help="Run source tests and shell syntax checks.")
    subparsers.add_parser("storage", help="Check storage safety from the completed burn-in.")
    subparsers.add_parser("validate", help="Validate all four completed confirmatory bundles.")
    subparsers.add_parser("archive", help="Archive validated traces without deleting sources.")
    extension = subparsers.add_parser(
        "extend", help="Top up a completed model run with a disjoint deterministic shard."
    )
    extension.add_argument("--model", required=True)
    extension.add_argument("--from-instances", type=int, required=True)
    extension.add_argument("--to-instances", type=int, required=True)
    extension.add_argument("--submit", action="store_true")
    for name, help_text in (
        ("preflight", "Check the allocated GPU and Python/CUDA runtime."),
        ("download", "Download only the selected model."),
        ("smoke", "Run all four two-instance smoke bundles for the selected model."),
        ("calibrate", "Run the configured prompt and decoding calibration."),
        ("burnin", "Run the 17-instance concurrent production-loop burn-in."),
        ("full", "Run the checkpointed confirmatory campaign."),
    ):
        stage = subparsers.add_parser(name, help=help_text)
        stage.add_argument("--submit", action="store_true")
    args = parser.parse_args(argv)

    try:
        config = load_campaign_config(args.config.resolve())
        protocol = load_yaml(PROTOCOL_PATH)
        run_root = Path(config["run_root"]).expanduser().resolve()
        if getattr(args, "submit", False):
            run_root.mkdir(parents=True, exist_ok=True)

        if args.stage == "show":
            _show(config, protocol)
        elif args.stage == "check":
            _check()
        elif args.stage == "preflight":
            _preflight(config, run_root, args.submit)
        elif args.stage == "download":
            _download(config, run_root, args.submit)
        elif args.stage == "smoke":
            _smoke(config, protocol, run_root, args.submit)
        elif args.stage == "calibrate":
            _calibrate(config, protocol, run_root, args.submit)
        elif args.stage == "burnin":
            _burnin(config, protocol, run_root, args.submit)
        elif args.stage == "storage":
            _storage(config, protocol, run_root)
        elif args.stage == "full":
            _confirmatory(config, protocol, run_root, args.submit)
        elif args.stage == "extend":
            _extend_confirmatory(
                config,
                protocol,
                run_root,
                args.model,
                args.from_instances,
                args.to_instances,
                args.submit,
            )
        elif args.stage == "validate":
            _validate(config, run_root)
        elif args.stage == "archive":
            _archive(config, run_root)
        return 0
    except (
        CampaignConfigError,
        ManifestError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
