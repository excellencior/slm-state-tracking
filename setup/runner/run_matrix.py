"""Run or resume one manifest-selected bundle through the local AQA adapter."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict

from setup.manifest import (
    ManifestError,
    atomic_write_json,
    load_json,
    materialize_manifest,
    write_or_validate_manifest,
)


def _configure_console_logging() -> None:
    """Route normal progress to Slurm stdout and failures to stderr."""
    from loguru import logger

    logger.remove()
    logger.add(
        sys.stdout,
        level="INFO",
        filter=lambda record: record["level"].no < 40,
        colorize=False,
    )
    logger.add(
        sys.stderr,
        level="ERROR",
        colorize=False,
        backtrace=True,
        diagnose=False,
    )


def _add_aqa_to_path(project_root: Path) -> None:
    aqa_root = project_root / "AQA-Bench"
    if not aqa_root.is_dir():
        raise RuntimeError(f"AQA-Bench root not found: {aqa_root}")
    sys.path.insert(0, str(aqa_root))


def _command_output(*command: str) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _run_directory(output_root: Path, manifest: Dict[str, Any]) -> Path:
    return output_root / "results" / "v1" / manifest["run_id"]


def _write_provenance(run_dir: Path, manifest: Dict[str, Any], api_base: str) -> None:
    provenance_path = run_dir / "provenance.json"
    prior = load_json(provenance_path) if provenance_path.exists() else {}
    segments = prior.get("segments", [])
    segments.append(
        {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "hostname": socket.gethostname(),
            "api_base": api_base,
            "git_sha": _command_output("git", "rev-parse", "HEAD"),
            "python": sys.version,
            "nvidia_smi": _command_output(
                "nvidia-smi",
                "--query-gpu=uuid,name,memory.total,driver_version",
                "--format=csv,noheader",
            ),
        }
    )
    atomic_write_json(
        provenance_path,
        {
            "manifest_sha256": manifest["manifest_sha256"],
            "run_id": manifest["run_id"],
            "segments": segments,
        },
    )


def _cell_result_path(run_dir: Path, manifest: Dict[str, Any], cell: Dict[str, Any]) -> Path:
    return (
        run_dir
        / "cells"
        / cell["task"]
        / cell["difficulty"]
        / cell["condition"]
        / cell["history_policy"]
        / "results_final.json"
    )


def _all_cells_complete(run_dir: Path, manifest: Dict[str, Any]) -> bool:
    return all(_cell_result_path(run_dir, manifest, cell).is_file() for cell in manifest["cells"])


def _dataset_indices(manifest: Dict[str, Any]) -> Dict[tuple[str, str], list[int]]:
    selections: Dict[tuple[str, str], list[int]] = {}
    for cell in manifest["cells"]:
        key = (cell["task"], cell["difficulty"])
        indices = cell["dataset"]["indices"]
        existing = selections.setdefault(key, indices)
        if existing != indices:
            raise ManifestError(f"Inconsistent split selection for {key}")
    return selections


def _configure_model(manifest: Dict[str, Any], api_base: str):
    from experiment.models import get_model_config

    config = get_model_config(manifest["bundle"]["model"])
    config.api_base = api_base
    config.model_id = manifest["model"]["repo_id"]
    generation = manifest["generation"]
    for key in ("temperature", "top_p", "top_k", "presence_penalty", "seed"):
        if generation.get(key) is not None:
            setattr(config, key, generation[key])
    max_new_tokens = generation.get("max_new_tokens")
    if max_new_tokens is not None:
        if generation["thinking"]:
            config.thinking_tokens = max_new_tokens
        else:
            config.no_thinking_tokens = max_new_tokens
    config.thinking_token_budget = generation.get("thinking_token_budget")
    if "model_memory" in manifest:
        from experiment.server import get_server_config
        from setup.runner.serve import _resolve_model_artifact
        artifact, _ = _resolve_model_artifact(manifest, get_server_config(manifest["bundle"]["model"]))
        if not Path(artifact).is_dir():
            raise RuntimeError("Model memory requires the pinned local tokenizer via LHM_MODEL_ROOT")
        config.model_memory = {**manifest["model_memory"], "tokenizer_path": artifact}
    return config


def _write_status(run_dir: Path, name: str, payload: Dict[str, Any]) -> None:
    payload = {
        **payload,
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(run_dir / name, payload)


def _remove_stale_status(run_dir: Path, *names: str) -> None:
    for name in names:
        (run_dir / name).unlink(missing_ok=True)


def _validate_resume_marker(run_dir: Path, manifest: Dict[str, Any]) -> None:
    status_path = run_dir / "segment_status.json"
    marker_path = run_dir / "resume_allowed.json"
    if not marker_path.exists():
        raise RuntimeError(
            "Continuation requires resume_allowed.json from a clean prior segment; "
            "do not retry an interrupted or unknown state automatically"
        )
    status = load_json(marker_path)
    if status.get("manifest_sha256") != manifest["manifest_sha256"]:
        raise ManifestError("Existing resume marker belongs to a different manifest")
    if status.get("state") != "segment_complete":
        raise RuntimeError("Continuation requires a segment_complete resume marker")
    if status_path.exists() and load_json(status_path).get("state") == "failed":
        raise RuntimeError("Previous segment failed; inspect failure.json before resubmitting")


def run_bundle(
    *,
    project_root: Path,
    manifest: Dict[str, Any],
    output_root: Path,
    api_base: str,
    stop_after_instances: int | None,
    require_resume_marker: bool,
    on_checkpoint_request: Callable[[], None] | None = None,
    should_checkpoint: Callable[[], bool] | None = None,
) -> Dict[str, Any]:
    run_dir = _run_directory(output_root, manifest)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_or_validate_manifest(run_dir / "manifest.resolved.json", manifest)
    if _all_cells_complete(run_dir, manifest):
        _remove_stale_status(run_dir, "resume_allowed.json", "failure.json")
        _write_status(
            run_dir,
            "segment_status.json",
            {"state": "complete", "manifest_sha256": manifest["manifest_sha256"]},
        )
        return {"state": "complete", "run_dir": str(run_dir)}
    if require_resume_marker:
        _validate_resume_marker(run_dir, manifest)

    _add_aqa_to_path(project_root)
    from experiment.runner import Experiment
    from aqa.benchmarks.benchmark import clear_checkpoint_request, request_checkpoint

    _write_provenance(run_dir, manifest, api_base)
    model = _configure_model(manifest, api_base)
    experiment = Experiment(
        model=model,
        num_instances=manifest["cells"][0]["dataset"]["indices"].__len__(),
        output_base=str(run_dir.parent),
        dataset_indices=_dataset_indices(manifest),
        system_instructions=manifest["prompt"]["instructions"],
        trajectory_concurrency=manifest["execution"]["trajectory_concurrency"],
        retry_observation_policy=manifest["execution"].get(
            "retry_observation_policy", "legacy_feedback_only"
        ),
        include_dfs_stack=manifest.get("state_injection", {}).get("include_dfs_stack", True),
        include_bfs_queue=manifest.get("state_injection", {}).get("include_bfs_queue", False),
    )
    # The two task selections have identical cardinality for a given
    # difficulty by protocol construction. Fail visibly if that changes.
    expected_count = len(manifest["cells"][0]["dataset"]["indices"])
    if any(len(cell["dataset"]["indices"]) != expected_count for cell in manifest["cells"]):
        raise ManifestError("A bundle must use one instance count for every task cell")
    for cell in manifest["cells"]:
        experiment.add_task(
            cell["task"],
            difficulty=cell["difficulty"],
            thinking=manifest["generation"]["thinking"],
            condition=cell["condition"],
            history_policy=cell["history_policy"],
        )
    clear_checkpoint_request()
    previous_handlers = {}

    def request_clean_stop(signum, _frame):
        request_checkpoint()
        if on_checkpoint_request is not None:
            on_checkpoint_request()

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        previous_handlers[signum] = signal.signal(signum, request_clean_stop)
    try:
        if should_checkpoint is not None and should_checkpoint():
            request_checkpoint()
        result = experiment.run(
            resume=True,
            save_period=manifest["generation"]["save_period"],
            output_dir=str(run_dir),
            stop_after_instances=stop_after_instances,
        )
    except Exception as error:
        _remove_stale_status(run_dir, "resume_allowed.json")
        failure = {
            "state": "failed",
            "manifest_sha256": manifest["manifest_sha256"],
            "error": repr(error),
        }
        _write_status(run_dir, "segment_status.json", failure)
        _write_status(run_dir, "failure.json", failure)
        raise
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    if result.get("status") == "segment_complete":
        status = {
            "state": "segment_complete",
            "manifest_sha256": manifest["manifest_sha256"],
            **result,
        }
        _write_status(run_dir, "segment_status.json", status)
        _write_status(run_dir, "resume_allowed.json", status)
        return {"state": "segment_complete", "run_dir": str(run_dir), **result}
    if not _all_cells_complete(run_dir, manifest):
        failure = {
            "state": "failed",
            "manifest_sha256": manifest["manifest_sha256"],
            "error": "Runner returned without completing or checkpointing every expected cell",
        }
        _write_status(run_dir, "segment_status.json", failure)
        _write_status(run_dir, "failure.json", failure)
        raise RuntimeError(failure["error"])
    status = {"state": "complete", "manifest_sha256": manifest["manifest_sha256"]}
    _remove_stale_status(run_dir, "resume_allowed.json", "failure.json")
    _write_status(run_dir, "segment_status.json", status)
    _write_status(run_dir, "complete.json", status)
    return {"state": "complete", "run_dir": str(run_dir)}


def main() -> int:
    _configure_console_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--bundle-index", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--stop-after-instances", type=int)
    parser.add_argument(
        "--smoke-instances",
        type=int,
        help="Use this many deterministic cases per cell in a separate smoke manifest.",
    )
    parser.add_argument(
        "--selection-start",
        type=int,
        default=0,
        help="Zero-based position in the deterministic dataset permutation.",
    )
    parser.add_argument(
        "--selection-instances",
        type=int,
        help="Number of cases per cell selected from --selection-start.",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("smoke", "calibration", "confirmatory"),
        help="Manifest label; smoke/calibration require --smoke-instances.",
    )
    parser.add_argument("--prompt-profile", help="Declared prompt profile override for calibration.")
    parser.add_argument(
        "--generation-profile", help="Declared generation profile override for calibration."
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        help="Optional condition subset; calibration normally uses only raw.",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--require-resume-marker", action="store_true")
    args = parser.parse_args()

    try:
        manifest = materialize_manifest(
            project_root=args.project_root.resolve(),
            protocol_path=args.protocol.resolve(),
            split_path=args.split.resolve(),
            bundle_index=args.bundle_index,
            smoke_instances=args.smoke_instances,
            execution_mode=args.execution_mode,
            prompt_profile=args.prompt_profile,
            generation_profile=args.generation_profile,
            conditions_override=args.conditions,
            selection_start=args.selection_start,
            selection_instances=args.selection_instances,
        )
        manifest_out = args.manifest_out or (
            args.output_root / "manifests" / f"bundle-{args.bundle_index:02d}.json"
        )
        write_or_validate_manifest(manifest_out, manifest)
        if args.prepare_only:
            print(json.dumps({"manifest": str(manifest_out), "run_id": manifest["run_id"]}))
            return 0
        output = run_bundle(
            project_root=args.project_root.resolve(),
            manifest=manifest,
            output_root=args.output_root.resolve(),
            api_base=args.api_base,
            stop_after_instances=args.stop_after_instances,
            require_resume_marker=args.require_resume_marker,
        )
        print(json.dumps(output, sort_keys=True))
        return 0
    except Exception as error:
        traceback.print_exc()
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
