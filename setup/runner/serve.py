"""Start one job-local, single-GPU vLLM server from a resolved manifest."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from setup.manifest import atomic_write_json, load_json


def vllm_environment(manifest: dict) -> dict[str, str]:
    """Return server environment required by the resolved generation contract."""
    if manifest.get("generation", {}).get("thinking_token_budget") is not None:
        # vLLM's V2 model runner currently rejects this request parameter.
        # Force the V1 runner so the configured budget is actually enforced.
        return {"VLLM_USE_V2_MODEL_RUNNER": "0"}
    return {}


def _add_aqa_to_path(project_root: Path) -> None:
    aqa_root = project_root / "AQA-Bench"
    if not aqa_root.is_dir():
        raise RuntimeError(f"AQA-Bench root not found: {aqa_root}")
    sys.path.insert(0, str(aqa_root))


def _resolve_model_artifact(manifest: dict, server) -> tuple[str, str]:
    """Return the exact server artifact and stable API-visible model name."""
    model_key = manifest["bundle"]["model"]
    model_profile = manifest["model"]
    repo_id = model_profile["repo_id"]
    revision = model_profile["revision"]
    if server.model_path != repo_id:
        raise RuntimeError(
            f"Manifest repo_id {repo_id!r} does not match the AQA server profile "
            f"{server.model_path!r} for {model_key}"
        )

    model_root = os.environ.get("LHM_MODEL_ROOT")
    if not model_root:
        return repo_id, repo_id
    provenance_path = Path(model_root) / "MODEL_PROVENANCE.json"
    if not provenance_path.is_file():
        raise RuntimeError(f"Missing model provenance: {provenance_path}")
    provenance = load_json(provenance_path)
    record = provenance.get("models", {}).get(model_key)
    if not isinstance(record, dict):
        raise RuntimeError(f"Model provenance has no record for {model_key}")
    if record.get("repo_id") != repo_id:
        raise RuntimeError(f"Prefetched repo ID does not match manifest for {model_key}")
    if record.get("revision") != revision:
        raise RuntimeError(
            f"Prefetched revision {record.get('revision')!r} does not match manifest "
            f"revision {revision!r} for {model_key}"
        )
    local_dir = Path(str(record.get("local_dir", "")))
    if not local_dir.is_dir():
        raise RuntimeError(f"Prefetched snapshot is missing: {local_dir}")
    return str(local_dir), repo_id


def vllm_args(manifest: dict, project_root: Path, port: int) -> list[str]:
    _add_aqa_to_path(project_root)
    from experiment.server import get_server_config

    model_name = manifest["bundle"]["model"]
    server = get_server_config(model_name)
    model_artifact, served_model_name = _resolve_model_artifact(manifest, server)
    serving = manifest["serving"]
    if serving["gpus_per_job"] != 1 or serving["tensor_parallel_size"] != 1:
        raise RuntimeError("The current Slurm policy permits exactly one GPU per vLLM job")

    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_artifact,
        "--served-model-name",
        served_model_name,
        "--host",
        serving.get("host", "127.0.0.1"),
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(serving["gpu_memory_utilization"]),
        "--max-model-len",
        str(serving["max_model_len"]),
    ]
    if serving.get("max_num_seqs") is not None:
        args.extend(["--max-num-seqs", str(serving["max_num_seqs"])])
    if server.reasoning_parser:
        args.extend(["--reasoning-parser", server.reasoning_parser])
    revision = manifest["model"].get("revision")
    if revision and model_artifact == served_model_name:
        args.extend(["--revision", revision])
    extra_flags = list(server.extra_flags)
    if serving.get("enable_prefix_caching") and "--enable-prefix-caching" not in extra_flags:
        extra_flags.append("--enable-prefix-caching")
    args.extend(extra_flags)
    return args


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--command-record",
        type=Path,
        help="Optional provenance file written immediately before exec.",
    )
    args = parser.parse_args()
    manifest = load_json(args.manifest)
    command = vllm_args(manifest, args.project_root.resolve(), args.port)
    environment = vllm_environment(manifest)
    if args.command_record:
        atomic_write_json(
            args.command_record,
            {"argv": command, "environment": environment, "port": args.port},
        )
    os.environ.update(environment)
    os.execv(command[0], command)
    return 1  # pragma: no cover - os.execv does not return on success.


if __name__ == "__main__":
    raise SystemExit(main())
