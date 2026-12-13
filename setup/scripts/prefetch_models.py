#!/usr/bin/env python3
"""Download study models as immutable local Hugging Face snapshots."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def merge_provenance(
    output: Path, model_root: Path, records: dict[str, dict[str, str]]
) -> dict[str, object]:
    """Add or refresh selected models without discarding prior snapshots."""
    models: dict[str, dict[str, str]] = {}
    if output.is_file():
        existing = json.loads(output.read_text(encoding="utf-8"))
        existing_models = existing.get("models", {})
        if not isinstance(existing_models, dict):
            raise ValueError(f"Invalid models mapping in existing provenance: {output}")
        models.update(existing_models)
    models.update(records)
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "models": models,
        "model_root": str(model_root),
    }


def model_registry(project_root: Path, names: list[str]) -> dict[str, str]:
    aqa_root = project_root / "AQA-Bench"
    if not aqa_root.is_dir():
        raise ValueError(f"PROJECT_ROOT must contain AQA-Bench: {project_root}")
    sys.path.insert(0, str(aqa_root))
    from experiment.server import get_server_config

    return {name: get_server_config(name).model_path for name in names}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        type=Path,
        help="Frozen protocol whose repo IDs and revisions are enforced for real downloads.",
    )
    parser.add_argument(
        "--models", nargs="+", default=["qwen3_17b", "qwen35_2b", "qwen35_4b", "gemma4_e4b"]
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is missing from the selected Python environment") from exc

    registry = model_registry(args.project_root.resolve(), args.models)
    protocol = None
    if args.protocol:
        protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
        if not isinstance(protocol, dict):
            parser.error("--protocol must contain a YAML mapping")
    model_root = args.model_root.resolve()
    api = HfApi()
    records: dict[str, dict[str, str]] = {}
    for name, repo_id in registry.items():
        pinned_revision = None
        if protocol is not None:
            profile = protocol.get("model_profiles", {}).get(name)
            if not isinstance(profile, dict):
                parser.error(f"Protocol has no model profile for {name}")
            if profile.get("repo_id") != repo_id:
                parser.error(
                    f"Protocol repo ID {profile.get('repo_id')!r} does not match {repo_id!r} for {name}"
                )
            pinned_revision = profile.get("revision")
        if not args.dry_run and not pinned_revision:
            parser.error(
                f"Protocol revision for {name} is not pinned; resolve it with --dry-run first"
            )
        try:
            resolved_head = api.model_info(repo_id).sha
        except Exception as exc:
            raise SystemExit(
                f"Cannot resolve {repo_id}: {exc}\n"
                "For gated models, accept the model license and provide an HF token through "
                "HF_TOKEN or HF_TOKEN_FILE; do not put tokens in this script."
            ) from exc
        revision = pinned_revision or resolved_head
        if pinned_revision and resolved_head != pinned_revision:
            print(
                f"NOTICE: {repo_id} repository head is now {resolved_head}; "
                f"downloading pinned revision {pinned_revision}.",
                flush=True,
            )
        cache_dir = model_root / "hub"
        print(f"{name}: {repo_id}@{revision} -> Hugging Face cache {cache_dir}", flush=True)
        if not args.dry_run:
            local_dir = snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
        else:
            local_dir = cache_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
        records[name] = {"repo_id": repo_id, "revision": revision, "local_dir": str(local_dir)}

    output = model_root / "MODEL_PROVENANCE.json"
    payload = merge_provenance(output, model_root, records)
    if args.dry_run:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        atomic_write_json(output, payload)
        print(f"Wrote immutable model provenance: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
