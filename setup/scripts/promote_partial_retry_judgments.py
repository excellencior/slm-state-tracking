"""Reuse exact matching partial judgments in the completed retry campaign."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from setup.llm_judge.agy_runner import (
    DEFAULT_MODEL,
    FROZEN_PROMPT_SHA256,
    FROZEN_SCHEMA_SHA256,
)
from setup.llm_judge.pipeline import validate_campaign
from setup.llm_judge.repeat_selection import select_repeat_ids
from setup.manifest import fingerprint


def promote(partial_dir: Path, final_dir: Path) -> int:
    partial = json.loads((partial_dir / "campaign.json").read_text())
    final = json.loads((final_dir / "campaign.json").read_text())
    partial_by_id = {item["blind_id"]: item for item in partial["packages"]}
    final_by_id = {item["blind_id"]: item for item in final["packages"]}
    missing = set(partial_by_id) - set(final_by_id)
    if missing:
        raise ValueError(f"{len(missing)} partial blind IDs are absent from final sample; refusing promotion")
    for blind_id, item in partial_by_id.items():
        if item["prompt_sha256"] != final_by_id[blind_id]["prompt_sha256"]:
            raise ValueError(f"Prepared prompt changed for {blind_id}; refusing promotion")

    copied = 0
    repeat_ids = select_repeat_ids(final_by_id)
    repeated = 0
    for blind_id, item in partial_by_id.items():
        for attempt in (1, 2):
            if attempt == 2 and blind_id not in repeat_ids:
                continue
            source = partial_dir / "judgments" / blind_id / f"attempt_{attempt:03d}"
            if not (source / "judgment.json").is_file():
                continue
            provenance = json.loads((source / "provenance.json").read_text())
            expected = {
                "judge_model": DEFAULT_MODEL,
                "rubric_sha256": FROZEN_PROMPT_SHA256,
                "schema_sha256": FROZEN_SCHEMA_SHA256,
                # AGY provenance hashes the prompt as canonical JSON; campaign
                # package indices hash the raw text file bytes.
                "prompt_sha256": fingerprint(
                    (partial_dir / item["package"] / "submitted_prompt.txt").read_text()
                ),
            }
            if any(provenance.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Judge provenance mismatch for {blind_id}; refusing promotion")
            target = final_dir / "judgments" / blind_id / f"attempt_{attempt:03d}"
            if target.exists():
                if (target / "judgment.json").is_file():
                    continue
                raise FileExistsError(f"Incomplete final judgment directory: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target)
            if attempt == 1:
                copied += 1
            else:
                repeated += 1
    errors = validate_campaign(final_dir)
    if errors:
        raise ValueError("Final campaign failed validation after promotion: " + "; ".join(errors))
    print(f"Promoted {copied} primary judgments and {repeated} eligible repeats into final campaign")
    return copied


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partial_dir", type=Path)
    parser.add_argument("final_dir", type=Path)
    args = parser.parse_args()
    promote(args.partial_dir, args.final_dir)
