"""Preparation, execution status, and validation for sampled judge campaigns."""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from argparse import Namespace
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from setup.llm_judge.agy_runner import (
    PROMPT_PATH,
    execute_prepared,
    prepare_trajectory,
    verify_frozen_contract,
)
from setup.llm_judge.sampling import SAMPLE_SCHEMA, sha256_file
from setup.llm_judge.schemas import validate_judgment
from setup.manifest import atomic_write_json
from setup.llm_judge.repeat_selection import DEFAULT_REPEAT_SEED, select_repeat_ids


FORBIDDEN_JUDGE_KEYS = {
    "model",
    "model_name",
    "model_short",
    "condition",
    "injection_condition",
    "history_policy",
    "source",
    "source_file",
    "metric",
    "objective",
}

RETRY_ARTIFACTS = (
    "agy_stdout.ndjson",
    "agy_stderr.log",
    "provenance.json",
    "attempt_status.json",
)

QUOTA_MARKERS = (
    "5-hour limit",
    "5 hour limit",
    "five-hour limit",
    "usage limit",
    "quota exceeded",
    "quota exhausted",
    "resource_exhausted",
    "rate limit exceeded",
    "too many requests",
)

TRANSIENT_AGY_MARKERS = (
    # AGY can temporarily omit a still-supported model from its local catalog.
    # Keep the frozen judge model and retry rather than silently switching it.
    "not recognized as a known model or custom model in settings",
    "authentication failed or timed out",
    "tls: failed to verify certificate",
    "x509: certificate is valid for localhost",
    "connection reset by peer",
    "network is unreachable",
    "temporary failure in name resolution",
    "deadline exceeded",
    "there was a network issue connecting to the server",
    "server misbehaving",
)


def _archive_timeout(output_dir: Path, retry_number: int) -> Path:
    """Keep each timed-out call's audit files before the next call overwrites them."""
    archive_dir = output_dir / "timeout_retries" / f"retry_{retry_number:03d}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for name in RETRY_ARTIFACTS:
        source = output_dir / name
        if source.is_file():
            shutil.copy2(source, archive_dir / name)
    return archive_dir


def _agy_diagnostic(output_dir: Path) -> str:
    """Read retained AGY output to classify a failed call."""
    diagnostic = ""
    for name in ("agy_stderr.log", "agy_stdout.ndjson"):
        path = output_dir / name
        if path.is_file():
            diagnostic += "\n" + path.read_text(encoding="utf-8", errors="replace")
    return diagnostic.lower()


def _quota_exhausted(output_dir: Path) -> bool:
    return any(marker in _agy_diagnostic(output_dir) for marker in QUOTA_MARKERS)


def _transient_agy_error(output_dir: Path) -> bool:
    return any(marker in _agy_diagnostic(output_dir) for marker in TRANSIENT_AGY_MARKERS)


def load_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != SAMPLE_SCHEMA:
        raise ValueError(f"Not an {SAMPLE_SCHEMA} manifest: {path}")
    return value


def _find_forbidden(value: Any, location: str = "") -> list[str]:
    errors: list[str] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            here = f"{location}.{key}" if location else key
            if key in FORBIDDEN_JUDGE_KEYS:
                errors.append(here)
            errors.extend(_find_forbidden(nested, here))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            errors.extend(_find_forbidden(nested, f"{location}[{index}]"))
    return errors


def prepare_campaign(manifest_path: Path, results_root: Path, campaign_dir: Path) -> dict[str, Any]:
    verify_frozen_contract()
    manifest = load_manifest(manifest_path)
    results_root = results_root.resolve()
    packages_dir = campaign_dir.resolve() / "packages"
    packages_dir.mkdir(parents=True, exist_ok=True)
    rubric = PROMPT_PATH.read_text(encoding="utf-8")
    package_records: dict[str, dict[str, Any]] = {}
    entries_by_source: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["trajectories"]:
        entries_by_source.setdefault(entry["source"], []).append(entry)
    total_packages = len(manifest["trajectories"])
    prepared_packages = 0
    print(
        f"Preparing {total_packages:,} blinded packages from "
        f"{len(entries_by_source):,} result files.",
        flush=True,
    )
    for source_number, (relative_source, entries) in enumerate(
        sorted(entries_by_source.items()), 1
    ):
        source = results_root / relative_source
        if not source.is_file():
            raise FileNotFoundError(source)
        source_hash = sha256_file(source)
        if any(source_hash != entry["source_sha256"] for entry in entries):
            raise ValueError(f"Source hash changed after sampling: {source}")
        source_payload = json.loads(source.read_text(encoding="utf-8"))
        for entry in entries:
            judge_input, objective = prepare_trajectory(
                source,
                entry["trajectory_index"],
                result=source_payload,
                source_sha256=source_hash,
            )
            # The public ID is seed-bound and independent of local path names.
            judge_input["trajectory_id"] = entry["blind_id"]
            objective["trajectory_id"] = entry["blind_id"]
            forbidden = _find_forbidden(judge_input)
            if forbidden:
                raise ValueError(f"Treatment metadata leaked into {entry['blind_id']}: {forbidden}")
            objective["cell"] = {
                key: entry[key]
                for key in ("model", "task", "difficulty", "condition", "history_policy")
            }
            package_dir = packages_dir / entry["blind_id"]
            package_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(package_dir / "judge_input.json", judge_input)
            atomic_write_json(package_dir / "objective_metrics.withheld.json", objective)
            submitted = rubric + "\n\nNORMALIZED TRAJECTORY\n" + json.dumps(
                judge_input, ensure_ascii=False, indent=2
            )
            (package_dir / "submitted_prompt.txt").write_text(submitted, encoding="utf-8")
            package_records[entry["blind_id"]] = {
                "blind_id": entry["blind_id"],
                "package": f"packages/{entry['blind_id']}",
                "prompt_sha256": sha256_file(package_dir / "submitted_prompt.txt"),
            }
            prepared_packages += 1
        print(
            f"Prepared {prepared_packages:,}/{total_packages:,} packages "
            f"from {source_number}/{len(entries_by_source)} result files.",
            flush=True,
        )
    index = [package_records[entry["blind_id"]] for entry in manifest["trajectories"]]
    atomic_write_json(
        campaign_dir / "campaign.json",
        {
            "schema_version": "llm_judge_campaign",
            "sample_manifest": str(manifest_path.resolve()),
            "sample_manifest_sha256": sha256_file(manifest_path),
            "rubric_sha256": sha256_file(PROMPT_PATH),
            "package_count": len(index),
            "packages": index,
        },
    )
    return {"packages": len(index), "campaign_dir": str(campaign_dir.resolve())}


def campaign_status(campaign_dir: Path) -> dict[str, Any]:
    campaign = json.loads((campaign_dir / "campaign.json").read_text(encoding="utf-8"))
    counts = Counter()
    for item in campaign["packages"]:
        root = campaign_dir / "judgments" / item["blind_id"]
        attempts = sorted(root.glob("attempt_*")) if root.exists() else []
        if any((attempt / "judgment.json").is_file() for attempt in attempts):
            counts["complete"] += 1
        elif attempts:
            latest = attempts[-1]
            status_path = latest / "attempt_status.json"
            if status_path.is_file():
                state = json.loads(status_path.read_text(encoding="utf-8")).get("state")
            else:
                marker = latest / "submitted_prompt.txt"
                age = datetime.now(timezone.utc).timestamp() - marker.stat().st_mtime
                state = "running" if age < 20 * 60 else "stale_or_failed"
            counts[
                state if state in {"running", "waiting_for_quota", "waiting_for_connection", "failed"}
                else "stale_or_failed"
            ] += 1
        else:
            counts["pending"] += 1
    total = campaign["package_count"]
    repeat_ids = select_repeat_ids(
        (item["blind_id"] for item in campaign["packages"]),
        fraction=0.10,
        seed=DEFAULT_REPEAT_SEED,
    )
    repeat_counts = Counter()
    latest_repeat_update = None
    for blind_id in repeat_ids:
        attempt = campaign_dir / "judgments" / blind_id / "attempt_002"
        if (attempt / "judgment.json").is_file():
            repeat_counts["complete"] += 1
        elif (attempt / "attempt_status.json").is_file():
            status_path = attempt / "attempt_status.json"
            state = json.loads(status_path.read_text(encoding="utf-8")).get("state")
            repeat_counts[
                state if state in {"running", "waiting_for_quota", "waiting_for_connection", "failed"}
                else "stale_or_incomplete"
            ] += 1
        elif attempt.exists():
            repeat_counts["stale_or_incomplete"] += 1
        else:
            repeat_counts["pending"] += 1
        activity = (
            attempt / "judgment.json" if (attempt / "judgment.json").is_file()
            else attempt / "attempt_status.json"
        )
        if activity.is_file():
            updated = activity.stat().st_mtime
            if latest_repeat_update is None or updated > latest_repeat_update:
                latest_repeat_update = updated
    repeat_total = len(repeat_ids)
    return {
        "total": total,
        "complete": counts["complete"],
        "running": counts["running"],
        "waiting_for_quota": counts["waiting_for_quota"],
        "waiting_for_connection": counts["waiting_for_connection"],
        "failed": counts["failed"],
        "stale_or_incomplete": counts["stale_or_failed"],
        "pending": counts["pending"],
        "percent_complete": round(100 * counts["complete"] / total, 2) if total else 0.0,
        "repeat": {
            "total": repeat_total,
            "complete": repeat_counts["complete"],
            "running": repeat_counts["running"],
            "waiting_for_quota": repeat_counts["waiting_for_quota"],
            "waiting_for_connection": repeat_counts["waiting_for_connection"],
            "failed": repeat_counts["failed"],
            "stale_or_incomplete": repeat_counts["stale_or_incomplete"],
            "pending": repeat_counts["pending"],
            "percent_complete": round(100 * repeat_counts["complete"] / repeat_total, 2)
            if repeat_total else 0.0,
            "last_activity_utc": datetime.fromtimestamp(latest_repeat_update, timezone.utc).isoformat()
            if latest_repeat_update is not None else None,
        },
    }


def run_campaign(
    campaign_dir: Path,
    *,
    model: str,
    agy: str,
    timeout: str,
    effort: str | None,
    limit: int | None,
    repeat_pass: bool,
    repeat_fraction: float,
    repeat_seed: int = DEFAULT_REPEAT_SEED,
    timeout_retries: int = 3,
    retry_delay: float = 5.0,
    workers: int = 1,
    cell_filters: dict[str, str | None],
) -> dict[str, Any]:
    """Run independent prepared packages with bounded parallelism and resume markers."""
    if not 0 <= repeat_fraction <= 1:
        raise ValueError("repeat_fraction must be in [0, 1]")
    if timeout_retries < 0:
        raise ValueError("timeout_retries must be non-negative")
    if retry_delay < 0:
        raise ValueError("retry_delay must be non-negative")
    if workers < 1:
        raise ValueError("workers must be at least one")
    campaign = json.loads((campaign_dir / "campaign.json").read_text(encoding="utf-8"))
    selected = campaign["packages"]
    if any(cell_filters.values()):
        filtered = []
        for row in selected:
            objective = json.loads(
                (
                    campaign_dir
                    / row["package"]
                    / "objective_metrics.withheld.json"
                ).read_text(encoding="utf-8")
            )
            cell = objective["cell"]
            if all(value is None or cell[key] == value for key, value in cell_filters.items()):
                filtered.append(row)
        selected = filtered
        if not selected:
            raise ValueError(f"No prepared packages match filters: {cell_filters}")
    if repeat_pass:
        repeat_ids = select_repeat_ids(
            (row["blind_id"] for row in selected),
            fraction=repeat_fraction,
            seed=repeat_seed,
        )
        selected = [row for row in selected if row["blind_id"] in repeat_ids]
        missing_primary = [
            row["blind_id"]
            for row in selected
            if not (
                campaign_dir
                / "judgments"
                / row["blind_id"]
                / "attempt_001"
                / "judgment.json"
            ).is_file()
        ]
        if missing_primary:
            raise ValueError(
                f"Repeat pass requires completed primary judgments; missing {len(missing_primary)}"
            )
    target_attempt = 2 if repeat_pass else 1
    already_complete: list[dict[str, Any]] = []
    unfinished: list[dict[str, Any]] = []
    for item in selected:
        judgment_path = (
            campaign_dir
            / "judgments"
            / item["blind_id"]
            / f"attempt_{target_attempt:03d}"
            / "judgment.json"
        )
        (already_complete if judgment_path.is_file() else unfinished).append(item)

    print(
        f"Resume plan: {len(unfinished)} unfinished; "
        f"{len(already_complete)} already complete and skipped.",
        flush=True,
    )
    if not unfinished:
        return {
            "state": "nothing_to_run",
            "attempted": 0,
            "completed": 0,
            "skipped": len(already_complete),
            "eligible": len(selected),
            "unfinished": 0,
            "repeat_pass": repeat_pass,
            "cell_filters": {
                key: value for key, value in cell_filters.items() if value is not None
            },
        }

    skipped = len(already_complete)

    def run_item(pending_position: int, item: dict[str, Any]) -> dict[str, Any]:
        blind_id = item["blind_id"]
        package_dir = campaign_dir / item["package"]
        objective = json.loads(
            (package_dir / "objective_metrics.withheld.json").read_text(encoding="utf-8")
        )
        judge_input = json.loads((package_dir / "judge_input.json").read_text(encoding="utf-8"))
        submitted_prompt = (package_dir / "submitted_prompt.txt").read_text(encoding="utf-8")
        judgment_root = campaign_dir / "judgments" / blind_id
        output_dir = judgment_root / f"attempt_{target_attempt:03d}"
        args = Namespace(
            model=model,
            effort=effort,
            agy=agy,
            timeout=timeout,
        )
        atomic_write_json(
            output_dir / "attempt_status.json",
            {
                "state": "running",
                "blind_id": blind_id,
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "position_in_unfinished_batch": pending_position,
                "unfinished_at_start": len(unfinished),
                "eligible": len(selected),
            },
        )
        print(
            f"[{pending_position}/{len(unfinished)} pending] judging {blind_id} "
            f"(new call {pending_position}{f' of {limit}' if limit is not None else ''})",
            flush=True,
        )
        timeout_retry = 0
        transport_retry = 0
        while True:
            return_code = execute_prepared(
                args, judge_input, objective, submitted_prompt, output_dir
            )
            if return_code == 124 and timeout_retry < timeout_retries:
                timeout_retry += 1
                archive_dir = _archive_timeout(output_dir, timeout_retry)
                cause = "timeout"
                retry_number = timeout_retry
            elif return_code and _transient_agy_error(output_dir) and transport_retry < timeout_retries:
                transport_retry += 1
                archive_dir = output_dir / "transient_retries" / f"retry_{transport_retry:03d}"
                archive_dir.mkdir(parents=True, exist_ok=True)
                for name in RETRY_ARTIFACTS:
                    source = output_dir / name
                    if source.is_file():
                        shutil.copy2(source, archive_dir / name)
                cause = "transient AGY connection error"
                retry_number = transport_retry
            else:
                break
            print(
                f"AGY {cause} for {blind_id}; automatic retry "
                f"{retry_number}/{timeout_retries} after {retry_delay:g}s "
                f"(saved failed call in {archive_dir}).",
                flush=True,
            )
            atomic_write_json(
                output_dir / "attempt_status.json",
                {
                    "state": "retrying_after_agy_error",
                    "blind_id": blind_id,
                    "timeout_retry": timeout_retry,
                    "transport_retry": transport_retry,
                    "timeout_retries": timeout_retries,
                    "retry_delay_seconds": retry_delay,
                },
            )
            if retry_delay:
                time.sleep(retry_delay)
        wait_reason = (
            "quota_exhausted" if return_code and _quota_exhausted(output_dir)
            else "transient_unavailable" if return_code and _transient_agy_error(output_dir)
            else None
        )
        if wait_reason:
            quota_checks = output_dir / "quota_checks"
            check_number = len(list(quota_checks.glob("check_*"))) + 1
            archive_dir = quota_checks / f"check_{check_number:03d}"
            archive_dir.mkdir(parents=True, exist_ok=True)
            for name in RETRY_ARTIFACTS:
                source = output_dir / name
                if source.is_file():
                    shutil.copy2(source, archive_dir / name)
            atomic_write_json(
                output_dir / "attempt_status.json",
                {
                    "state": "waiting_for_quota" if wait_reason == "quota_exhausted" else "waiting_for_connection",
                    "blind_id": blind_id,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "return_code": return_code,
                    "quota_check": check_number,
                },
            )
            return {
                "state": wait_reason,
                "blind_id": blind_id,
                "return_code": return_code,
                "quota_check": check_number,
            }
        if return_code:
            atomic_write_json(
                output_dir / "attempt_status.json",
                {
                    "state": "failed",
                    "blind_id": blind_id,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "return_code": return_code,
                },
            )
            return {
                "state": "stopped_on_error",
                "blind_id": blind_id,
                "return_code": return_code,
            }
        atomic_write_json(
            output_dir / "attempt_status.json",
            {
                "state": "complete",
                "blind_id": blind_id,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "return_code": 0,
            },
        )
        return {"state": "complete", "blind_id": blind_id}

    attempted = completed = 0
    error: dict[str, Any] | None = None
    work = iter(enumerate(unfinished, 1))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        in_flight = set()

        def submit_next() -> bool:
            nonlocal attempted
            if limit is not None and attempted >= limit:
                return False
            try:
                position, item = next(work)
            except StopIteration:
                return False
            in_flight.add(executor.submit(run_item, position, item))
            attempted += 1
            return True

        for _ in range(workers):
            if not submit_next():
                break
        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                if result["state"] == "complete":
                    completed += 1
                    print(
                        f"[{skipped + completed:,}/{len(selected):,}] complete "
                        f"{result['blind_id']}",
                        flush=True,
                    )
                elif error is None:
                    error = result
            if error is None:
                for _ in done:
                    submit_next()
    if error is not None:
        return {**error, "attempted": attempted, "completed": completed, "skipped": skipped}
    return {
        "state": "complete_for_requested_range",
        "attempted": attempted,
        "completed": completed,
        "skipped": skipped,
        "eligible": len(selected),
        "unfinished_at_start": len(unfinished),
        "repeat_pass": repeat_pass,
        "cell_filters": {key: value for key, value in cell_filters.items() if value is not None},
    }


def validate_campaign(campaign_dir: Path) -> list[str]:
    errors: list[str] = []
    campaign_path = campaign_dir / "campaign.json"
    if not campaign_path.is_file():
        return [f"missing {campaign_path}"]
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    seen = set()
    for item in campaign.get("packages", []):
        blind_id = item["blind_id"]
        if blind_id in seen:
            errors.append(f"duplicate blind_id: {blind_id}")
        seen.add(blind_id)
        package_dir = campaign_dir / item["package"]
        input_path = package_dir / "judge_input.json"
        withheld_path = package_dir / "objective_metrics.withheld.json"
        prompt_path = package_dir / "submitted_prompt.txt"
        for required in (input_path, withheld_path, prompt_path):
            if not required.is_file():
                errors.append(f"missing {required}")
        if input_path.is_file():
            value = json.loads(input_path.read_text(encoding="utf-8"))
            leaks = _find_forbidden(value)
            errors.extend(f"{input_path}: leaked key {key}" for key in leaks)
            if value.get("trajectory_id") != blind_id:
                errors.append(f"{input_path}: trajectory_id mismatch")
        if prompt_path.is_file() and sha256_file(prompt_path) != item["prompt_sha256"]:
            errors.append(f"prompt hash mismatch: {prompt_path}")
        judgment_root = campaign_dir / "judgments" / blind_id
        for judgment_path in judgment_root.glob("attempt_*/judgment.json"):
            judgment = json.loads(judgment_path.read_text(encoding="utf-8"))
            errors.extend(f"{judgment_path}: {error}" for error in validate_judgment(judgment))
            if judgment.get("trajectory_id") != blind_id:
                errors.append(f"{judgment_path}: trajectory_id mismatch")
    if len(seen) != campaign.get("package_count"):
        errors.append("campaign package_count does not match package index")
    return errors
