"""Join completed blinded judgments with withheld outcomes and summarize them.

The campaign remains immutable. Every file written here is a derived artifact
that can be regenerated from the campaign directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from setup.llm_judge.schemas import DIMENSIONS, FAILURE_LABELS, validate_judgment
from setup.llm_judge.sampling import sha256_file
from setup.manifest import fingerprint
from setup.llm_judge.repeat_selection import DEFAULT_REPEAT_SEED, select_repeat_ids


CELL_KEYS = ("model", "task", "difficulty", "condition", "history_policy")
PAIR_KEYS = ("task", "difficulty", "dataset_index")
CONDITION_LABELS = {
    "raw": "RAW",
    "prose_state_reminder_psr": "PSR",
    "structured_state_reminder_ssr": "SSR",
    "state_report_verification_and_correction_srvc": "SRVC",
    "raw_anchor": "Raw anchor",
    "oracle_anchor": "Oracle anchor",
    "free_history": "Free memory + history",
    "free_memory_only": "Free memory only",
    "fixed_history": "Fixed memory + history",
    "fixed_memory_only": "Fixed memory only",
    "model_memory_injection": "Model-managed memory + history",
    "model_memory_only": "Model-managed memory only",
}
HISTORY_LABELS = {
    "retain": "Retain",
    "clear_injection": "Clear injection",
    "no_history": "No history",
    "memory_only": "Memory only",
}
OBJECTIVE_METRICS = (
    "completion",
    "traversal_correctness",
    "valid_move_rate",
    "invalid_action_attempts",
    "format_failures",
    "recoveries_after_error",
    "recovery_rate",
    "context_exhaustions",
    "error_streaks",
    "rounds",
    "valid_moves",
    "min_decov",
    "sum_decov",
)
CONTRAST_METRICS = tuple(DIMENSIONS) + (
    "judge_score_mean",
    "objective_completion",
    "objective_traversal_correctness",
    "objective_valid_move_rate",
    "objective_invalid_action_attempts",
    "objective_format_failures",
    "objective_recovery_rate",
    "objective_context_exhaustions",
)
LOWER_IS_BETTER = {
    "objective_invalid_action_attempts",
    "objective_format_failures",
    "objective_context_exhaustions",
}


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    _atomic_text(
        path,
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows),
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str] | None = None) -> None:
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def _sample_sd(values: Sequence[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def _round(value: Any, digits: int = 6) -> Any:
    return round(value, digits) if isinstance(value, float) else value


def _numeric(rows: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    return [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]


def _summarize_numeric(rows: Sequence[Mapping[str, Any]], key: str, prefix: str) -> dict[str, Any]:
    values = _numeric(rows, key)
    return {
        f"{prefix}_n": len(values),
        f"{prefix}_null_n": len(rows) - len(values),
        f"{prefix}_mean": _round(_mean(values)),
        f"{prefix}_sd": _round(_sample_sd(values)),
        f"{prefix}_median": _round(_median(values)),
        f"{prefix}_min": _round(min(values)) if values else None,
        f"{prefix}_max": _round(max(values)) if values else None,
    }


def _attempt(campaign_dir: Path, blind_id: str, number: int) -> Path:
    return campaign_dir / "judgments" / blind_id / f"attempt_{number:03d}"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_usage(provenance: Mapping[str, Any]) -> Mapping[str, Any]:
    result = provenance.get("agy_result", {})
    return result.get("usage", {}) if isinstance(result, dict) else {}


def _joined_row(
    campaign_dir: Path,
    package_record: Mapping[str, Any],
    sample_entry: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    blind_id = package_record["blind_id"]
    package_dir = campaign_dir / package_record["package"]
    attempt_dir = _attempt(campaign_dir, blind_id, 1)
    errors: list[str] = []
    required = {
        "judge_input": package_dir / "judge_input.json",
        "objective": package_dir / "objective_metrics.withheld.json",
        "submitted_prompt": package_dir / "submitted_prompt.txt",
        "judgment": attempt_dir / "judgment.json",
        "provenance": attempt_dir / "provenance.json",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        return {}, [f"{blind_id}: missing {path}" for path in missing]

    judge_input = _load_json(required["judge_input"])
    objective = _load_json(required["objective"])
    judgment = _load_json(required["judgment"])
    provenance = _load_json(required["provenance"])
    attempt_status_path = attempt_dir / "attempt_status.json"
    attempt_status = _load_json(attempt_status_path) if attempt_status_path.is_file() else None
    errors.extend(f"{blind_id}: {error}" for error in validate_judgment(judgment))
    for label, payload in (
        ("input", judge_input),
        ("objective", objective),
        ("judgment", judgment),
        ("provenance", provenance),
    ):
        if payload.get("trajectory_id") != blind_id:
            errors.append(f"{blind_id}: {label} trajectory_id mismatch")
    turn_count = judge_input.get("turn_count")
    if not isinstance(turn_count, int) or turn_count < 1:
        errors.append(f"{blind_id}: invalid turn_count")
        turn_count = 0
    for turn in judgment.get("evidence_turns", []):
        if turn >= turn_count:
            errors.append(f"{blind_id}: evidence turn {turn} outside 0..{turn_count - 1}")
    first_failure = judgment.get("first_reasoning_failure_turn")
    if first_failure is not None and first_failure >= turn_count:
        errors.append(f"{blind_id}: first failure turn outside trajectory")

    cell = objective.get("cell", {})
    for key in CELL_KEYS:
        if cell.get(key) != sample_entry.get(key):
            errors.append(f"{blind_id}: {key} differs between sample and withheld metadata")
    if objective.get("dataset_index") != sample_entry.get("dataset_index"):
        errors.append(f"{blind_id}: dataset_index differs between sample and withheld metadata")
    if objective.get("source_sha256") != sample_entry.get("source_sha256"):
        errors.append(f"{blind_id}: source hash differs between sample and withheld metadata")
    prompt_hash = sha256_file(required["submitted_prompt"])
    if prompt_hash != package_record.get("prompt_sha256"):
        errors.append(f"{blind_id}: submitted prompt differs from campaign hash")
    prompt_fingerprint = fingerprint(required["submitted_prompt"].read_text(encoding="utf-8"))
    if prompt_fingerprint != provenance.get("prompt_sha256"):
        errors.append(f"{blind_id}: submitted prompt differs from provenance fingerprint")
    if provenance.get("return_code") != 0:
        errors.append(f"{blind_id}: nonzero judge return code in provenance")
    agy_result = provenance.get("agy_result", {})
    accepted_terminal_error = provenance.get(
        "accepted_valid_structured_output_after_terminal_error"
    ) is True
    if not isinstance(agy_result, dict) or (
        agy_result.get("status") != "SUCCESS" and not accepted_terminal_error
    ):
        errors.append(f"{blind_id}: provenance does not record AGY success")
    if attempt_status is not None and (
        attempt_status.get("state") != "complete" or attempt_status.get("return_code") != 0
    ):
        errors.append(f"{blind_id}: attempt status is not a successful completion")

    scores = judgment.get("scores", {})
    available_scores = [scores.get(key) for key in DIMENSIONS if scores.get(key) is not None]
    metric = objective.get("metric", {})
    objective_detail = objective.get("objective", {})
    usage = _extract_usage(provenance)
    row: dict[str, Any] = {
        "trajectory_id": blind_id,
        **{key: cell.get(key) for key in CELL_KEYS},
        "condition_label": CONDITION_LABELS.get(cell.get("condition"), cell.get("condition")),
        "history_policy_label": HISTORY_LABELS.get(
            cell.get("history_policy"), cell.get("history_policy")
        ),
        "dataset_index": objective.get("dataset_index"),
        "case_selection": sample_entry.get("case_selection"),
        "trajectory_index": objective.get("trajectory_index"),
        "source_file": objective.get("source_file"),
        "source_sha256": objective.get("source_sha256"),
        "turn_count": turn_count,
        **{key: scores.get(key) for key in DIMENSIONS},
        "judge_score_mean": _round(_mean([float(value) for value in available_scores])),
        "judge_score_null_count": len(DIMENSIONS) - len(available_scores),
        "dominant_failure": judgment.get("dominant_failure"),
        "first_reasoning_failure_turn": first_failure,
        "first_reasoning_failure_fraction": (
            _round(first_failure / turn_count) if first_failure is not None and turn_count else None
        ),
        "evidence_turns": json.dumps(judgment.get("evidence_turns", [])),
        "evidence_turn_count": len(judgment.get("evidence_turns", [])),
        "judge_confidence": judgment.get("confidence"),
        "judge_rationale": judgment.get("rationale"),
        "objective_failure_type": objective_detail.get("failure_type"),
        "objective_completed": objective_detail.get("completed"),
        "judge_model": provenance.get("judge_model"),
        "agy_version": provenance.get("agy_version"),
        "judge_elapsed_seconds": provenance.get("elapsed_seconds"),
        "judge_started_at_utc": provenance.get("started_at_utc"),
        "judge_finished_at_utc": provenance.get("finished_at_utc"),
        "rubric_sha256": provenance.get("rubric_sha256"),
        "schema_sha256": provenance.get("schema_sha256"),
        "submitted_prompt_file_sha256": prompt_hash,
        "provenance_prompt_fingerprint": provenance.get("prompt_sha256"),
        "judge_input_tokens": usage.get("input_tokens"),
        "judge_output_tokens": usage.get("output_tokens"),
        "judge_thinking_tokens": usage.get("thinking_tokens"),
        "judge_cache_read_tokens": usage.get("cache_read_tokens"),
        "judge_total_tokens": usage.get("total_tokens"),
        "attempt_status_present": attempt_status is not None,
    }
    for key in sorted(set(OBJECTIVE_METRICS) | set(metric)):
        row[f"objective_{key}"] = metric.get(key)
    return row, errors


def _cell_summaries(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in CELL_KEYS)].append(row)
    summaries: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        summary: dict[str, Any] = dict(zip(CELL_KEYS, key))
        summary["condition_label"] = CONDITION_LABELS.get(summary["condition"])
        summary["history_policy_label"] = HISTORY_LABELS.get(summary["history_policy"])
        summary["n_trajectories"] = len(group)
        for dimension in (*DIMENSIONS, "judge_score_mean", "judge_confidence"):
            summary.update(_summarize_numeric(group, dimension, dimension))
        summary.update(
            _summarize_numeric(
                group, "first_reasoning_failure_turn", "first_reasoning_failure_turn"
            )
        )
        summary["reasoning_failure_present_n"] = sum(
            row.get("first_reasoning_failure_turn") is not None for row in group
        )
        summary["reasoning_failure_present_rate"] = _round(
            summary["reasoning_failure_present_n"] / len(group)
        )
        for label in sorted(FAILURE_LABELS):
            count = sum(row.get("dominant_failure") == label for row in group)
            summary[f"dominant_failure_{label}_n"] = count
            summary[f"dominant_failure_{label}_rate"] = _round(count / len(group))
        objective_keys = sorted(
            {key for row in group for key in row if key.startswith("objective_")}
            - {"objective_failure_type", "objective_completed"}
        )
        for objective_key in objective_keys:
            values = _numeric(group, objective_key)
            summary[f"{objective_key}_mean"] = _round(_mean(values))
            summary[f"{objective_key}_sd"] = _round(_sample_sd(values))
        summaries.append(summary)
    return summaries


def _failure_distribution(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in CELL_KEYS)].append(row)
    output: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        counts = Counter(row["dominant_failure"] for row in group)
        for label in sorted(FAILURE_LABELS):
            output.append(
                {
                    **dict(zip(CELL_KEYS, key)),
                    "dominant_failure": label,
                    "count": counts[label],
                    "rate": _round(counts[label] / len(group)),
                    "n_trajectories": len(group),
                }
            )
    return output


def _contrast_row(
    treatment: Sequence[Mapping[str, Any]],
    reference: Sequence[Mapping[str, Any]],
    metric: str,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    left = {tuple(row[key] for key in PAIR_KEYS): row for row in treatment}
    right = {tuple(row[key] for key in PAIR_KEYS): row for row in reference}
    shared = sorted(set(left) & set(right))
    pairs = [
        (float(left[key][metric]), float(right[key][metric]))
        for key in shared
        if isinstance(left[key].get(metric), (int, float))
        and isinstance(right[key].get(metric), (int, float))
    ]
    deltas = [treatment_value - reference_value for treatment_value, reference_value in pairs]
    sd = _sample_sd(deltas)
    se = sd / math.sqrt(len(deltas)) if sd is not None and deltas else None
    lower_is_better = metric in LOWER_IS_BETTER
    improved = lambda delta: delta < 0 if lower_is_better else delta > 0
    worsened = lambda delta: delta > 0 if lower_is_better else delta < 0
    return {
        **metadata,
        "metric": metric,
        "direction": "lower_is_better" if lower_is_better else "higher_is_better",
        "n_pairs": len(pairs),
        "treatment_mean": _round(_mean([pair[0] for pair in pairs])),
        "reference_mean": _round(_mean([pair[1] for pair in pairs])),
        "mean_delta_treatment_minus_reference": _round(_mean(deltas)),
        "sd_delta": _round(sd),
        "se_delta": _round(se),
        "normal_approx_ci95_low": _round(_mean(deltas) - 1.96 * se)
        if deltas and se is not None
        else None,
        "normal_approx_ci95_high": _round(_mean(deltas) + 1.96 * se)
        if deltas and se is not None
        else None,
        "improved_n": sum(improved(delta) for delta in deltas),
        "tied_n": sum(delta == 0 for delta in deltas),
        "worsened_n": sum(worsened(delta) for delta in deltas),
    }


def _condition_contrasts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    keys = ("model", "task", "difficulty", "history_policy", "condition")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    prefixes = sorted({key[:4] for key in groups})
    for prefix in prefixes:
        reference = groups.get((*prefix, "raw"), [])
        for condition in CONDITION_LABELS:
            if condition == "raw" or (*prefix, condition) not in groups:
                continue
            metadata = dict(zip(keys[:4], prefix))
            metadata.update(
                {
                    "treatment_condition": condition,
                    "treatment_condition_label": CONDITION_LABELS[condition],
                    "reference_condition": "raw",
                    "reference_condition_label": "RAW",
                }
            )
            for metric in CONTRAST_METRICS:
                output.append(_contrast_row(groups[(*prefix, condition)], reference, metric, metadata))
    return output


def _history_contrasts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    keys = ("model", "task", "difficulty", "condition", "history_policy")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    prefixes = sorted({key[:4] for key in groups})
    for prefix in prefixes:
        retain = groups.get((*prefix, "retain"), [])
        clear = groups.get((*prefix, "clear_injection"), [])
        metadata = dict(zip(keys[:4], prefix))
        metadata.update(
            {
                "treatment_history": "retain",
                "treatment_history_label": "Retain",
                "reference_history": "clear_injection",
                "reference_history_label": "Clear injection",
            }
        )
        for metric in CONTRAST_METRICS:
            output.append(_contrast_row(retain, clear, metric, metadata))
    return output


def _memory_v2_arm_contrasts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare every memory-v2 arm with retained-history RAW on shared cases."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    keys = ("model", "task", "difficulty", "condition", "history_policy")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    prefixes = sorted({key[:3] for key in groups})
    for prefix in prefixes:
        reference_key = (*prefix, "raw_anchor", "retain")
        reference = groups.get(reference_key, [])
        for treatment_key in sorted(key for key in groups if key[:3] == prefix):
            if treatment_key == reference_key:
                continue
            condition, history = treatment_key[-2:]
            metadata = {
                **dict(zip(keys[:3], prefix)),
                "treatment_condition": condition,
                "treatment_condition_label": CONDITION_LABELS[condition],
                "treatment_history": history,
                "treatment_history_label": HISTORY_LABELS[history],
                "reference_condition": "raw_anchor",
                "reference_condition_label": CONDITION_LABELS["raw_anchor"],
                "reference_history": "retain",
                "reference_history_label": HISTORY_LABELS["retain"],
            }
            for metric in CONTRAST_METRICS:
                output.append(_contrast_row(groups[treatment_key], reference, metric, metadata))
    return output


def _combined_followup_contrasts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare the nine other 32k follow-up arms with retained-history RAW."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    keys = ("model", "task", "difficulty", "condition", "history_policy")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for prefix in sorted({key[:3] for key in groups}):
        reference_key = (*prefix, "raw", "retain")
        reference = groups.get(reference_key, [])
        for treatment_key in sorted(key for key in groups if key[:3] == prefix):
            if treatment_key == reference_key:
                continue
            condition, history = treatment_key[-2:]
            metadata = {
                **dict(zip(keys[:3], prefix)),
                "treatment_condition": condition,
                "treatment_condition_label": CONDITION_LABELS.get(condition, condition),
                "treatment_history": history,
                "treatment_history_label": HISTORY_LABELS[history],
                "reference_condition": "raw",
                "reference_condition_label": CONDITION_LABELS["raw"],
                "reference_history": "retain",
                "reference_history_label": HISTORY_LABELS["retain"],
            }
            for metric in CONTRAST_METRICS:
                output.append(_contrast_row(groups[treatment_key], reference, metric, metadata))
    return output


def _quadratic_weighted_kappa(left: Sequence[int], right: Sequence[int]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    categories = range(1, 6)
    observed = Counter(zip(left, right))
    left_counts = Counter(left)
    right_counts = Counter(right)
    denominator = (len(categories) - 1) ** 2
    observed_weighted = sum(
        ((i - j) ** 2 / denominator) * observed[i, j] for i in categories for j in categories
    ) / len(left)
    expected_weighted = sum(
        ((i - j) ** 2 / denominator)
        * left_counts[i]
        * right_counts[j]
        / (len(left) ** 2)
        for i in categories
        for j in categories
    )
    if expected_weighted == 0:
        return 1.0 if observed_weighted == 0 else None
    return 1.0 - observed_weighted / expected_weighted


def _reliability(campaign_dir: Path, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    primary = {row["trajectory_id"]: row for row in rows}
    repeated: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for blind_id, primary_row in primary.items():
        path = _attempt(campaign_dir, blind_id, 2) / "judgment.json"
        if path.is_file():
            judgment = _load_json(path)
            if validate_judgment(judgment) or judgment.get("trajectory_id") != blind_id:
                continue
            repeated.append((primary_row, judgment))
    output: list[dict[str, Any]] = []
    for dimension in DIMENSIONS:
        pairs = [
            (int(row[dimension]), int(judgment["scores"][dimension]))
            for row, judgment in repeated
            if row.get(dimension) is not None and judgment["scores"].get(dimension) is not None
        ]
        output.append(
            {
                "measure": dimension,
                "n_pairs": len(pairs),
                "exact_agreement": _round(
                    sum(left == right for left, right in pairs) / len(pairs)
                )
                if pairs
                else None,
                "mean_absolute_difference": _round(
                    _mean([abs(left - right) for left, right in pairs])
                ),
                "quadratic_weighted_kappa": _round(
                    _quadratic_weighted_kappa(
                        [left for left, _ in pairs], [right for _, right in pairs]
                    )
                ),
            }
        )
    failure_pairs = [
        (row["dominant_failure"], judgment["dominant_failure"])
        for row, judgment in repeated
    ]
    output.append(
        {
            "measure": "dominant_failure",
            "n_pairs": len(failure_pairs),
            "exact_agreement": _round(
                sum(left == right for left, right in failure_pairs) / len(failure_pairs)
            )
            if failure_pairs
            else None,
            "mean_absolute_difference": None,
            "quadratic_weighted_kappa": None,
        }
    )
    return output


def extract_campaign(campaign_dir: Path, output_dir: Path) -> dict[str, Any]:
    campaign_dir = campaign_dir.resolve()
    output_dir = output_dir.resolve()
    campaign_path = campaign_dir / "campaign.json"
    sample_path = campaign_dir / "sampling_manifest.json"
    if not campaign_path.is_file() or not sample_path.is_file():
        raise FileNotFoundError("campaign.json and sampling_manifest.json are required")
    campaign = _load_json(campaign_path)
    sample = _load_json(sample_path)
    sample_entries = {entry["blind_id"]: entry for entry in sample["trajectories"]}
    errors: list[str] = []
    if len(sample_entries) != len(sample["trajectories"]):
        errors.append("sampling manifest contains duplicate blind IDs")
    if campaign.get("package_count") != len(campaign.get("packages", [])):
        errors.append("campaign package_count does not match package index")
    if set(sample_entries) != {row["blind_id"] for row in campaign.get("packages", [])}:
        errors.append("campaign and sampling manifest blind-ID populations differ")

    rows: list[dict[str, Any]] = []
    for package_record in campaign.get("packages", []):
        blind_id = package_record["blind_id"]
        row, row_errors = _joined_row(campaign_dir, package_record, sample_entries[blind_id])
        errors.extend(row_errors)
        if row:
            rows.append(row)
    rows.sort(key=lambda row: tuple(row[key] for key in CELL_KEYS) + (row["dataset_index"],))

    cell_sets: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for row in rows:
        cell_sets[tuple(row[key] for key in CELL_KEYS)].add(int(row["dataset_index"]))
    strata: dict[tuple[Any, ...], list[set[int]]] = defaultdict(list)
    for cell, dataset_ids in cell_sets.items():
        strata[(cell[1], cell[2])].append(dataset_ids)
    for stratum, populations in strata.items():
        if populations and any(population != populations[0] for population in populations[1:]):
            errors.append(f"unpaired dataset IDs within stratum {stratum}")

    null_counts = {
        dimension: sum(row.get(dimension) is None for row in rows) for dimension in DIMENSIONS
    }
    repeated_ids = [
        blind_id
        for blind_id in sample_entries
        if (_attempt(campaign_dir, blind_id, 2) / "judgment.json").is_file()
    ]
    expected_repeat_ids = sorted(
        select_repeat_ids(sample_entries, fraction=0.10, seed=DEFAULT_REPEAT_SEED)
    )
    provenance_fields = {
        "judge_models": sorted({row["judge_model"] for row in rows}),
        "agy_versions": sorted({row["agy_version"] for row in rows}),
        "rubric_sha256": sorted({row["rubric_sha256"] for row in rows}),
        "schema_sha256": sorted({row["schema_sha256"] for row in rows}),
    }
    semantic_warnings = {
        "dominant_failure_none_with_failure_turn": sorted(
            row["trajectory_id"]
            for row in rows
            if row["dominant_failure"] == "none"
            and row["first_reasoning_failure_turn"] is not None
        ),
        "dominant_failure_present_without_failure_turn": sorted(
            row["trajectory_id"]
            for row in rows
            if row["dominant_failure"] != "none"
            and row["first_reasoning_failure_turn"] is None
        ),
        "empty_evidence_turns": sorted(
            row["trajectory_id"] for row in rows if row["evidence_turn_count"] == 0
        ),
    }
    provenance_warnings = {
        "legacy_missing_attempt_status": sorted(
            row["trajectory_id"] for row in rows if not row["attempt_status_present"]
        ),
    }
    usage_totals = {
        key: sum(float(row[key]) for row in rows if isinstance(row.get(key), (int, float)))
        for key in (
            "judge_input_tokens",
            "judge_output_tokens",
            "judge_thinking_tokens",
            "judge_cache_read_tokens",
            "judge_total_tokens",
            "judge_elapsed_seconds",
        )
    }
    audit = {
        "schema_version": "llm_judge_extraction_audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_dir": str(campaign_dir),
        "campaign_sha256": sha256_file(campaign_path),
        "sampling_manifest_sha256": sha256_file(sample_path),
        "expected_primary_judgments": campaign.get("package_count"),
        "extracted_primary_judgments": len(rows),
        "validation_error_count": len(errors),
        "validation_errors": errors,
        "cell_count": len(cell_sets),
        "cell_size_distribution": dict(sorted(Counter(map(len, cell_sets.values())).items())),
        "paired_strata_checked": len(strata),
        "judge_score_null_counts": null_counts,
        "judge_semantic_warning_counts": {
            key: len(values) for key, values in semantic_warnings.items()
        },
        "judge_semantic_warning_trajectory_ids": semantic_warnings,
        "provenance_warning_counts": {
            key: len(values) for key, values in provenance_warnings.items()
        },
        "provenance_warning_trajectory_ids": provenance_warnings,
        "judge_usage_totals": usage_totals,
        "repeat_fraction_rule": 0.10,
        "repeat_selection": "exact fixed-seed sample",
        "repeat_seed": DEFAULT_REPEAT_SEED,
        "expected_repeat_judgments": len(expected_repeat_ids),
        "completed_repeat_judgments": len(repeated_ids),
        "missing_repeat_judgments": sorted(set(expected_repeat_ids) - set(repeated_ids)),
        "provenance": provenance_fields,
    }
    _write_json(output_dir / "audit.json", audit)
    if errors:
        raise ValueError(
            f"Extraction audit failed with {len(errors)} errors; inspect {output_dir / 'audit.json'}"
        )

    cell_summary = _cell_summaries(rows)
    failure_distribution = _failure_distribution(rows)
    condition_contrasts = _condition_contrasts(rows)
    history_contrasts = _history_contrasts(rows)
    memory_v2_arm_contrasts = (
        _memory_v2_arm_contrasts(rows)
        if sample.get("experiment_design") == "memory_responsibility_v2"
        else []
    )
    combined_followup_contrasts = (
        _combined_followup_contrasts(rows)
        if sample.get("experiment_design") == "combined_followup_h100"
        else []
    )
    reliability = _reliability(campaign_dir, rows)
    _write_jsonl(output_dir / "trajectory_results.jsonl", rows)
    _write_csv(output_dir / "trajectory_results.csv", rows)
    _write_csv(output_dir / "cell_summary.csv", cell_summary)
    _write_csv(output_dir / "failure_distribution.csv", failure_distribution)
    _write_csv(output_dir / "condition_vs_raw_paired_contrasts.csv", condition_contrasts)
    _write_csv(output_dir / "retain_vs_clear_paired_contrasts.csv", history_contrasts)
    if memory_v2_arm_contrasts:
        _write_csv(
            output_dir / "memory_v2_arm_vs_raw_history_paired_contrasts.csv",
            memory_v2_arm_contrasts,
        )
    if combined_followup_contrasts:
        _write_csv(
            output_dir / "combined_followup_arm_vs_raw_history_paired_contrasts.csv",
            combined_followup_contrasts,
        )
    _write_csv(output_dir / "judge_repeat_reliability.csv", reliability)

    output_files = sorted(path for path in output_dir.iterdir() if path.is_file())
    manifest = {
        "schema_version": "llm_judge_extraction",
        "generated_at_utc": audit["generated_at_utc"],
        "source_campaign": str(campaign_dir),
        "trajectory_rows": len(rows),
        "cell_rows": len(cell_summary),
        "condition_contrast_rows": len(condition_contrasts),
        "history_contrast_rows": len(history_contrasts),
        "memory_v2_arm_contrast_rows": len(memory_v2_arm_contrasts),
        "combined_followup_contrast_rows": len(combined_followup_contrasts),
        "files": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in output_files
        },
    }
    _write_json(output_dir / "extraction_manifest.json", manifest)
    readme = f"""# LLM-Judge extracted results

Generated from `{campaign_dir}` without modifying the campaign.

## Audit

- Primary judgments: **{len(rows)}/{campaign.get('package_count')}**
- Exact experimental cells: **{len(cell_summary)}**
- Cell sizes: **{audit['cell_size_distribution']}**
- Validation errors: **0**
- Judge-repeat judgments: **{len(repeated_ids)}/{len(expected_repeat_ids)} expected by the 10% rule**
- Semantic judge-output warnings: **{sum(len(values) for values in semantic_warnings.values())}**
- Legacy judgments without `attempt_status.json`: **{len(provenance_warnings['legacy_missing_attempt_status'])}**

The primary evaluation is complete. Judge-repeat reliability is a separate
requirement and is incomplete when the final count above is below the expected
count. Semantic warnings are schema-valid but potentially inconsistent outputs
that should be reviewed before final statistical inference. The missing status
markers are from early successful calls and do not invalidate their judgment
and AGY provenance. All affected trajectory IDs are listed in `audit.json`.

## Files

- `trajectory_results.jsonl`: lossless analysis table, one joined trajectory per line.
- `trajectory_results.csv`: spreadsheet-compatible form, including full rationales.
- `cell_summary.csv`: one row per model/task/difficulty/condition/history cell.
- `failure_distribution.csv`: dominant-failure counts and rates per exact cell.
- `condition_vs_raw_paired_contrasts.csv`: within-problem PSR/SSR/SRVC minus RAW.
- `retain_vs_clear_paired_contrasts.csv`: within-problem Retain minus Clear injection.
- `judge_repeat_reliability.csv`: repeat agreement; empty statistics mean repeats are absent.
- `audit.json`: completeness, pairing, null-score, provenance, and repeat audit.
- `extraction_manifest.json`: row counts and SHA-256 hashes of derived files.

Contrast confidence intervals are paired normal approximations and are
descriptive. Final paper inference should use the predeclared paired or
hierarchical analysis rather than treating these intervals as the sole test.
"""
    _atomic_text(output_dir / "README.md", readme)
    # Refresh the manifest after README and the manifest itself are present.
    output_files = sorted(
        path for path in output_dir.iterdir() if path.is_file() and path.name != "extraction_manifest.json"
    )
    manifest["files"] = {
        path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        for path in output_files
    }
    _write_json(output_dir / "extraction_manifest.json", manifest)
    return {
        "output_dir": str(output_dir),
        "primary_judgments": len(rows),
        "cells": len(cell_summary),
        "validation_errors": 0,
        "repeat_judgments": len(repeated_ids),
        "expected_repeats": len(expected_repeat_ids),
    }
