"""Versioned schema validation for judge outputs."""

from __future__ import annotations

from typing import Any, Mapping


JUDGE_SCHEMA_VERSION = "llm_judge"
DIMENSIONS = (
    "state_tracking_quality",
    "algorithmic_reasoning_action_coherence",
    "history_feedback_use",
    "visible_response_quality",
)
FAILURE_LABELS = {
    "none",
    "state_loss",
    "algorithm_deviation",
    "history_misuse",
    "feedback_ignored",
    "response_quality_failure",
    "mixed",
}


def validate_judgment(payload: Mapping[str, Any]) -> list[str]:
    """Return schema errors; callers decide whether to retry or reject."""
    errors: list[str] = []
    if payload.get("schema_version") != JUDGE_SCHEMA_VERSION:
        errors.append("wrong or missing schema_version")
    if not isinstance(payload.get("trajectory_id"), str):
        errors.append("missing trajectory_id")
    scores = payload.get("scores")
    if not isinstance(scores, dict):
        errors.append("scores must be an object")
    else:
        for dimension in DIMENSIONS:
            value = scores.get(dimension)
            if value is not None and (not isinstance(value, int) or not 1 <= value <= 5):
                errors.append(f"{dimension} must be null or an integer 1..5")
    if payload.get("dominant_failure") not in FAILURE_LABELS:
        errors.append("invalid dominant_failure")
    first_failure = payload.get("first_reasoning_failure_turn")
    if first_failure is not None and (not isinstance(first_failure, int) or first_failure < 0):
        errors.append("first_reasoning_failure_turn must be null or a non-negative integer")
    evidence_turns = payload.get("evidence_turns")
    if not isinstance(evidence_turns, list) or not all(
        isinstance(turn, int) and turn >= 0 for turn in evidence_turns
    ):
        errors.append("evidence_turns must be a list of non-negative integers")
    confidence = payload.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
        errors.append("confidence must be a number in [0, 1]")
    rationale = payload.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be a non-empty string")
    return errors


def output_schema() -> dict[str, Any]:
    """Return the JSON-schema representation sent to compatible judge APIs."""
    return {
        "name": JUDGE_SCHEMA_VERSION,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "schema_version",
                "trajectory_id",
                "scores",
                "dominant_failure",
                "first_reasoning_failure_turn",
                "evidence_turns",
                "confidence",
                "rationale",
            ],
            "properties": {
                "schema_version": {"const": JUDGE_SCHEMA_VERSION},
                "trajectory_id": {"type": "string"},
                "scores": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(DIMENSIONS),
                    "properties": {
                        name: {"type": ["integer", "null"], "minimum": 1, "maximum": 5}
                        for name in DIMENSIONS
                    },
                },
                "dominant_failure": {"enum": sorted(FAILURE_LABELS)},
                "first_reasoning_failure_turn": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                },
                "evidence_turns": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "rationale": {"type": "string"},
            },
        },
    }
