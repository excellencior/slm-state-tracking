"""Prepare one trajectory and evaluate it through the Antigravity CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from setup.llm_judge.schemas import validate_judgment
from setup.manifest import atomic_write_json, fingerprint


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = Path(__file__).with_name("prompts") / "llm_judge.txt"
SCHEMA_PATH = PROJECT_ROOT / "setup/configs/judge/llm_judge.schema.json"
DEFAULT_MODEL = "claude-opus-4-6-thinking"
FROZEN_PROMPT_SHA256 = "91c1f449210c324d0cf5b273d69d0125cd09a003039dfb02a36b56651d37d1a4"
FROZEN_SCHEMA_SHA256 = "445f95e12f216173dcf9a7d72080754b78ca5d027a11e2da49509da64523e973"


def _timeout_seconds(value: str) -> float:
    """Convert AGY-style durations such as 90s, 15m, or 1h to seconds."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", value.lower())
    if match is None:
        raise ValueError(f"Invalid timeout {value!r}; use seconds, minutes, or hours (for example 15m)")
    amount = float(match.group(1))
    multiplier = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}[match.group(2)]
    return amount * multiplier


def _subprocess_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_contract() -> None:
    """Refuse judge preparation or execution after an accidental contract edit."""
    actual = {
        "judge prompt": (_sha256(PROMPT_PATH), FROZEN_PROMPT_SHA256),
        "judge output schema": (_sha256(SCHEMA_PATH), FROZEN_SCHEMA_SHA256),
    }
    changed = [name for name, (observed, expected) in actual.items() if observed != expected]
    if changed:
        raise ValueError(f"Frozen LLM-judge contract changed: {', '.join(changed)}")


def _infer_task(source: Path, instruction: str) -> str:
    lowered_parts = {part.lower() for part in source.parts}
    if "bfs" in lowered_parts:
        return "bfs"
    if "dfs" in lowered_parts:
        return "dfs"
    lowered = instruction.lower()
    if "breadth-first" in lowered or "breadth first" in lowered:
        return "bfs"
    if "depth-first" in lowered or "depth first" in lowered:
        return "dfs"
    raise ValueError("Cannot determine whether the source trajectory is BFS or DFS")


def _adjacency(env: dict[str, Any]) -> dict[int, list[int]]:
    adjacency = {int(node): [] for node in env["nodes"]}
    for left, right in env["edges"]:
        adjacency[int(left)].append(int(right))
        adjacency[int(right)].append(int(left))
    return {node: sorted(neighbors) for node, neighbors in adjacency.items()}


def _valid_actions(task: str, current: int, visited: set[int], adjacency: dict[int, list[int]]) -> list[int]:
    if task == "dfs":
        return list(adjacency[current])
    valid: set[int] = set()
    for node in visited:
        valid.add(node)
        valid.update(adjacency[node])
    return sorted(valid)


def _initial_algorithm_state(task: str, start: int, adjacency: dict[int, list[int]]) -> list[int]:
    return sorted(adjacency[start]) if task == "bfs" else [start]


def _expected_actions(
    task: str,
    algorithm_state: list[int],
    visited: set[int],
    adjacency: dict[int, list[int]],
) -> list[int]:
    if task == "bfs":
        return algorithm_state[:1]
    current = algorithm_state[-1]
    unvisited = sorted(set(adjacency[current]) - visited)
    if unvisited:
        return unvisited
    return algorithm_state[-2:-1]


def _advance_algorithm_state(
    task: str,
    action: int,
    algorithm_state: list[int],
    visited_before: set[int],
    adjacency: dict[int, list[int]],
) -> list[int]:
    if task == "bfs":
        queue = list(algorithm_state[1:])
        known = set(visited_before) | set(queue)
        queue.extend(node for node in adjacency[action] if node not in known)
        return queue
    stack = list(algorithm_state)
    if len(stack) > 1 and action == stack[-2]:
        return stack[:-1]
    stack.append(action)
    return stack


def prepare_trajectory(
    source: Path,
    trajectory_index: int,
    *,
    result: dict[str, Any] | None = None,
    source_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    result = result if result is not None else json.loads(source.read_text(encoding="utf-8"))
    trajectories = result.get("single_results", [])
    if not 0 <= trajectory_index < len(trajectories):
        raise IndexError(
            f"trajectory-index {trajectory_index} is outside 0..{len(trajectories) - 1}"
        )
    single = trajectories[trajectory_index]
    env = single["env"]
    history = single["history"]
    instruction = str(env["instruction"])
    task = _infer_task(source, instruction)
    adjacency = _adjacency(env)
    start = int(env["start_node"])
    current = start
    visited = {start}
    algorithm_state = _initial_algorithm_state(task, start, adjacency)
    canonical = True
    attempts = single.get("objective", {}).get("attempts", [])
    model_history = history.get("model_history", [])
    request_history = history.get("request_history", [])
    reasoning_history = history.get("reasoning_history", [])
    turns: list[dict[str, Any]] = []

    for turn_index, pair in enumerate(model_history):
        request = request_history[turn_index] if turn_index < len(request_history) else {}
        expected = _expected_actions(task, algorithm_state, visited, adjacency) if canonical else []
        attempt = attempts[turn_index] if turn_index < len(attempts) else {}
        action = attempt.get("selected_node")
        outcome = attempt.get("outcome", "unknown")
        reasoning = request.get("separately_captured_reasoning")
        if reasoning is None and turn_index < len(reasoning_history):
            reasoning = reasoning_history[turn_index]
        actual_prompt = request.get("actual_user_prompt", pair[0])
        retained_prompt = request.get("retained_user_prompt", pair[0])
        turn = {
            "turn_index": turn_index,
            "state_before_turn": {
                "current_node": current,
                "visited_nodes": sorted(visited),
                "observed_neighbors_of_current_node": list(adjacency[current]),
                "valid_actions": _valid_actions(task, current, visited, adjacency),
                "expected_algorithm_actions": expected if canonical else None,
                "algorithm_reference_status": (
                    "canonical" if canonical else "undefined_after_prior_algorithm_deviation"
                ),
            },
            "user_message_served": actual_prompt,
            "user_message_retained_for_future_history": (
                retained_prompt if retained_prompt != actual_prompt else "<same as served>"
            ),
            "captured_reasoning": reasoning or "",
            "visible_assistant_response": request.get("visible_assistant_reply", pair[1]),
            "selected_action": action,
        }
        turns.append(turn)

        if outcome == "valid_move" and isinstance(action, int):
            if canonical and action in expected:
                algorithm_state = _advance_algorithm_state(
                    task, action, algorithm_state, visited, adjacency
                )
            elif canonical:
                canonical = False
            current = action
            visited.add(action)

    dataset_index = env.get("dataset_index", trajectory_index)
    source_hash = source_sha256 or _sha256(source)
    trajectory_id = hashlib.sha256(
        f"{source_hash}:{trajectory_index}:{dataset_index}".encode("utf-8")
    ).hexdigest()[:20]
    judge_input = {
        "schema_version": "llm_judge_input",
        "trajectory_id": trajectory_id,
        "task": task.upper(),
        "start_node": start,
        "reference_field_guide": {
            "state_before_turn": "Harness state immediately before the model acts.",
            "valid_actions": "Actions accepted by the environment on this turn.",
            "expected_algorithm_actions": (
                "Strict BFS/DFS-consistent choices while the canonical reference remains defined; "
                "null after prior algorithmic divergence."
            ),
        },
        "system_instruction": instruction,
        "turn_count": len(turns),
        "turns": turns,
    }
    objective = {
        "trajectory_id": trajectory_id,
        "source_file": str(source.resolve()),
        "source_sha256": source_hash,
        "trajectory_index": trajectory_index,
        "dataset_index": dataset_index,
        "metric": single.get("metric", {}),
        "objective": single.get("objective", {}),
        "note": "Not sent to the LLM judge; join only after qualitative judgment.",
    }
    return judge_input, objective


def _default_output_dir(source: Path, trajectory_index: int) -> Path:
    parts = source.resolve().parts
    try:
        marker = parts.index("by_cell")
        cell_parts = parts[marker + 1 : -1]
    except ValueError:
        cell_parts = (source.stem,)
    trajectory_dir = (
        PROJECT_ROOT
        / "long_horizon_results/llm_judge"
        / Path(*cell_parts)
        / f"trajectory_{trajectory_index:03d}"
    )
    attempts = sorted(trajectory_dir.glob("attempt_*")) if trajectory_dir.exists() else []
    number = len(attempts) + 1
    if (trajectory_dir / "agy_stdout.ndjson").exists():
        number = max(number, 2)
    return trajectory_dir / f"attempt_{number:03d}"


def _candidate_judgments(value: Any):
    if isinstance(value, dict):
        if value.get("schema_version") == "llm_judge":
            yield value
        for nested in value.values():
            yield from _candidate_judgments(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _candidate_judgments(nested)
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            nested = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return
        yield from _candidate_judgments(nested)


def _extract_judgment(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Prefer AGY's valid terminal structured output, including late stream errors."""
    for event in reversed(events):
        result = event.get("result")
        if not isinstance(result, dict):
            continue
        structured = result.get("structured_output")
        if isinstance(structured, dict) and not validate_judgment(structured):
            return structured
    unique: dict[str, dict[str, Any]] = {}
    for candidate in _candidate_judgments(events):
        unique[json.dumps(candidate, sort_keys=True)] = candidate
    if len(unique) != 1:
        raise ValueError(f"Expected one structured judgment, found {len(unique)}")
    return next(iter(unique.values()))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_test(args: argparse.Namespace) -> int:
    source = args.results.resolve()
    judge_input, objective = prepare_trajectory(source, args.trajectory_index)
    trajectory_id_override = getattr(args, "trajectory_id_override", None)
    if trajectory_id_override:
        judge_input["trajectory_id"] = trajectory_id_override
        objective["trajectory_id"] = trajectory_id_override
    output_dir = (args.output_dir or _default_output_dir(source, args.trajectory_index)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "judge_input.json", judge_input)
    atomic_write_json(output_dir / "objective_metrics.withheld.json", objective)
    rubric = PROMPT_PATH.read_text(encoding="utf-8")
    submitted_prompt = (
        rubric
        + "\n\nNORMALIZED TRAJECTORY\n"
        + json.dumps(judge_input, ensure_ascii=False, indent=2)
    )
    _write_text(output_dir / "submitted_prompt.txt", submitted_prompt)

    if args.prepare_only:
        print(f"Prepared one blinded trajectory at {output_dir}")
        return 0

    return execute_prepared(args, judge_input, objective, submitted_prompt, output_dir)


def execute_prepared(
    args: argparse.Namespace,
    judge_input: dict[str, Any],
    objective: dict[str, Any],
    submitted_prompt: str,
    output_dir: Path,
) -> int:
    """Execute the exact prepared prompt and retain a complete audit trail."""
    verify_frozen_contract()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "judge_input.json", judge_input)
    atomic_write_json(output_dir / "objective_metrics.withheld.json", objective)
    _write_text(output_dir / "submitted_prompt.txt", submitted_prompt)

    version = subprocess.run(
        [args.agy, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    command = [
        args.agy,
        "--print=",
        "--input-format",
        "stream-json",
        "--model",
        args.model,
        "--sandbox",
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--json-schema",
        str(SCHEMA_PATH),
        "--print-timeout",
        args.timeout,
    ]
    if args.effort is not None:
        command[command.index("--sandbox"):command.index("--sandbox")] = [
            "--effort",
            args.effort,
        ]
    stream_input = json.dumps(
        {"event": "user", "message": {"content": submitted_prompt}},
        ensure_ascii=False,
    ) + "\n"
    started = datetime.now(timezone.utc)
    # AGY has its own print timeout, but a CLI/backend hang can prevent that
    # timeout from returning control. Enforce an independent parent-side cap.
    hard_timeout_seconds = _timeout_seconds(args.timeout) + 30.0
    try:
        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            input=stream_input,
            capture_output=True,
            text=True,
            timeout=hard_timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        finished = datetime.now(timezone.utc)
        stdout = _subprocess_text(error.stdout)
        stderr = _subprocess_text(error.stderr)
        timeout_message = (
            f"\nHARD TIMEOUT: AGY exceeded {hard_timeout_seconds:.0f} seconds "
            f"(configured print timeout: {args.timeout}).\n"
        )
        _write_text(output_dir / "agy_stdout.ndjson", stdout)
        _write_text(output_dir / "agy_stderr.log", stderr + timeout_message)
        atomic_write_json(
            output_dir / "provenance.json",
            {
                "trajectory_id": judge_input["trajectory_id"],
                "agy_version": version,
                "judge_model": args.model,
                "effort": args.effort,
                "command": command,
                "input_transport": "one user event over stdin; stdin closed immediately after submission",
                "prompt_sha256": fingerprint(submitted_prompt),
                "rubric_sha256": _sha256(PROMPT_PATH),
                "schema_sha256": _sha256(SCHEMA_PATH),
                "started_at_utc": started.isoformat(),
                "finished_at_utc": finished.isoformat(),
                "elapsed_seconds": (finished - started).total_seconds(),
                "state": "hard_timeout",
                "configured_timeout": args.timeout,
                "hard_timeout_seconds": hard_timeout_seconds,
                "return_code": 124,
            },
        )
        print(
            f"AGY timed out; inspect {output_dir / 'agy_stderr.log'}",
            file=sys.stderr,
        )
        return 124
    finished = datetime.now(timezone.utc)
    _write_text(output_dir / "agy_stdout.ndjson", process.stdout)
    _write_text(output_dir / "agy_stderr.log", process.stderr)
    provenance = {
        "trajectory_id": judge_input["trajectory_id"],
        "agy_version": version,
        "judge_model": args.model,
        "effort": args.effort,
        "command": command,
        "input_transport": "one user event over stdin; stdin closed immediately after submission",
        "prompt_sha256": fingerprint(submitted_prompt),
        "rubric_sha256": _sha256(PROMPT_PATH),
        "schema_sha256": _sha256(SCHEMA_PATH),
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "return_code": process.returncode,
    }
    atomic_write_json(output_dir / "provenance.json", provenance)
    if process.returncode:
        print(f"AGY failed; inspect {output_dir / 'agy_stderr.log'}", file=sys.stderr)
        return process.returncode
    events = []
    for line_number, line in enumerate(process.stdout.splitlines(), 1):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as error:
            print(f"AGY stdout line {line_number} is not JSON: {error}", file=sys.stderr)
            return 2
    terminal_result = next(
        (
            event["result"]
            for event in reversed(events)
            if isinstance(event.get("result"), dict)
        ),
        {},
    )
    provenance["agy_result"] = {
        key: terminal_result.get(key)
        for key in ("conversation_id", "status", "duration_seconds", "num_turns", "usage")
    }
    try:
        judgment = _extract_judgment(events)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    errors = validate_judgment(judgment)
    if judgment.get("trajectory_id") != judge_input["trajectory_id"]:
        errors.append("trajectory_id does not match judge input")
    if errors:
        print("Invalid judgment: " + "; ".join(errors), file=sys.stderr)
        return 2
    if terminal_result.get("status") != "SUCCESS":
        provenance["accepted_valid_structured_output_after_terminal_error"] = True
        provenance["terminal_error"] = terminal_result.get("error")
    atomic_write_json(output_dir / "provenance.json", provenance)
    atomic_write_json(output_dir / "judgment.json", judgment)
    print(f"LLM-Judge test complete: {output_dir / 'judgment.json'}")
    return 0


def finalize_existing(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    input_path = output_dir / "judge_input.json"
    stream_path = output_dir / "agy_stdout.ndjson"
    if not input_path.is_file() or not stream_path.is_file():
        raise FileNotFoundError("output directory must contain judge_input.json and agy_stdout.ndjson")
    judge_input = json.loads(input_path.read_text(encoding="utf-8"))
    events = [json.loads(line) for line in stream_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    judgment = _extract_judgment(events)
    errors = validate_judgment(judgment)
    if judgment.get("trajectory_id") != judge_input.get("trajectory_id"):
        errors.append("trajectory_id does not match judge input")
    if errors:
        raise ValueError("Invalid judgment: " + "; ".join(errors))
    atomic_write_json(output_dir / "judgment.json", judgment)
    provenance_path = output_dir / "provenance.json"
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        terminal_result = next(
            (
                event["result"]
                for event in reversed(events)
                if isinstance(event.get("result"), dict)
            ),
            {},
        )
        provenance["agy_result"] = {
            key: terminal_result.get(key)
            for key in ("conversation_id", "status", "duration_seconds", "num_turns", "usage")
        }
        if terminal_result.get("status") != "SUCCESS":
            provenance["accepted_valid_structured_output_after_terminal_error"] = True
            provenance["terminal_error"] = terminal_result.get("error")
        atomic_write_json(provenance_path, provenance)
    atomic_write_json(
        output_dir / "attempt_status.json",
        {
            "state": "complete",
            "blind_id": judge_input["trajectory_id"],
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "return_code": 0,
            "recovered_from_existing_stream": True,
        },
    )
    print(f"Finalized existing LLM-Judge output: {output_dir / 'judgment.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="./setup/judge",
        description="Prepare and test one trajectory with the LLM-Judge through AGY.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    test = subparsers.add_parser("test", help="Judge one trajectory from a results_final.json cell")
    test.add_argument("results", type=Path)
    test.add_argument("--trajectory-index", type=int, default=0)
    test.add_argument("--output-dir", type=Path)
    test.add_argument("--model", default=DEFAULT_MODEL)
    test.add_argument(
        "--effort",
        choices=("low", "medium", "high"),
        default=None,
        help="Optional AGY effort level; omit for Claude Opus 4.6 Thinking",
    )
    test.add_argument("--agy", default="agy")
    test.add_argument("--timeout", default="15m")
    test.add_argument("--prepare-only", action="store_true")
    test.set_defaults(func=run_test)
    finalize = subparsers.add_parser(
        "finalize", help="Validate and extract an existing successful AGY stream without a new model call"
    )
    finalize.add_argument("output_dir", type=Path)
    finalize.set_defaults(func=finalize_existing)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
