"""Build a non-destructive study catalogue and verify the selected raw records.

Original runs stay in place. Relative links provide a browsable canonical
view; compressed CSVs identify every selected episode and primary judgment.
Run from any directory: python3 analysis/organize_research_data.py --verify-raw
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.recompute_original_aqa_bfs_metrics import replay as replay_bfs

OUT = ROOT / "research_data"
EXPECTED = {"external_A": 25600, "external_B": 25600,
            "unconstrained_memory": 6400, "model_memory": 12800,
            "controls_feedback_only": 12800, "controls_current_observation": 12800}
MODELS = {"qwen3_17b": "qwen3-1.7b", "qwen35_2b": "qwen3.5-2b",
          "qwen35_4b": "qwen3.5-4b", "gemma4_e4b": "gemma-4-e4b-it"}
CONDITIONS = {"raw": "RAW", "RAW": "RAW", "PSR": "PSR", "SSR": "SSR",
              "SRVC": "VI", "recency_repeat": "PSR", "registry": "SSR", "vi": "VI",
              "prose_state_reminder_psr": "PSR", "structured_state_reminder_ssr": "SSR",
              "state_report_verification_and_correction_srvc": "VI"}
FACTORS = ["component", "model", "task", "difficulty", "condition", "history_policy"]
METRICS = ["completion", "aqa_success", "aqa_prefix", "strict_fifo_success",
           "format_failures", "invalid_action_attempts", "context_exhaustions", "rounds"]
DIMENSIONS = ["state_tracking_quality", "algorithmic_reasoning_action_coherence",
              "history_feedback_use", "visible_response_quality"]
INPUTS = ["analysis/research_state_20260921/objective_trajectories.csv",
          "analysis/research_state_20260921/bfs_original_aqa/trajectory_metrics.csv",
          "paper/results/followup_diagnostics/trajectories.csv",
          "paper/results/rq_evidence/retry_trajectories.csv"]


def read_csv(path):
    with (ROOT / path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = OUT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_source(name):
    for prefix in (str(ROOT) + "/", *[p for p in os.environ.get("STUDY_ORIGINAL_ROOTS", "").split(os.pathsep) if p]):
        if name.startswith(prefix):
            name = name[len(prefix):]
    candidates = [name]
    if name.startswith("long_horizon_results/by_cell/"):
        candidates.append(name.replace("long_horizon_results/", "long_horizon_results_prev/", 1))
    for candidate in candidates:
        if (ROOT / candidate).is_file():
            return candidate
    raise FileNotFoundError(name)


def link(path, source):
    path = OUT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    target = ROOT / source
    relative = os.path.relpath(target, path.parent)
    if path.is_symlink():
        assert os.readlink(path) == relative, path
    elif path.exists():
        raise FileExistsError(f"Refusing to replace existing file: {path}")
    else:
        path.symlink_to(relative)


def identity(row):
    fields = [str(row[k]) for k in FACTORS + ["case"]]
    return hashlib.sha256("\t".join(fields).encode()).hexdigest()[:24]


def summarize(rows, keys, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    output = []
    for group, records in sorted(groups.items()):
        out = dict(zip(keys, group)) | {"n": len(records)}
        for metric in metrics:
            values = [float(r[metric]) for r in records if r.get(metric) not in (None, "")]
            out[metric] = fmean(values) if values else ""
        output.append(out)
    return output


def episode_index():
    corrected = {(r["source"], int(r["trajectory"])): float(r["original_acc"])
                 for r in read_csv(INPUTS[1])}
    result, excluded = [], []
    for r in read_csv(INPUTS[0]):
        prefix = corrected[(r["source"], int(r["trajectory_index"]))] if r["task"] == "bfs" else float(r["traversal_correctness"])
        result.append({"component": "external_A", "model": r["model"],
                       "task": r["task"], "difficulty": r["difficulty"],
                       "condition": CONDITIONS[r["condition"]], "history_policy": r["history_policy"],
                       "case": int(r["dataset_index"]), "graph": r["graph"],
                       "completion": float(r["completion"]), "aqa_prefix": prefix,
                       "aqa_success": int(float(r["completion"]) == 1 and prefix == 1),
                       "strict_fifo_success": float(r["strict_success"]),
                       **{k: float(r[k]) if k in r else "" for k in METRICS[4:]},
                       "declared_source": r["source"], "source": resolve_source(r["source"]),
                       "trajectory_index": int(r["trajectory_index"])})
    for r in read_csv(INPUTS[2]):
        if r["campaign"] == "memory_responsibility" and r["variant"] not in ("raw_anchor", "oracle_anchor"):
            excluded.append(r)
            continue
        component = {"symmetric_state": "external_B", "first_model_memory": "unconstrained_memory",
                     "history_neutral": "model_memory", "memory_responsibility": "controls_feedback_only"}[r["campaign"]]
        if component == "external_B": condition = CONDITIONS[r["condition"]]
        elif component == "model_memory": condition = "Fixed" if r["variant"].startswith("fixed") else "Free"
        elif component == "unconstrained_memory": condition = "Unconstrained"
        else: condition = "Oracle" if r["variant"] == "oracle_anchor" else "RAW"
        result.append({"component": component, "model": MODELS.get(r["model"], r["model"]),
                       "task": r["task"], "difficulty": r["difficulty"], "condition": condition,
                       "history_policy": r["history"], "case": int(r["case"]), "graph": r["graph"],
                       "completion": float(r["completion"]), "aqa_prefix": float(r["traversal_correctness"]),
                       "aqa_success": int(float(r["failure_none"])), "strict_fifo_success": "",
                       **{k: float(r[k]) for k in METRICS[4:]},
                       "declared_source": r["source"], "source": resolve_source(r["source"]),
                       "trajectory_index": int(r["trajectory_index"])})
    for r in read_csv(INPUTS[3]):
        result.append({"component": "controls_current_observation", "model": MODELS.get(r["model"], r["model"]),
                       "task": r["task"], "difficulty": r["difficulty"],
                       "condition": "Oracle" if r["condition"] == "oracle_anchor" else "RAW",
                       "history_policy": r["history"], "case": int(r["case"]), "graph": r["graph"],
                       "completion": float(r["completion"]), "aqa_prefix": float(r["traversal_correctness"]),
                       "aqa_success": int(float(r["failure_none"])), "strict_fifo_success": "",
                       **{k: float(r[k]) if k in r else "" for k in METRICS[4:]},
                       "declared_source": r["source"], "source": resolve_source(r["source"]),
                       "trajectory_index": int(r["trajectory_index"])})
    assert Counter(r["component"] for r in result) == EXPECTED
    assert len(excluded) == 12800
    graphs, ids = {}, set()
    for row in result:
        key = row["task"], row["difficulty"], row["case"]
        assert graphs.setdefault(key, row["graph"]) == row["graph"], key
        row["episode_id"] = identity(row)
        assert row["episode_id"] not in ids
        ids.add(row["episode_id"])
        assert row["aqa_success"] == int(row["completion"] == 1 and row["aqa_prefix"] == 1)
    assert len(graphs) == 800
    assert {r["model"] for r in result} == set(MODELS.values())
    cells = Counter(tuple(r[k] for k in FACTORS) for r in result)
    assert len(cells) == 480 and set(cells.values()) == {200}
    return result, excluded


def replay_dfs(env, answers):
    adjacent = {n: set() for n in env["nodes"]}
    for a, b in env["edges"]:
        adjacent[a].add(b); adjacent[b].add(a)
    stack, visited, credit = [env.get("start_node", 0)], {env.get("start_node", 0)}, 0
    for raw in answers:
        try: node = int(raw)
        except (ValueError, TypeError): break
        unvisited = adjacent[stack[-1]] - visited
        valid = node in unvisited if unvisited else len(stack) > 1 and node == stack[-2]
        if not valid: break
        if len(stack) > 1 and node == stack[-2]: stack.pop()
        else: stack.append(node)
        visited.add(node); credit += 1
    return credit / len(answers) if answers else 0.0


def fifo_success(env, answers, completed):
    adjacent = {n: [] for n in env["nodes"]}
    for a,b in env["edges"]: adjacent[a].append(b); adjacent[b].append(a)
    visited = {env.get("start_node", 0)}
    queue = sorted(adjacent[env.get("start_node", 0)])
    for raw in answers:
        try: node = int(raw)
        except (ValueError, TypeError): return 0
        if not queue or node != queue.pop(0): return 0
        visited.add(node)
        queue += sorted(n for n in adjacent[node] if n not in visited and n not in queue)
    return int(bool(completed))


def verify_raw(rows):
    expected = {}
    for r in json.loads((ROOT / "analysis/research_state_20260921/source_manifest.json").read_text()):
        expected[resolve_source(r["path"])] = r["sha256"]
    old = json.loads((ROOT / "paper/results/followup_diagnostics/audit_manifest.json").read_text())
    for r in old["sources"]: expected[resolve_source(r["path"])] = r["sha256"]
    current = json.loads((ROOT / "paper/results/rq_evidence/manifest.json").read_text())
    for path, h in current["source_sha256"].items(): expected[resolve_source(path)] = h
    groups = defaultdict(list)
    for row in rows: groups[row["source"]].append(row)
    source_rows, checks = [], Counter()
    def check(item):
        source, group = item
        blob = (ROOT / source).read_bytes()
        h = hashlib.sha256(blob).hexdigest()
        assert source in expected and expected[source] == h, source
        records = json.loads(blob)["single_results"]
        assert len(group) == len(records), (source, len(group), len(records))
        n = Counter()
        for row in group:
            raw = records[row["trajectory_index"]]; env = raw["env"]; metric = raw["metric"]
            graph = hashlib.sha256(json.dumps([sorted(env["nodes"]), sorted(sorted(e) for e in env["edges"])], separators=(",", ":")).encode()).hexdigest()
            assert graph == row["graph"] and env["dataset_index"] == row["case"], source
            assert math.isclose(float(metric["completion"]), row["completion"], abs_tol=1e-12), source
            answers = raw["output"]["answer_list"]
            prefix = replay_bfs(env, answers)["original_acc"] if row["task"] == "bfs" else replay_dfs(env, answers)
            assert math.isclose(prefix, row["aqa_prefix"], abs_tol=1e-12), (source, row["trajectory_index"], prefix, row["aqa_prefix"])
            strict = fifo_success(env, answers, row["completion"]) if row["task"] == "bfs" else row["aqa_success"]
            if row["strict_fifo_success"] != "": assert strict == row["strict_fifo_success"]
            row["strict_fifo_success"] = strict
            for k in ("format_failures", "invalid_action_attempts", "context_exhaustions", "rounds"):
                if row[k] == "": row[k] = float(metric[k])
                assert float(metric[k]) == row[k], (source, row["trajectory_index"], k, metric[k], row[k])
            row["source_sha256"] = h
            n[row["task"] + "_replayed"] += 1
        first = group[0]
        view = Path("raw") / first["component"] / first["model"] / first["task"] / first["difficulty"] / first["condition"] / first["history_policy"] / f"cases_{min(r['case'] for r in group):04d}_{max(r['case'] for r in group):04d}_{h[:8]}" / "results_final.json"
        link(view, source)
        for row in group: row["organized_source"] = str(Path("research_data") / view)
        return {"component": first["component"], "source": source, "sha256": h,
                "bytes": len(blob), "episodes": len(group), "organized_source": str(view)}, n
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (meta, n) in enumerate(pool.map(check, sorted(groups.items())), 1):
            source_rows.append(meta); checks.update(n)
            if i % 16 == 0: print(f"Verified raw source {i}/{len(groups)}; {sum(checks.values()):,} episode replays", flush=True)
    return source_rows, dict(checks)


def judge_index(episodes):
    paths = [
        ("external_A", "analysis/research_state_20260921/judge/trajectory_results.csv", ROOT / "long_horizon_results_prev/llm_judge/campaigns/paired_seed_20260915_n20"),
        ("combined", "long_horizon_results/llm_judge/analysis/combined_followup_paired_seed_20260915_n20/trajectory_results.csv", ROOT / "long_horizon_results/llm_judge/campaigns/combined_followup_paired_seed_20260915_n20"),
        ("model_memory", "long_horizon_results/llm_judge/analysis/memory_history_neutral_paired_seed_20260915_n20/trajectory_results.csv", ROOT / "long_horizon_results/llm_judge/campaigns/memory_history_neutral_paired_seed_20260915_n20"),
        ("controls_feedback_only", "long_horizon_results/llm_judge/analysis/memory_v2_paired_seed_20260915_n20/trajectory_results.csv", ROOT / "long_horizon_results/llm_judge/campaigns/memory_v2_paired_seed_20260915_n20"),
        ("controls_current_observation", "paper/results/retry_observation_judge/trajectory_results.csv", ROOT / "long_horizon_results/llm_judge/campaigns/retry_observation_paired_seed_20260915_n20"),
    ]
    by_key = {tuple(r[k] for k in FACTORS + ["case"]): r for r in episodes}
    result, input_hashes = [], {}
    for label, path, campaign in paths:
        input_hashes[path] = sha(ROOT / path)
        records = read_csv(path)
        for index, row in enumerate(records):
            if label == "controls_feedback_only" and row["condition"] not in ("raw_anchor", "oracle_anchor"): continue
            component = label
            if label == "combined": component = "unconstrained_memory" if row["condition"].startswith("model_memory") else "external_B"
            if component in ("external_A", "external_B"): condition = CONDITIONS[row["condition"]]
            elif component == "model_memory": condition = "Fixed" if row["condition"].startswith("fixed") else "Free"
            elif component == "unconstrained_memory": condition = "Unconstrained"
            else: condition = "Oracle" if row["condition"] == "oracle_anchor" else "RAW"
            factors = {"component": component, "model": row["model"], "task": row["task"], "difficulty": row["difficulty"], "condition": condition, "history_policy": row["history_policy"], "case": int(row["dataset_index"])}
            matched = by_key[tuple(factors[k] for k in FACTORS + ["case"])]
            assert matched["source"] == resolve_source(row["source_file"])
            assert int(row["trajectory_index"]) == matched["trajectory_index"]
            assert matched["source_sha256"] == row["source_sha256"]
            attempts = sorted((campaign / "judgments" / row["trajectory_id"]).glob("attempt_*/judgment.json"))
            candidates = []
            for attempt in attempts:
                judgment = json.loads(attempt.read_text())
                if all(judgment["scores"][k] == (None if row[k] == "" else int(row[k])) for k in DIMENSIONS) and judgment["rationale"] == row["judge_rationale"]:
                    candidates.append(attempt)
            assert candidates, (campaign, row["trajectory_id"])
            chosen = candidates[-1]
            view = Path("judgments") / component / row["model"] / row["task"] / row["difficulty"] / condition / row["history_policy"] / f"case_{factors['case']:04d}.json"
            link(view, str(chosen.relative_to(ROOT)))
            result.append({**factors, "episode_id": matched["episode_id"], "trajectory_id": row["trajectory_id"],
                           **{k: row[k] for k in DIMENSIONS}, "dominant_failure": row["dominant_failure"],
                           "first_reasoning_failure_turn": row["first_reasoning_failure_turn"], "judge_rationale": row["judge_rationale"],
                           "judge_source": str(chosen.relative_to(ROOT)), "judge_sha256": sha(chosen),
                           "organized_source": str(Path("research_data") / view),
                           "extraction_source": path, "extraction_row": index})
        print(f"Indexed primary judgments: {label}", flush=True)
    assert len(result) == 9600 and len({r["episode_id"] for r in result}) == 9600
    cells = Counter(tuple(r[k] for k in FACTORS) for r in result)
    assert len(cells) == 480 and set(cells.values()) == {20}
    return result, input_hashes


def file_inventory(selected_sources, selected_judgments):
    # All files are catalogued; only canonical evidence gets content validation.
    rows, counts = [], Counter()
    all_hashes = dict(selected_sources)
    extra_results = sorted(p for base in ("latest_run", "long_horizon_results_prev")
                           for p in (ROOT / base).rglob("results_final.json")
                           if str(p.relative_to(ROOT)) not in all_hashes)
    expected_legacy = {r["path"]: r["sha256"] for r in json.loads(
        (ROOT / "paper/results/followup_diagnostics/audit_manifest.json").read_text())["sources"]}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (path, digest) in enumerate(zip(extra_results, pool.map(sha, extra_results)), 1):
            rel = str(path.relative_to(ROOT)); all_hashes[rel] = digest
            if rel in expected_legacy: assert digest == expected_legacy[rel], rel
            if i % 32 == 0: print(f"Hashed historical/mirror result {i}/{len(extra_results)}", flush=True)
    primary_hashes = set(selected_sources.values())
    roots = ["latest_run", "long_horizon_results", "long_horizon_results_prev", "dfs_no_stack_runs", "AQA-Bench/results", "AQA-Bench/datasets", "analysis", "paper/results"]
    for root in roots:
        for directory, dirs, files in os.walk(ROOT / root, followlinks=False):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
            for name in sorted(files):
                path = Path(directory) / name
                rel = str(path.relative_to(ROOT)); stat = path.stat()
                if rel in selected_sources: role = "selected_episode_source"
                elif rel in selected_judgments: role = "selected_primary_judgment"
                elif "/transfer_audits/" in rel: role = "transfer_backup"
                elif "partial" in rel: role = "overlapping_partial_campaign"
                elif "/interrupted_attempts/" in rel: role = "interrupted_attempt"
                elif "/memory_responsibility_h100/" in rel and any(f"/{v}/" in rel for v in ("free_history", "free_memory_only", "fixed_history", "fixed_memory_only")): role = "superseded_memory_protocol"
                elif name == "results_final.json":
                    role = "byte_identical_result_mirror" if all_hashes[rel] in primary_hashes else "historical_result_outside_primary_scope"
                elif "/judgments/" in rel: role = "judge_attempt_or_repeat"
                elif "/packages/" in rel: role = "judge_input_package"
                elif root == "AQA-Bench/datasets": role = "task_dataset"
                elif root in ("analysis", "paper/results"): role = "derived_analysis"
                else: role = "supporting_config_log_or_checkpoint"
                rows.append({"path": rel, "role": role, "bytes": stat.st_size,
                             "mtime_ns": stat.st_mtime_ns, "is_symlink": path.is_symlink(),
                             "sha256": all_hashes.get(rel, selected_judgments.get(rel, ""))})
                counts[role] += 1
    write_csv("inventory/files.csv.gz", rows)
    return dict(counts)


def judge_warning_audit(judgments):
    def flagged(row):
        absent = row["first_reasoning_failure_turn"] in ("", "None", "null")
        return (row["dominant_failure"] == "none") != absent
    warnings = [r for r in judgments if flagged(r)]
    write_csv("summaries/semantic_warning_judgments.csv", warnings)
    groups = defaultdict(list)
    for row in judgments:
        groups[tuple(row[k] for k in ("component", "task", "condition", "history_policy"))].append(row)
    sensitivity = []
    for key, records in sorted(groups.items()):
        kept = [r for r in records if not flagged(r)]
        for dimension in DIMENSIONS:
            primary = fmean(float(r[dimension]) for r in records)
            filtered = fmean(float(r[dimension]) for r in kept)
            sensitivity.append(dict(zip(("component", "task", "condition", "history_policy"), key)) |
                {"dimension": dimension, "primary_n": len(records), "warning_free_n": len(kept),
                 "primary_mean": primary, "warning_free_mean": filtered, "difference": filtered-primary})
    write_csv("summaries/judge_warning_sensitivity.csv", sensitivity)
    return {"warning_count": len(warnings),
            "none_with_failure_turn": sum(r["dominant_failure"] == "none" for r in warnings),
            "failure_without_turn": sum(r["dominant_failure"] != "none" for r in warnings),
            "max_absolute_task_arm_rating_shift": max(abs(r["difference"]) for r in sensitivity)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-raw", action="store_true", required=True,
                        help="Required: verify source hashes and replay every selected episode")
    parser.parse_args()
    OUT.mkdir(exist_ok=True)
    episodes, excluded = episode_index()
    print("Selected 96,000 unique episode keys in 480 balanced cells; 800 matched graphs.", flush=True)
    sources, checks = verify_raw(episodes)
    write_csv("inventory/raw_sources.csv", sources)
    write_csv("inventory/episodes.csv.gz", episodes)
    write_csv("inventory/excluded_memory_episodes.csv.gz", excluded)
    judgments, judge_inputs = judge_index(episodes)
    warnings = judge_warning_audit(judgments)
    write_csv("inventory/primary_judgments.csv.gz", judgments)
    cells = summarize(episodes, FACTORS, METRICS)
    write_csv("summaries/outcomes_by_cell.csv", cells)
    write_csv("summaries/outcomes_by_task_arm.csv", summarize(episodes, ["component", "task", "condition", "history_policy"], METRICS))
    write_csv("summaries/outcomes_by_model_task_arm.csv", summarize(episodes, ["component", "model", "task", "condition", "history_policy"], METRICS))
    write_csv("summaries/judges_by_cell.csv", summarize(judgments, FACTORS, DIMENSIONS))
    write_csv("summaries/judges_by_task_arm.csv", summarize(judgments, ["component", "task", "condition", "history_policy"], DIMENSIONS))
    failures = Counter(tuple(r[k] for k in ["component", "task", "condition", "history_policy", "dominant_failure"]) for r in judgments)
    write_csv("summaries/judge_failure_labels.csv", [dict(zip(["component", "task", "condition", "history_policy", "dominant_failure"], key)) | {"n": n} for key, n in sorted(failures.items())])
    inventory = file_inventory({r["source"]: r["sha256"] for r in sources}, {r["judge_source"]: r["judge_sha256"] for r in judgments})
    manifest = {"episodes": len(episodes), "primary_judgments": len(judgments), "cells": len(cells),
                "matched_graph_instances": 800, "episodes_per_cell": 200, "judgments_per_cell": 20,
                "judge_semantic_warnings": warnings,
                "component_episodes": EXPECTED, "raw_sources": len(sources), "replay_checks": checks,
                "excluded_superseded_memory_episodes": len(excluded), "file_inventory_counts": inventory,
                "input_sha256": {p: sha(ROOT / p) for p in INPUTS} | judge_inputs,
                "script_sha256": sha(Path(__file__)), "raw_data_modified": False,
                "organization": "relative symlinks; original paths retained", "validation_errors": []}
    (OUT / "inventory/validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
