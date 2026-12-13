#!/usr/bin/env python3
"""Recompute the pre-Sep-6 AQA-Bench BFS metric offline.

The historical BFS checker accepted any node currently in the frontier.  The
current checker requires the FIFO head.  This script replays the stored
answer_list with the historical frontier-membership rule, while independently
recomputing decoverage to audit the unchanged original metrics.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def adjacency(env):
    adj = {int(n): [] for n in env["nodes"]}
    for a, b in env["edges"]:
        a, b = int(a), int(b)
        adj[a].append(b)
        adj[b].append(a)
    return adj


def replay(env, answers):
    adj = adjacency(env)
    start = int(env.get("start_node", 0))
    nodes = [start]
    queue = list(adj[start])
    next_queue = []
    credit = 0
    following = True
    decov = [1.0 - 1.0 / len(env["nodes"])]

    for i, raw in enumerate(answers):
        try:
            node = int(raw)
        except (TypeError, ValueError):
            break
        if following:
            if node not in queue:
                following = False
            else:
                credit += 1
                queue.remove(node)
                seen = nodes + next_queue
                next_queue.extend(n for n in adj[node] if n not in seen)
                if not queue:
                    queue, next_queue = next_queue, []
        nodes.append(node)
        decov.append(1.0 - len(set(nodes)) / len(env["nodes"]))

    denom = len(answers)
    return {
        "original_acc": credit / denom if denom else 0.0,
        "min_decov_recomputed": decov[-1],
        "sum_decov_recomputed": sum(decov[1:]),
        "steps_credited": credit,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("long_horizon_results/by_cell"))
    ap.add_argument("--output", type=Path, default=Path("analysis/research_state_20260921/bfs_original_aqa"))
    args = ap.parse_args()
    files = sorted(p for p in args.input.rglob("results_final.json")
                   if "bfs" in p.relative_to(args.input).parts)
    if not files:
        raise SystemExit(f"No BFS results found below {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, cells = [], defaultdict(list)
    audit = {"files": len(files), "trajectories": 0, "decov_mismatches": 0}
    for path in files:
        data = json.loads(path.read_text())
        rel = path.relative_to(args.input).parts
        cell = "/".join(rel[:5])
        for idx, result in enumerate(data["single_results"]):
            metric = result["metric"]
            answers = result["output"]["answer_list"]
            replayed = replay(result["env"], answers)
            mismatch = not (math.isclose(metric["min_decov"], replayed["min_decov_recomputed"], abs_tol=1e-12) and
                            math.isclose(metric["sum_decov"], replayed["sum_decov_recomputed"], abs_tol=1e-12))
            audit["trajectories"] += 1
            audit["decov_mismatches"] += int(mismatch)
            row = {"source": str(path), "cell": cell, "trajectory": idx,
                   "stored_acc": metric["acc"], **replayed,
                   "stored_min_decov": metric["min_decov"],
                   "stored_sum_decov": metric["sum_decov"],
                   "decov_match": not mismatch}
            rows.append(row)
            cells[cell].append(row)
    with (args.output / "trajectory_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summaries = []
    for cell, rs in sorted(cells.items()):
        summaries.append({"cell": cell, "n": len(rs),
                          "mean_stored_acc": sum(r["stored_acc"] for r in rs) / len(rs),
                          "mean_original_acc": sum(r["original_acc"] for r in rs) / len(rs),
                          "mean_min_decov": sum(r["stored_min_decov"] for r in rs) / len(rs),
                          "mean_sum_decov": sum(r["stored_sum_decov"] for r in rs) / len(rs)})
    with (args.output / "cell_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    audit["cells"] = len(cells)
    audit["all_decoverage_match"] = audit["decov_mismatches"] == 0
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
