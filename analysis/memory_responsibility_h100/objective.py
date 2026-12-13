"""Audit and summarize the complete H100 memory-responsibility run; no judge calls."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from setup.llm_judge.sampling import MEMORY_V2_ARMS, MEMORY_V2_MODEL_NAMES

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "latest_run/memory_responsibility_h100"
OUT = Path(__file__).resolve().parent
METRICS = (
    "failure_none", "completion", "traversal_correctness", "format_failures",
    "invalid_action_attempts", "context_exhaustions", "rounds",
)
CONTRASTS = (
    (("oracle_anchor", "retain"), ("raw_anchor", "retain")),
    (("oracle_anchor", "no_history"), ("raw_anchor", "no_history")),
    (("free_history", "retain"), ("fixed_history", "retain")),
    (("free_memory_only", "memory_only"), ("fixed_memory_only", "memory_only")),
    (("free_memory_only", "memory_only"), ("raw_anchor", "no_history")),
    (("fixed_memory_only", "memory_only"), ("raw_anchor", "no_history")),
    (("free_history", "retain"), ("free_memory_only", "memory_only")),
    (("fixed_history", "retain"), ("fixed_memory_only", "memory_only")),
)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    cells = defaultdict(dict)
    manifests = sorted(SOURCE.glob("*/manifests/bundle-*.json"))
    if not manifests:
        raise ValueError(f"No bundle manifests in {SOURCE}")
    for manifest_path in manifests:
        variant = manifest_path.relative_to(SOURCE).parts[0]
        manifest = json.loads(manifest_path.read_text())
        model = MEMORY_V2_MODEL_NAMES[manifest["bundle"]["model"]]
        run_root = SOURCE / variant / "results/v1" / manifest["run_id"]
        for declared in manifest["cells"]:
            task, difficulty = declared["task"], declared["difficulty"]
            history = declared["history_policy"]
            assert (variant, history) in MEMORY_V2_ARMS
            key = (model, task, difficulty, variant, history)
            path = (run_root / "cells" / task / difficulty / declared["condition"]
                    / history / "results_final.json")
            results = json.loads(path.read_text())["single_results"]
            for result in results:
                case = result["env"]["dataset_index"]
                metric = result["metric"]
                if case in cells[key]:
                    raise ValueError(f"Duplicate case {case} in {key}")
                if metric["failure_none"] != int(
                    metric["completion"] == 1 and metric["traversal_correctness"] == 1
                ):
                    raise ValueError(f"Strict success mismatch: {key}, {case}")
                requests = result["history"]["request_history"]
                env = result["env"]
                graph = hashlib.sha256(json.dumps(
                    [sorted(env["nodes"]), sorted(sorted(edge) for edge in env["edges"])],
                    separators=(",", ":"),
                ).encode()).hexdigest()
                updates = [r.get("model_memory") for r in requests]
                updates = [u for u in updates if isinstance(u, dict)]
                accepted = [u for u in updates if u.get("memory_status") == "accepted"]
                keysets = [frozenset(u["memory_after"]) for u in accepted
                           if isinstance(u.get("memory_after"), dict)]
                cells[key][case] = {
                    "graph": graph,
                    **{name: metric[name] for name in METRICS},
                    "requests": len(requests),
                    "context_turns_max": max(
                        (r.get("context_history_turns", 0) for r in requests), default=0
                    ),
                    "memory_updates": len(updates),
                    "memory_accepted": len(accepted),
                    "memory_rejected": len(updates) - len(accepted),
                    "memory_tokens_mean": fmean(u.get("memory_tokens", 0) for u in updates)
                    if updates else 0,
                    "keyset_changes": sum(a != b for a, b in zip(keysets, keysets[1:])),
                }
        print(f"Read {manifest_path.relative_to(SOURCE)}", flush=True)

    if len(cells) != 128 or sum(map(len, cells.values())) != 25_600:
        raise ValueError(f"Expected 128 cells/25,600 cases; got {len(cells)}/{sum(map(len,cells.values()))}")
    if any(len(v) != 200 for v in cells.values()):
        raise ValueError("A cell does not have exactly 200 unique cases")
    for task in ("bfs", "dfs"):
        for difficulty in ("normal", "hard"):
            graphs = [{case: row["graph"] for case, row in v.items()}
                      for k, v in cells.items() if k[1:3] == (task, difficulty)]
            if any(mapping != graphs[0] for mapping in graphs):
                raise ValueError(f"Unpaired case graphs in {task}/{difficulty}")

    summaries = []
    for key, values in sorted(cells.items()):
        model, task, difficulty, variant, history = key
        rows = list(values.values())
        summaries.append({"model": model, "task": task, "difficulty": difficulty,
                          "variant": variant, "history_policy": history, "n": len(rows),
                          **{name: fmean(r[name] for r in rows) for name in
                             (*METRICS, "requests", "context_turns_max", "memory_updates",
                              "memory_accepted", "memory_rejected", "memory_tokens_mean",
                              "keyset_changes")}})

    contrasts = []
    strata = sorted({key[:3] for key in cells})
    for prefix in strata:
        for treatment, reference in CONTRASTS:
            left = cells[(*prefix, *treatment)]
            right = cells[(*prefix, *reference)]
            for metric in METRICS:
                contrasts.append({"model": prefix[0], "task": prefix[1],
                                  "difficulty": prefix[2],
                                  "treatment_variant": treatment[0],
                                  "treatment_history": treatment[1],
                                  "reference_variant": reference[0],
                                  "reference_history": reference[1],
                                  "metric": metric, "pairs": len(left),
                                  "mean_paired_difference": fmean(
                                      left[i][metric] - right[i][metric] for i in left)})
    write_csv(OUT / "objective_cells.csv", summaries)
    write_csv(OUT / "objective_paired_contrasts.csv", contrasts)
    print(f"Validated 25,600 trajectories; wrote {len(summaries)} cell summaries and "
          f"{len(contrasts)} paired contrast rows.")


if __name__ == "__main__":
    main()
