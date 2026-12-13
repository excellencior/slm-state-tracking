#!/usr/bin/env python3
"""Recompute the reasoning, backtracking and retry figures of R2 and R4 from data/raw.

Run from the repository root: python3 analysis/reasoning_by_history.py
"""
import collections
import glob
import gzip
import json


def requests(component, model, task, condition, history):
    """Yield per-request records until the graph is covered."""
    for f in sorted(glob.glob(f"data/raw/{component}/{model}/{task}/*/{condition}/{history}/*/*.gz")):
        with gzip.open(f, "rt") as handle:
            episodes = json.load(handle)["single_results"]
        for e in episodes:
            adj = collections.defaultdict(set)
            for a, b in e["env"]["edges"]:
                adj[a].add(b)
                adj[b].add(a)
            depth, parent, order = {0: 0}, {0: None}, [0]
            for u in order:
                for v in adj[u]:
                    if v not in depth:
                        depth[v], parent[v] = depth[u] + 1, u
                        order.append(v)
            seen, current, on_rule, previous = {0}, 0, True, None
            for i, (a, h) in enumerate(zip(e["objective"]["attempts"], e["history"]["request_history"]), 1):
                todo = set(depth) - seen
                if not todo:
                    break
                node, valid = a["selected_node"], a["outcome"] == "valid_move"
                unvisited = adj[current] - seen
                if task == "bfs":
                    good = valid and node in todo and depth[node] == min(depth[x] for x in todo)
                else:
                    good = valid and (node in unvisited if unvisited else node == parent[current])
                yield {"turn": i, "reasoned": bool((h["separately_captured_reasoning"] or "").split()), "good": good,
                       "on_rule": on_rule, "backtrack": not unvisited, "previous": previous,
                       "new_neighbor": valid and node in unvisited, "valid": valid}
                on_rule = on_rule and (good or not valid)
                previous = a["outcome"]
                if valid:
                    current = node
                    seen.add(node)


def share(rows, key):
    return 100 * sum(bool(r[key]) for r in rows) / len(rows) if rows else float("nan")


def main():
    g = "gemma-4-e4b-it"
    print("Gemma, configuration B: no reasoning from request 3 (%), correct steps with / without reasoning (%)")
    for component, task in (("external_B", "bfs"), ("external_A", "dfs")):
        for condition in ("PSR", "SSR"):
            for history in ("clear_injection", "retain"):
                rows = list(requests(component, g, task, condition, history))
                late = [r for r in rows if r["turn"] >= 3]
                yes, no = [r for r in rows if r["reasoned"]], [r for r in rows if not r["reasoned"]]
                slips = [r for r in rows if r["on_rule"] and r["valid"] and not r["good"]]
                print(task, condition, history, f"{100 - share(late, 'reasoned'):.1f} {share(yes, 'good'):.1f} {share(no, 'good'):.1f}",
                      f"n_without={len(no)} first_errors={len(slips)} unreasoned={sum(not r['reasoned'] for r in slips)} new_neighbor={sum(r['new_neighbor'] for r in slips)}")
    print("SSR with the stack, up to the first error: correct required backtracks and forward moves (%)")
    for model in ("qwen3-1.7b", "qwen3.5-2b", "qwen3.5-4b"):
        for history in ("clear_injection", "retain"):
            rows = [r for r in requests("external_A", model, "dfs", "SSR", history) if r["on_rule"]]
            print(model, history, f"{share([r for r in rows if r['backtrack']], 'good'):.1f} {share([r for r in rows if not r['backtrack']], 'good'):.1f}")
    print("Oracle without history: correct retries (%)")
    for model, task, after in (("qwen3.5-2b", "dfs", {"format_failure"}), ("qwen3.5-4b", "bfs", {"format_failure", "invalid_action", "context_exhausted"})):
        for component in ("controls_feedback_only", "controls_current_observation"):
            rows = [r for r in requests(component, model, task, "Oracle", "no_history") if r["previous"] in after]
            bad = [r for r in rows if not r["good"]]
            print(model, task, component, f"{share(rows, 'good'):.1f}", f"failed={len(bad)} new_neighbor={sum(r['new_neighbor'] for r in bad)}")


if __name__ == "__main__":
    main()
