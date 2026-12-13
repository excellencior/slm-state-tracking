#!/usr/bin/env python3
"""Check AQA-Bench progress by reading JSON result files. Read-only, no AQA imports."""

import json, os, sys, glob
from datetime import datetime

BOLD, GREEN, YELLOW, RED, CYAN, DIM, RESET = (
    "\033[1m", "\033[92m", "\033[93m", "\033[91m", "\033[96m", "\033[2m", "\033[0m"
)
TASKS = ["binary_search", "bfs", "dfs"]
CONDITIONS = ["no_thinking_normal", "no_thinking_hard", "thinking_normal", "thinking_hard"]


def bar(done, total, w=30):
    f = int(w * done / total) if total else 0
    return f"[{'█'*f}{'░'*(w-f)}]"


def check(results_dir, target_n):
    print(f"\n{BOLD}{'═'*65}{RESET}")
    print(f"  {BOLD}AQA-Bench Progress{RESET}  {DIM}{results_dir}{RESET}")
    print(f"  {DIM}{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  target: {target_n} per task{RESET}")
    print(f"{BOLD}{'═'*65}{RESET}\n")

    total_done, total_all = 0, 0

    for cond in CONDITIONS:
        cond_dir = os.path.join(results_dir, cond)
        if not os.path.isdir(cond_dir):
            continue

        thinking = "no_thinking" not in cond
        diff = "HARD" if "hard" in cond else "NORMAL"
        print(f"  {BOLD}{CYAN}{'🧠 Thinking' if thinking else '⚡ No-Thinking'} | {diff}{RESET}")

        for task in TASKS:
            done, src, mtime = 0, "", ""

            # 1. Final per-task result from main.py
            f = os.path.join(cond_dir, f"{task}_results.json")
            if not os.path.isfile(f):
                # 2. Per-task subdir: prefer final, fall back to interim
                for name in ["results_final.json", "results_interim.json"]:
                    f = os.path.join(cond_dir, task, name)
                    if os.path.isfile(f):
                        break
                else:
                    f = None

            if f and os.path.isfile(f):
                try:
                    with open(f) as fh:
                        data = json.load(fh)
                    done = len(data.get("single_results", []))
                    src = os.path.basename(f)
                    mtime = datetime.fromtimestamp(os.path.getmtime(f)).strftime("%H:%M:%S")
                except Exception:
                    pass

            pct = done / target_n * 100 if target_n else 0
            if done >= target_n:
                icon = f"{GREEN}✓{RESET}"
                color = GREEN
            elif done > 0:
                icon = f"{YELLOW}⟳{RESET}"
                color = YELLOW
            else:
                icon = f"{RED}✗{RESET}"
                color = RED

            pct_s = f"{color}{pct:5.1f}%{RESET}"
            extra = f"  {DIM}[{src} @ {mtime}]{RESET}" if src else ""
            print(f"    {icon} {task:<15} {bar(done, target_n)} {pct_s}  ({done:>3}/{target_n}){extra}")

            total_done += done
            total_all += target_n

        print()

    if total_all:
        pct = total_done / total_all * 100
        color = GREEN if pct >= 100 else YELLOW if pct > 0 else RED
        print(f"  {BOLD}Overall: {total_done}/{total_all} {bar(total_done, total_all, 40)} {color}{pct:.1f}%{RESET}{RESET}\n")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Check AQA-Bench progress")
    p.add_argument("results_dir", nargs="?", default=None)
    p.add_argument("-n", "--target", type=int, default=300,
                   help="Target instances per task (default: 300)")
    a = p.parse_args()

    d = a.results_dir or max(glob.glob("results/*/"), key=os.path.getmtime, default=None)
    if not d or not os.path.isdir(d):
        print(f"{RED}No results directory found.{RESET}")
        sys.exit(1)
    check(d.rstrip("/"), a.target)
