# Long-horizon SLM study runner

This package evaluates SLM reliability in algorithmic, multi-turn BFS and DFS
environments. `AQA-Bench/` supplies the task environment; the research study is
defined by the independent protocol under `setup/`.

## Routine interface

Edit only [`configs/run.yaml`](configs/run.yaml) during normal cluster work,
then use:

```bash
./setup/run show
./setup/run check
./setup/run preflight --submit
./setup/run download --submit
./setup/run smoke --submit
./setup/run calibrate --submit
./setup/run burnin --submit
./setup/run storage
./setup/run full --submit
./setup/run validate
./setup/run archive
```

To add a disjoint second 100-case shard to an already completed 100-case model
run while the protocol target is 200, preview and then submit:

```bash
./setup/run extend --model qwen35_4b --from-instances 100 --to-instances 200
./setup/run extend --model qwen35_4b --from-instances 100 --to-instances 200 --submit
```

The command verifies the completed source manifests and writes only the missing
cases under `confirmatory_extensions/`; it never edits the original results.

Commands without `--submit` only preview the Slurm jobs. The front end resolves
the selected model's internal bundle indices automatically.

The detailed experiment protocol remains frozen in
`configs/experiments/slm_long_horizon_vi_v1.yaml`; it should not be edited as a
day-to-day launch file. Low-level runners under `scripts/slurm/` are internal
and retained for reproducibility and debugging.

## Condition terminology

The fourth research condition is **State Report Verification and Correction
(SRVC)**.
It extends the structured Registry reminder by requiring the model to report
its believed current node and visited set. The harness checks that explicit
report against the same-turn environment state and supplies targeted corrective
feedback on the following turn when the report is wrong, missing, or malformed.
This tests explicit state articulation, deterministic verification, and
feedback-driven recovery; it does not verify the model's entire free-form
reasoning or certify its selected action.

Existing manifests and result directories use `vi` as SRVC's frozen internal
identifier. Keeping that ID prevents a terminology correction from changing
manifest hashes or fragmenting otherwise identical runs.

Every cell is isolated at:

```text
results/v1/<run-id>/cells/<task>/<difficulty>/<condition>/<history-policy>/
```

Example: `cells/bfs/hard/registry/clear_injection/`.

See [`REMOTE_GPU_EXPERIMENT_RUNBOOK.md`](REMOTE_GPU_EXPERIMENT_RUNBOOK.md) for
the short, ordered cluster procedure.

## LLM-Judge workflow

The supported qualitative-evaluation entry point is `./setup/judge`. It creates
a deterministic paired sample, prepares blinded trajectory packages, runs AGY
in resumable bounded batches, reports progress, and validates all artifacts.
The prepared primary campaign contains 20 shared cases per task/difficulty
stratum (2,560 trajectories total), plus a frozen disjoint reserve list.

See [`llm_judge/README.md`](llm_judge/README.md) for the exact commands and
artifact layout.

## Analysis reports

Derived, paper-facing reports are kept outside the runtime package:

- [`../analysis/CELL_PERFORMANCE_RESULTS.md`](../analysis/CELL_PERFORMANCE_RESULTS.md)
  reports objective performance for every completed confirmatory cell.
- [`../analysis/TOKEN_BUDGET_CONTEXT_ANALYSIS.md`](../analysis/TOKEN_BUDGET_CONTEXT_ANALYSIS.md)
  analyzes completion-cap contact and server-context pressure by model and cell.
- [`../analysis/LLM_AS_JUDGE_METRICS.md`](../analysis/LLM_AS_JUDGE_METRICS.md)
  defines the focused four-metric reasoning evaluation and its canonical prompt.

## Full RTX 5090 follow-up (BFS queue + DFS no stack)

Run `./setup/run-5090` for the full 25,600-trajectory campaign across all four
models. It uses 70% VRAM, 16 concurrent trajectories, and a Docker server/client
setup. Outputs go to `symmetric_followup_5090_runs/`; rerunning resumes saved work.
See [the WSL setup and launch guide](RTX_5090_WSL.md) for Windows/Docker prerequisites.

## DFS follow-up on an RTX 5090 (Docker, no Slurm)

Run from the checkout on the GPU machine:

```bash
./setup/run-dfs
```

Requires Docker Compose v2 with `up --wait`, NVIDIA Container Toolkit, a working
NVIDIA driver, Internet access for initial image/model downloads, and access to
the pinned Hugging Face models. Export `HF_TOKEN` if a model requires approval.
The existing `~/.cache/huggingface` cache is reused. No host Python setup is needed.

The launcher builds a CPU client, verifies a real CUDA allocation in the server
image, prepares immutable manifests, then serves and evaluates each of the four
models sequentially. It runs DFS only: 200 matched graphs × two difficulties ×
four conditions × two history policies × four models = **12,800 trajectories**.
The raw condition is rerun as well. Prompts, model revisions, generation settings,
32,768-token context, and graph selections match the original protocol.

`configs/experiments/dfs_no_stack_5090.yaml` explicitly disables stack injection
for prose, registry, and SRVC. Only current node and visited set are supplied;
internal DFS environment state is retained. The original protocol remains usable
with its original stack behavior. The new setting is included in manifest hashes.

GPU memory utilization is **0.70** (70% of VRAM, not a compute-utilization cap).
The server uses the official `vllm/vllm-openai:v0.18.0` image and one GPU, with
16 client trajectories in flight and at most 16 server sequences. Initialization checks will fail visibly if the
model/context cannot fit; the launcher does not silently quantize or shorten context.

Outputs, checkpoints, manifests and server/client logs go to the Git-ignored
`dfs_no_stack_runs/`, separate from historical runs. Rerunning the command skips
completed cells and resumes saved checkpoints, rejecting manifest mismatches.
Do not run two copies against the same output directory. A failed model stops
the campaign and shuts down its server; inspect logs before retrying.

Optional environment settings: `DFS_OUTPUT_DIR` (absolute result path),
`DFS_HF_CACHE` (absolute cache path), and `DFS_GPU_DEVICE` (GPU index, default 0).
`./setup/run-dfs --plan` builds the client and validates all manifests without
starting the GPU server. The Docker network is private; no host API port is needed.

## Two-job H100 follow-up: symmetric state support and model-managed memory

On the cluster login node, from the updated checkout:

```bash
./setup/run-h100 --submit
```

This submits **exactly two independent Slurm jobs**, each requesting one H100
and at most **20 hours**. No Docker is needed on the cluster: each job starts
one native vLLM HTTP server and runs the CPU client against it. The configured
runtime and pinned model cache reuse the existing cluster setup.

`configs/h100_followup.yaml` defines the paths and two disjoint model groups:

| Job | Models | Follow-ups | Trajectories |
| --- | --- | --- | ---: |
| 0 | Qwen3-1.7B, Qwen3.5-2B | All four groups below | 16,000 |
| 1 | Qwen3.5-4B, Gemma4-E4B | All four groups below | 16,000 |

| Group | Cells × problems | Trajectories |
| --- | ---: | ---: |
| DFS without stack injection | 64 × 200 | 12,800 |
| BFS with queue injection | 64 × 200 | 12,800 |
| Model-managed memory plus full history, BFS and DFS | 16 × 200 | 3,200 |
| Model-managed memory without earlier history, BFS and DFS | 16 × 200 | 3,200 |
| **Total** | **160 × 200** | **32,000** |

`run-h100` reads the repository-root `.env` (template: `.env.example`).
`H100_RUN_ROOT` selects the combined output root. `run-h100` is the single
launcher for the complete 32,000-trajectory campaign.

Both jobs use **95% GPU memory**, 64 concurrent trajectories / server sequences,
and the original 32,768-token context. Each model is loaded once per job and
serves all four groups. The RTX 5090 Docker setup remains at 70% and 16 workers.

The symmetric H100 protocols are `experiments/dfs_no_stack_h100.yaml` and
`experiments/bfs_queue_h100.yaml`. They preserve the four conditions, both history
policies, both difficulties, all four pinned models, and 200 matched graph IDs
per cell. RAW is rerun too. Injection settings are included in manifest hashes;
new outputs are isolated under `mabench_runs/combined_followup_h100/`.

The additional protocols are `experiments/model_memory_injection_h100.yaml`
and `experiments/model_memory_memory_only_h100.yaml`. They use version-1-based
prompts, the same graph IDs and generation settings, and a 1,024-token
model-written store without harness-authored state injection. See
[the memory protocol contract](H100_MODEL_MEMORY.md) for parsing, history, and
storage behavior. Existing result directories and individual experiment
configurations are preserved.

The two complementary comparisons are:

- Previous BFS (current node + visited) vs new DFS without stack: neither receives
  algorithm control state.
- New BFS with queue vs previous DFS with stack: both receive algorithm control
  state. This matches the presence of control state, not its information content
  or the difficulty of the two tasks.

The BFS queue is front-first. Before each action it contains discovered,
unvisited nodes, including the current node's newly observed neighbors. New
neighbors are appended in ascending order. On an accepted out-of-order move,
the actual destination is removed and remaining discovery order is preserved;
revisits do not duplicate entries. Invalid retries do not advance it. Only
adjacency of reached nodes is used, even though the environment stores the full
graph. Prose, registry, and SRVC expose the same queue; RAW exposes nothing.
SRVC still verifies only current node and visited set, just as in the old runs.
BFS scoring remains the existing AQA frontier-based scorer; this change does
not reinstate strict FIFO scoring.

At **19h30**, a timer and Slurm's pre-deadline signal request a checkpoint after
the current worker wave, leaving 30 minutes for saving and shutdown. Completed
cells are skipped on a retry, and a clean checkpoint is required for an unfinished
bundle. Server subprocesses are cleaned up on completion, checkpoint, or failure.
The previous BFS+DFS logs total about 59.7 GPU-hours at concurrency 16, so finishing
in two 20-hour jobs at concurrency 64 is a throughput target, **not a guarantee**.
The changed injections can also change trajectory lengths, and this combined
campaign adds another 6,400 trajectories. Two initial jobs do not guarantee that
all 32,000 trajectories finish within one allocation per lane.

Check `lane-0.status.json` and `lane-1.status.json` in the output root. A job can
exit cleanly with `state: checkpointed`; only `state: complete` means its entire
lane finished. If necessary, resume just the unfinished lane:

```bash
./setup/run-h100 --lane 0 --submit
```

That is an additional job; the launcher does not silently submit continuations.
A hard timeout or failed bundle without a clean resume marker requires inspecting
the logs/checkpoints before recovery. The launcher does not treat it as complete.

`./setup/run-h100` previews both jobs without submitting or writing results.
`--config PATH` selects a different campaign configuration. Do not change the
protocol/runtime settings under an existing output root: manifest checks reject
that; choose a new `run_root` for a different experiment. A per-lane lock prevents
concurrent retries from modifying the same checkpoints.
