# H100 model-managed-memory follow-up

This is the memory component of the combined H100 follow-up. It reuses the existing
pinned model cache, graph selection, generation settings, and two-lane H100
runner. It does not resume or overwrite the previous study's result directory.

## Run

The repository-root `.env` is already populated for the existing H100 paths.
On a fresh checkout, copy `.env.example` to `.env`; it contains no credentials.
The launcher reads `.env` automatically (or the file named by `H100_ENV_FILE`).

From the updated repository on the cluster:

```bash
./setup/run-h100             # preview all 32,000 trajectories
./setup/run-h100 --submit    # submit both combined jobs
```

Each job uses one H100, 95% VRAM, **64 concurrent trajectories**, 64 server
sequences, a 32K context, and a 20-hour time limit. It checkpoints at 19h30.
The lanes retain the established model split:

- Lane 0: Qwen3-1.7B and Qwen3.5-2B.
- Lane 1: Qwen3.5-4B and Gemma-4-E4B.

The two variants each cover both BFS and DFS, normal and hard, 200 graphs per
cell, across four models: **6,400 trajectories**, 3,200 per lane. The same jobs
also run the 25,600 symmetric state-support trajectories, for **32,000 total**,
16,000 per lane. A single model
is served at a time within each lane, with 64 independent trajectory workers.
Runtime completion within one allocation has not been measured for this new
response format. Re-submit a checkpointed lane with `--lane 0 --submit` or
`--lane 1 --submit`; completed cells and checkpointed instances are reused.

## Prompt variants

- `configs/prompts/p1_model_memory_injection.yaml`: full history plus the latest
  model-written memory.
- `configs/prompts/p1_model_memory_memory_only.yaml`: the system prompt, current
  observation/action feedback, and latest memory, without earlier conversation
  turns. Complete logs are still saved for analysis.

Both retain the canonical `p1_concise_legacy` traversal steps, including its
queue/stack references. Only the observation clarification, memory/history
instructions, and JSON output contract differ from that base. No memory field
schema or content is supplied by the harness.

Each response contains exactly `next_node` (a nonnegative integer) and `memory`
(an arbitrary JSON object). The memory object fully replaces the prior object.
It may contain nested lists, objects, strings, numbers, booleans, and null.

## Storage and failure contract

- Memory starts empty for every graph and is private to each worker trajectory.
- Limit: **1,024 tokens**, counted on the compact ASCII-escaped JSON object using
  the selected model's pinned local tokenizer, without special tokens. The limit
  is configured in each experiment YAML and rendered into its resolved prompt.
- Valid memory is retained even if the selected node is an invalid graph action.
  The next observation confirms or rejects the move; no memory contents are
  automatically corrected from ground truth.
- Malformed JSON, duplicate keys, invalid field types, nonfinite numbers, and
  oversized memory reject the whole response. The previous memory is retained;
  the existing task retry budget applies. No additional retry allowance is added.
- The full-history variant retains old memory snapshots inside earlier assistant
  responses. Its total context can therefore grow beyond the current store's
  limit. Context exhaustion is recorded, not silently truncated.

The manifest uses `traversal_model_memory_v1` while selecting the original
`traversal_vi_v1` graph indices. The cell's `raw` condition means **no harness
state injector**; it does not mean model-managed memory is disabled. Both the
manifest and per-trajectory `env.model_memory` identify the memory treatment.

Request traces retain original visible JSON, memory before/after, acceptance or
rejection, memory size, history-turn count, API usage, and latency. The existing
traversal evaluator still scores the selected node and algorithm adherence.

## Environment and provenance

`.env` configures the new result root, model-cache root, Python runtime, Slurm
partition, and GPU resource request. Resolved values are exported into both jobs;
changing `.env` after submission does not change those submitted values.

Resource limits, memory size, prompts, and graph selection remain in the hashed
YAML/manifests. Use a new output root if changing the experiment contract. The
default combined output root is `/path/to/cluster-home/mabench_runs/combined_followup_h100`
(`H100_RUN_ROOT`). The existing `./setup/run-h100` command launches the full
combined campaign, including these memory variants.

Local tests use a mocked inference API with real BFS/DFS environments. They
verify protocol execution and isolation, not actual model quality or H100 speed.
