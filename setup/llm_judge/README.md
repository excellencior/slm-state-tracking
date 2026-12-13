# LLM-Judge pipeline

This directory contains the single supported qualitative-evaluation workflow.
Use the repository-level `./setup/judge` command; the Python modules here are
implementation details.

## Workflow

```bash
# 1. Select 20 shared problem IDs per task/difficulty stratum.
./setup/judge sample

# 2. Build blinded, normalized packages for all 2,560 selected trajectories.
./setup/judge prepare \
  long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20/sampling_manifest.json

# 3. Audit the packages before spending judge compute.
./setup/judge validate \
  long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20

# 4. Canary one package, then continue in bounded resumable batches.
./setup/judge run \
  long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20 \
  --source-model qwen3-1.7b --task bfs --difficulty hard \
  --condition raw --history-policy clear_injection --limit 1

./setup/judge run \
  long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20 \
  --source-model qwen3-1.7b --task bfs --difficulty hard \
  --condition raw --history-policy clear_injection

# 5. Inspect progress at any time.
./setup/judge status \
  long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20

# 6. After the primary pass, repeat a deterministic 10% reliability subset.
./setup/judge run \
  long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20 \
  --repeat-pass --repeat-fraction 0.10 --repeat-seed 20260921

# 7. Audit, join, and extract the completed evaluation.
./setup/judge extract \
  long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20
```

The repeat pass selects exactly `round(2560 * 0.10) = 256` blind IDs using the
fixed seed `20260921`. It is resumable: completed `attempt_002` judgments are
skipped when the same command is run again.

`run` first partitions the requested selection into completed and unfinished
items. It prints that resume plan, sends only unfinished items to the judge,
and never calls an item whose target attempt already has `judgment.json`.
Interrupted or failed items remain unfinished and are retried. The command
stops at the first failed call. Re-running the same command therefore resumes
safely. Use `--limit` until the judge model, latency, and quota behavior are
established.

`extract` never changes campaign packages or judgments. It joins each blinded
judgment to its withheld treatment and objective metrics, verifies completeness
and pairing, and writes lossless trajectory data, exact-cell summaries, failure
distributions, paired contrasts, repeat reliability, and provenance hashes to
`long_horizon_results/llm_judge/analysis/<campaign-name>/`.

## Campaign layout

```text
campaigns/paired_seed_20260915_n20/
├── sampling_manifest.json       # treatment-aware selection; never sent to judge
├── campaign.json                # randomized blinded package index and hashes
├── packages/<blind-id>/
│   ├── judge_input.json          # normalized blinded trajectory
│   ├── submitted_prompt.txt      # exact prompt sent to the judge
│   └── objective_metrics.withheld.json
└── judgments/<blind-id>/
    ├── attempt_001/              # primary judgment and AGY provenance
    └── attempt_002/              # optional reliability repeat
```

The sampler ranks dataset IDs by SHA-256 using the frozen seed. It requires all
128 cells, 200 unique trajectories per cell, and identical case sets across
every model/condition/history comparison within each task and difficulty.

Objective outcomes, model identity, condition, and history-policy labels remain
in the withheld sidecar. They are joined only after qualitative judging.

## Completed 32k H100 follow-up

The completed `combined_followup_h100` campaign contains 32,000 trajectories
in 160 cells: symmetric BFS-with-queue and DFS-without-stack state-support
arms, plus model-managed memory with full history and memory-only context.
With 20 shared IDs per task/difficulty, it produces 3,200 primary judgments
and 320 deterministic reliability repeats.

```bash
./setup/judge sample \
  --design combined_followup_h100 \
  --results-root /path/to/combined_followup_h100
```

The sampler requires all 32,000 trajectories, exactly 200 unique cases in
every cell, and identical paired case IDs before it writes the manifest.

For the full resumable workflow, use the single launcher:

```bash
./setup/run-combined-followup-judge
```

It creates the frozen sample and blinded packages once, resumes unfinished
primary calls, then resumes the deterministic repeat pass and extracts the
results. Re-running the same command is safe. A campaign lock prevents two
launchers from judging the same trajectory concurrently. `JUDGE_MODEL`,
`AGY_BIN`, and `JUDGE_TIMEOUT` may be set in the environment when needed.
Hard timeouts retry three times by default. If AGY reports the five-hour usage
limit, the launcher waits 30 minutes, checks again, and resumes from the first
unfinished judgment when quota is available. Override these controls with
`JUDGE_TIMEOUT_RETRIES`, `JUDGE_RETRY_DELAY`, or `QUOTA_CHECK_INTERVAL`.
Transient AGY connection failures (including TLS verification errors) use the
same bounded retry count and 30-minute wait cycle. Other failures stop the run
for inspection.
The combined launcher runs three independent AGY judgments concurrently by
default (`JUDGE_WORKERS=3`). Each judgment keeps its own files and resume marker.
The local default result root is `latest_run`; pass another result root as the
first argument only when the campaign is stored elsewhere.
`./setup/judge status <campaign-dir>` reports the primary pass and the 10%
repeat pass separately, including judgments waiting for quota.

## Memory-responsibility H100 follow-up

The follow-up keeps the same judge model, prompt, rubric, seed, shared-problem
sampling, reserve set, blinding, and 10% reliability repeat. Its eight arms
also form 128 cells, so 20 shared IDs per task/difficulty again produce 2,560
primary judgments.

After the six campaign variants have finished and the campaign result root is
available locally, prepare it with:

```bash
./setup/judge sample \
  --design memory_responsibility_v2 \
  --results-root /path/to/memory_responsibility_h100

./setup/judge prepare \
  long_horizon_results/llm_judge/campaigns/memory_v2_paired_seed_20260915_n20/sampling_manifest.json \
  --results-root /path/to/memory_responsibility_h100

./setup/judge validate \
  long_horizon_results/llm_judge/campaigns/memory_v2_paired_seed_20260915_n20
```

The sampler reads the resolved bundle manifests rather than guessing run IDs.
It requires all 25,600 trajectories, exactly 200 unique cases in every cell,
and identical case IDs across all eight arms before producing a manifest.
Extraction additionally writes paired contrasts for each of the seven other
arms against retained-history RAW, using those same shared problem IDs.

For the backed-up local H100 results, `./setup/run-memory-v2-judge` is the
resumable single-command entry point. It defaults to
`latest_run/memory_responsibility_h100`, runs the same frozen judge and 10%
repeat workflow as the combined follow-up, and uses three concurrent judge
calls. The analysis plan and history-prompt caveat are recorded in
`analysis/memory_responsibility_h100/README.md`.
