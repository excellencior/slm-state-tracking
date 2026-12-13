# Retry-observation control correction — 26 October 2026

The previous external-state/RAW harness returned only error feedback after an invalid action. Under `no_history`, that removed the current adjacency observation from the retry. The model-memory path already rebuilt the observation on every request.

This separately versioned control rerun reissues the same current adjacency after an invalid or malformed reply. It preserves feedback, action legality, scoring, state updates, prompts, graph IDs, model revisions, generation settings, history handling, and serving settings. Old configurations default to `legacy_feedback_only`; new configurations opt into `execution.retry_observation_policy: current_observation_v1`. Historical data remain unchanged and must be labeled with their original observation policy.

| Factor | Values |
|---|---|
| Controls | RAW; oracle state |
| Context | Retained history; no history |
| Models / tasks / difficulties | 4 / BFS and DFS / normal and hard |
| Problems per cell | 200, identical paired dataset IDs |
| Total | 2 × 2 × 4 × 2 × 2 × 200 = **12,800 trajectories** (64 cells) |
| Execution | 64 concurrent trajectories; 16 CPUs; 1 H100 per job; 20-hour limit |
| Lane 0, job 2624 | Qwen3-1.7B and Qwen3.5-2B; resumes 6,400 trajectories |
| Lane 1, job 2625 | Qwen3.5-4B and Gemma-4-E4B-IT; 6,400 trajectories |

Oracle retains the prior memory-responsibility definition: BFS queue and DFS stack are supplied. RAW supplies neither. This is distinct from the older complementary BFS-queue/DFS-no-stack experiment. The 12,800 history-neutral model-memory trajectories already contain per-request observations and are not rerun. A corrected eight-arm comparison therefore combines 12,800 new controls with 12,800 existing corrected model-memory trajectories, with separate campaign provenance.

## Locations and checks

- Frozen remote source: `/path/to/cluster-home/mabench_retry_observation_20261026`
- Config: `setup/configs/h100_retry_observation.yaml`
- Remote output: `/path/to/cluster-home/mabench_runs/retry_observation_h100`
- Local output after verified copy: `latest_run/retry_observation_h100`
- Source snapshot hashes and preflight: `SOURCE_SHA256.json` and `preflight.json` in the remote output.
- Local comparison against all 32 original bundle manifests: `paper/results/retry_observation_preflight/comparability.json`.

Progress on the server:

```bash
ssh gpu 'cd /path/to/cluster-home/mabench_retry_observation_20261026 && /path/to/conda/envs/vllm/bin/python3 -m setup.scripts.check_retry_observation /path/to/cluster-home/mabench_runs/retry_observation_h100'
```

The scheduled check and automatic judge handoff were cancelled at the user's request. When the GPU run has finished, manually run this command **on the device with VPN/SSH access**:

```bash
cd ~/My/study
./setup/collect-retry-observation-results
```

The collector refuses active GPU jobs or incomplete/invalid results. It checks all 64 cells and retry observations, resumes the copy without deletion, compares file checksums, and validates locally. It writes only to `latest_run/retry_observation_h100` and `long_horizon_results/transfer_audits/retry_observation_h100`. The older `setup/run-retry-observation-handoff` name is now an alias for this collector; it cannot start judging. Nothing is deleted remotely.

To migrate to the **older judging device**, transfer the current study repository (including the updated `setup` directory and the single `latest_run/retry_observation_h100` result directory) to that device. The collector's two validation reports remain in `long_horizon_results/transfer_audits/retry_observation_h100`. No model weights are in the result directory. Keep the same relative layout under the study root; paths in the old machine's home directory may differ. Re-run the collector before leaving this device if an earlier copy was interrupted.

On the older device, sign into the same AGY account, ensure `agy` is available, and manually start the complete judge workflow:

```bash
cd ~/My/study
./setup/run-retry-observation-judge
```

Alternatively, keep the results and judge campaign on the SSD attached to the new device and invoke AGY on the older laptop over SSH. The old laptop must be reachable at `user@judge-host`; `setup/agy-over-ssh` uses the dedicated key `~/.ssh/study_agy_remote` and the frozen 1.7 KB schema already copied to `~/.cache/study-agy-bridge/llm_judge.schema.json`. The wrapper verifies that schema on both machines and passes each blinded prompt through SSH stdin. It leaves trajectories, judgments, and checkpoint files on the SSD. After all 12,800 trajectories have been collected, run on the new device:

```bash
cd ~/My/study
AGY_BIN="$PWD/setup/agy-over-ssh" ./setup/run-retry-observation-judge
```

The standard paired judge cannot start against a partial result copy; its inventory check requires all 64 cells. The SSH bridge can be tested at any time with `./setup/agy-over-ssh --version`.

### Early judging of complete cells

The current partial copy contains 26 complete cells (5,200 trajectories). Its deterministic 20-per-cell sample was prepared as a separate 520-package campaign at `long_horizon_results/llm_judge/campaigns/retry_observation_partial_paired_seed_20260915_n20`. The selected problem IDs exactly match the previous frozen paired campaigns. Only primary judgments run at this stage; the 10% repeat sample is drawn from the complete 1,280-package campaign later. The SSH-based user service was stopped because AGY's native login is separate from SSH login. A minimal 147 MB judge workspace was copied to the older laptop at `~/My/study`, using `setup/rsync-retry-judge-minimal.filter`; no raw trajectories or model weights were transferred. On the older laptop, start AGY natively and run:

```bash
cd ~/My/study
./setup/run-retry-observation-partial-judge
```

The runner has three parallel workers, uses the frozen judge model/rubric/schema, and resumes completed judgments. It retries quota or temporary connection outages every 30 minutes. To inspect progress, run `./setup/judge status long_horizon_results/llm_judge/campaigns/retry_observation_partial_paired_seed_20260915_n20` on the older laptop. The filter intentionally excludes `judgments/` on repeat transfers so a new package sync cannot overwrite work done there.

When the full GPU result set is available, copy the older laptop's completed partial `judgments/` back to this SSD before preparing the full judge campaign. `./setup/run-retry-observation-judge` prepares the complete frozen sample, checks every partial package hash and judgment provenance, copies matching completed primary judgments into the final campaign, then judges the remaining primaries and all deterministic repeats. It refuses promotion if a sampled source or prompt changed. For a fully native judge on the older laptop, prepare and promote the complete campaign on the SSD first, then transfer only its blinded packages and campaign metadata there; no raw GPU results are needed on the older laptop.

### 31 October: 58-cell early judge extension

The completed GPU output reached 58 cells (11,600 trajectories); the remaining six cells are queued in Slurm job 2678. The new complete cells yield 640 additional selected trajectories, so `retry_observation_partial58_paired_seed_20260915_n20` contains 1,160 blinded packages. Its 520 overlapping package IDs and prompt hashes match the prior partial campaign exactly. The older laptop now has those packages and 520 validated judgments promoted into the new campaign; 640 primary judgments remain. Only prepared packages and small runner scripts were transferred with `setup/rsync-retry-judge-partial58.filter`; no raw GPU trajectories were sent to the old laptop. Start the next native AGY pass on that laptop with:

```bash
cd ~/My/study
./setup/run-retry-observation-partial-judge long_horizon_results/llm_judge/campaigns/retry_observation_partial58_paired_seed_20260915_n20
```

The runner uses the same three-worker AGY path, frozen rubric/schema, Claude Opus 4.6 Thinking model, resume and 30-minute quota checks as earlier judge campaigns. The 10% deterministic repeat pass must wait for the full 1,280-package campaign because its exact repeat IDs depend on the full set. When all 12,800 GPU trajectories complete, pull the old laptop's partial58 `judgments/` back to the SSD and promote them into the full campaign before judging the final 120 primary packages and 128 full-campaign repeats.

The wrapper checks that all 12,800 trajectories and retry observations are present **before** sampling or using judge quota. It uses the existing `run-memory-v2-judge` workflow: frozen prompt and schema, the same input formatter and blinding, Claude Opus 4.6 Thinking, three workers, seed 20260915, 20 paired cases per cell plus reserves, and deterministic 10% repeats (seed 20260921). Scope: **1,280 primary judgments + 128 repeats**. The new design changes only the expected four-arm inventory. Sampling was verified against the previous memory-responsibility campaign's selections.

To keep it running after you close the terminal, launch it in `tmux` (or `nohup`). If it is interrupted, execute **the same script** again. The campaign's lock prevents duplicate runners, the sampling and blinded packages are reused, and completed judgment files are skipped. The shared runner retries temporary AGY connection errors and timeouts, then checks quota every 30 minutes when it is exhausted; it continues from the next unfinished judgment when AGY accepts calls again. An interrupted repeat pass resumes similarly. A non-transient malformed judgment stops with its files retained for diagnosis.

```bash
./setup/judge status long_horizon_results/llm_judge/campaigns/retry_observation_paired_seed_20260915_n20
```

The judge writes only under `long_horizon_results/llm_judge/campaigns/retry_observation_paired_seed_20260915_n20` and its corresponding analysis output. The frozen prompt and output schema hashes are checked at startup.
