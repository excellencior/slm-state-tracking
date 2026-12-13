# Remote GPU experiment runbook

This is the complete routine procedure for `/path/to/cluster-home/mabench`. It runs
one model at a time and stores both Slurm logs and campaign data under
`/path/to/cluster-home/mabench_runs`.

## 1. Select the model

Edit `setup/configs/run.yaml`. Normally only this line changes:

```yaml
model: qwen35_4b
```

Valid names are `qwen3_17b`, `qwen35_2b`, `qwen35_4b`, and `gemma4_e4b`.
Do not edit bundle numbers; they are resolved automatically.

## 2. Inspect and check

```bash
cd /path/to/cluster-home/mabench
./setup/run show
./setup/run check
```

Stop if `check` does not end with `CHECK: PASS`.

## 3. Check the allocated GPU

```bash
./setup/run preflight --submit
```

Read the matching file in `/path/to/cluster-home/mabench_runs/`. Continue only if
the `.out` file reports `RESULT: PASS`; inspect `.err` only when the job fails.

## 4. Download only the selected model

```bash
./setup/run download --submit
```

Wait for this job to complete before inference. The launcher uses the pinned
model revision from the scientific protocol and refuses an inconsistent local
snapshot.

## 5. Run smoke and calibration

Preview first, then submit:

```bash
./setup/run smoke
./setup/run smoke --submit

./setup/run calibrate
./setup/run calibrate --submit
```

Each command submits a serial one-GPU chain. Do not proceed after a failed job.

After reviewing the calibration results, record the selected profiles in the
same small config before burn-in:

```yaml
confirmatory:
  prompt_profile: p1_concise_legacy
  generation_profile: greedy_baseline
```

Burn-in and full inference both use these exact values.

## 6. Run the production-loop burn-in

```bash
./setup/run burnin
./setup/run burnin --submit
```

The default 17 instances exercise one full 16-trajectory wave and one partial
wave. Confirm that every cell completes, normal progress appears in `.out`,
`.err` is empty, and the server log shows concurrent requests.

Check that the projected traces and current model fit below the configured
storage safety limit:

```bash
./setup/run storage
```

Do not start the full run if this check fails.

## 7. Configure and start the full run

Use the measured burn-in rate to set the only unresolved operational value:

```yaml
confirmatory:
  prompt_profile: <selected prompt profile>
  generation_profile: <selected generation profile>
  segment_instances: <safe number completed within 23 hours>
```

The launcher calculates the required number of continuation jobs itself.
Preview the chain, then submit it:

```bash
./setup/run full
./setup/run full --submit
```

The jobs are dependency-chained, checkpointed, and globally serial for the
single allocated GPU. A failed job stops the chain.

## 8. Validate, archive, then clean up

After all four bundles complete:

```bash
./setup/run validate
./setup/run archive
```

The archive command refuses to run unless validation passed, verifies each
compressed archive after writing it, and does not delete source results. Copy
the archives and validation report to durable storage. Only then remove the
reviewed snapshot of the completed model. Never delete the complete model root
or campaign result root. Change `model` in `setup/configs/run.yaml` and repeat
the procedure for the next model.

## Monitoring

```bash
squeue --me
sacct -u "$USER" --starttime today --format=JobID,JobName,State,ExitCode,Elapsed
```

Normal runner progress is in:

```text
/path/to/cluster-home/mabench_runs/<job-name>-<job-id>.out
```

Errors are in the matching `.err` file. vLLM throughput details are in the
stage-specific `server-<job-id>.log` file.

Cell results always use this auditable hierarchy:

```text
cells/<task>/<difficulty>/<condition>/<history-policy>/
```

For example: `cells/bfs/hard/registry/clear_injection/`.
