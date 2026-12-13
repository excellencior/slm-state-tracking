# Full RTX 5090 follow-up on Windows / WSL 2

Use `./setup/run-5090` for **both BFS with queue injection and DFS without stack
injection**. `./setup/run-dfs` remains the older DFS-only entry point.

The full campaign covers all four pinned models, both difficulties, all four
conditions, both history policies, and 200 matched graphs per cell: **25,600
trajectories**. Models run sequentially; one vLLM server serves all of the current
model's BFS and DFS cells. RAW has no injection; prose, registry, and SRVC expose
the BFS queue. No condition exposes a DFS stack. SRVC verification still checks
only current node and visited set. Together with the historical runs, these are
the two complementary comparisons; the new BFS and DFS runs alone do not receive
equivalent control-state information.

## One-time machine setup

1. Install/start Docker Desktop for Windows. Enable **Use the WSL 2 based engine**
   and **Settings → Resources → WSL Integration** for your Linux distribution.
   Use Linux containers. In Windows PowerShell, `wsl -l -v` should show version 2.
2. Keep the updated repository in the Linux filesystem, such as `~/study`, rather
   than under `/mnt/c/`. Docker recommends Linux storage for WSL bind-mount
   performance. Make sure the checkout includes `setup/run-5090`.
3. Have enough free disk for the vLLM image, four model snapshots, and generated
   traces. Downloads are cached; the first launch can take considerable time.
4. Ensure your Hugging Face account has access to any gated model. If necessary,
   set a read token in the WSL terminal without echoing it:

   ```bash
   read -rsp 'Hugging Face token: ' HF_TOKEN; echo
   export HF_TOKEN
   ```

Docker Desktop supplies GPU container integration; the container supplies its
own CUDA/PyTorch runtime. Do not install a separate Linux NVIDIA display driver
inside WSL. A working `nvidia-smi` confirms host GPU visibility but not that the
container can execute CUDA kernels.

## Launch

From the updated repository in WSL:

```bash
docker compose version
./setup/run-5090
```

The script builds the CPU client, validates manifests, pulls the pinned vLLM
image, performs a real CUDA tensor allocation and computation inside that image,
and then starts the model servers and runs the full matrix. You do not need to
install Python dependencies or start servers manually. Keep Windows awake while
the experiment runs.

Defaults remain **70% VRAM**, **16 concurrent trajectories**, and **32K context**.
For 32 GB nominal VRAM, that is roughly 22.4 GB; the precise budget depends on
CUDA's reported total. This is a memory budget, not a 70% compute-utilization cap.
The CUDA check does not prove every model/context fits: vLLM initialization is
also required, and failure stops visibly without silently reducing the experiment.

Results and logs are under `symmetric_followup_5090_runs/`, separate from older
DFS and H100 runs. To resume saved checkpoints and skip completed cells, run the
same command again. Inspect failure logs before retrying. Do not run the DFS-only
and full launchers simultaneously on this GPU.

Optional settings (use absolute Linux paths):

- `DFS_OUTPUT_DIR`: results directory.
- `DFS_HF_CACHE`: Hugging Face cache; default `~/.cache/huggingface`.
- `DFS_GPU_DEVICE`: device index; default `0`.

`./setup/run-5090 --plan` builds the CPU client and prepares all manifests without
starting GPU inference. Changing the protocol under an existing output directory
is rejected; use a new output directory for a different experiment.

References: [Docker GPU support](https://docs.docker.com/desktop/features/gpu/),
[Docker WSL best practices](https://docs.docker.com/desktop/features/wsl/best-practices/),
and [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
