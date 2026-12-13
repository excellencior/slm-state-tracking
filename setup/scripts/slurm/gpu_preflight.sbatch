#!/usr/bin/env bash
#SBATCH --job-name=slm-gpu-preflight
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=/data/users/%u/mabench_runs/%x-%j.out
#SBATCH --error=/data/users/%u/mabench_runs/%x-%j.err

# This is an additional study preflight. The cluster-supplied check remains
# mandatory and must first be submitted explicitly with: sbatch ~/gpu_test.sbatch
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/users/${USER}/mabench_runs}"
# Do not use the generic PYTHON environment variable: `--export=ALL` commonly
# carries PYTHON=/usr/bin/python3 from the login shell.  The shared setup also
# removes inherited CUDA/conda library paths without changing Slurm's selected
# CUDA_VISIBLE_DEVICES.
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -n "${PROJECT_ROOT}" && -f "${PROJECT_ROOT}/setup/scripts/slurm/runtime_env.sh" ]]; then
  RUNTIME_ENV_SCRIPT="${PROJECT_ROOT}/setup/scripts/slurm/runtime_env.sh"
else
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  RUNTIME_ENV_SCRIPT="${SCRIPT_DIR}/runtime_env.sh"
fi
if [[ ! -f "${RUNTIME_ENV_SCRIPT}" ]]; then
  echo "Cannot locate runtime_env.sh; set PROJECT_ROOT to the checkout root." >&2
  exit 2
fi
# shellcheck source=runtime_env.sh
source "${RUNTIME_ENV_SCRIPT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
mkdir -p "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
mkdir -p "${DATA_ROOT}/preflight"

echo "=== Slurm allocation ==="
echo "job_id=${SLURM_JOB_ID:-unset}"
echo "node=${SLURMD_NODENAME:-$(hostname)}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
echo "python=${PYTHON}"
echo
echo "=== NVIDIA GPU ==="

nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader \
  | tee "${DATA_ROOT}/preflight/gpu-${SLURM_JOB_ID}.csv"

VISIBLE_COUNT="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l | tr -d ' ')"
if [[ "${VISIBLE_COUNT}" != "1" ]]; then
  echo "Expected exactly one Slurm-allocated GPU, saw ${VISIBLE_COUNT}" >&2
  exit 1
fi

"${PYTHON}" - <<'PY'
import importlib.util
if importlib.util.find_spec("torch") is None:
    raise SystemExit(
        "Missing PyTorch in the selected interpreter. Use one CUDA-enabled Python "
        "environment containing torch, vllm, openai, and PyYAML."
    )
import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "FAIL: torch cannot initialize CUDA. Do not start vLLM; provide this "
        "job log to the cluster administrator."
    )
if torch.cuda.device_count() != 1:
    raise SystemExit(
        f"FAIL: torch sees {torch.cuda.device_count()} CUDA devices; expected exactly one."
    )
device = torch.device("cuda:0")
probe = torch.ones(1024, device=device)
torch.cuda.synchronize(device)
if probe.sum().item() != 1024:
    raise SystemExit("FAIL: CUDA tensor allocation returned an unexpected result.")
print("CUDA allocation: PASS")

required = ("vllm", "openai", "yaml")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(
        "Missing shared-ML modules: " + ", ".join(missing) + ". "
        "Install these in a user-owned environment before running the campaign."
    )
print(
    "RESULT: PASS. One allocated GPU, required Python modules, and a real "
    "PyTorch CUDA allocation all work."
)
PY
