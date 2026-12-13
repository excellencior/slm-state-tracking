#!/usr/bin/env bash
#SBATCH --job-name=slm-symmetric
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=20:00:00
#SBATCH --signal=B:USR1@1800
set -euo pipefail
: "${PROJECT_ROOT:?Submit through setup/run-h100}"
: "${CAMPAIGN_CONFIG:?Missing campaign config}"
: "${LANE:?Missing lane index}"
source "${PROJECT_ROOT}/setup/scripts/slurm/runtime_env.sh"
export PYTHONPATH="${PROJECT_ROOT}"
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
mkdir -p "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
cd "${PROJECT_ROOT}"
exec "${PYTHON}" -m setup.runner.h100_campaign \
  --project-root "${PROJECT_ROOT}" --config "${CAMPAIGN_CONFIG}" --execute --lane "${LANE}"
