#!/usr/bin/env bash
#SBATCH --job-name=slm-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/data/users/%u/mabench_runs/%x-%j.out
#SBATCH --error=/data/users/%u/mabench_runs/%x-%j.err

# Run the production manifest expansion and every cell in one bundle with two
# fixed deterministic graphs per cell. Submit all 16 bundles serially on this
# single-GPU cluster; do not use it as a simplified mock path.
set -euo pipefail
: "${BUNDLE_INDEX:?Set BUNDLE_INDEX to one value in 0..15}"

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
DATA_ROOT="${DATA_ROOT:-/data/users/${USER}/mabench_runs/smoke}"
export LHM_MODEL_ROOT="${LHM_MODEL_ROOT:-/data/users/${USER}/long_horizon_models}"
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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
PROTOCOL="${PROJECT_ROOT}/setup/configs/experiments/slm_long_horizon_vi_v1.yaml"
SPLIT="${PROJECT_ROOT}/setup/configs/splits/traversal_v1.json"
MANIFEST="${DATA_ROOT}/manifests/bundle-$(printf '%02d' "${BUNDLE_INDEX}").json"
PORT="$((19000 + (SLURM_JOB_ID % 1000)))"
API_BASE="http://127.0.0.1:${PORT}/v1"

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${LHM_MODEL_ROOT}}"
export HF_HUB_OFFLINE=1
mkdir -p "${DATA_ROOT}/manifests" "${DATA_ROOT}/server_commands" \
  "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

BASE_ARGS=(
  --project-root "${PROJECT_ROOT}" --protocol "${PROTOCOL}" --split "${SPLIT}"
  --bundle-index "${BUNDLE_INDEX}" --output-root "${DATA_ROOT}"
  --manifest-out "${MANIFEST}" --api-base "${API_BASE}" --smoke-instances 2
)
"${PYTHON}" -m setup.runner.run_matrix "${BASE_ARGS[@]}" --prepare-only

SERVER_PID=""
cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT TERM INT

"${PYTHON}" -m setup.runner.serve \
  --manifest "${MANIFEST}" --project-root "${PROJECT_ROOT}" --port "${PORT}" \
  --command-record "${DATA_ROOT}/server_commands/server-${SLURM_JOB_ID}.json" \
  > "${DATA_ROOT}/server-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID="$!"
"${PYTHON}" -m setup.runner.wait_for_vllm --api-base "${API_BASE}" --timeout-seconds 600
"${PYTHON}" -m setup.runner.run_matrix "${BASE_ARGS[@]}"
