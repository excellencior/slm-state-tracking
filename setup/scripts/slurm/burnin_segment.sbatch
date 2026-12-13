#!/usr/bin/env bash
#SBATCH --job-name=slm-burnin
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/data/users/%u/mabench_runs/%x-%j.out
#SBATCH --error=/data/users/%u/mabench_runs/%x-%j.err

# Measure a full production loop on a small, deterministic subset. Set
# BUNDLE_INDEX to the slowest/highest-trace model identified by smoke testing.
set -euo pipefail
: "${BUNDLE_INDEX:?Set the measured worst-case bundle index}"
: "${BURNIN_INSTANCES:=17}"

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
DATA_ROOT="${DATA_ROOT:-/data/users/${USER}/mabench_runs/burnin}"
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
PORT="$((20000 + (SLURM_JOB_ID % 1000)))"
API_BASE="http://127.0.0.1:${PORT}/v1"

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${LHM_MODEL_ROOT}}"
export HF_HUB_OFFLINE=1
mkdir -p "${DATA_ROOT}/manifests" "${DATA_ROOT}/server_commands" \
  "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
BASE_ARGS=(
  --project-root "${PROJECT_ROOT}" --protocol "${PROTOCOL}" --split "${SPLIT}"
  --bundle-index "${BUNDLE_INDEX}" --output-root "${DATA_ROOT}"
  --manifest-out "${MANIFEST}" --api-base "${API_BASE}" --smoke-instances "${BURNIN_INSTANCES}"
)
if [[ -n "${PROMPT_PROFILE:-}" ]]; then
  BASE_ARGS+=(--prompt-profile "${PROMPT_PROFILE}")
fi
if [[ -n "${GENERATION_PROFILE:-}" ]]; then
  BASE_ARGS+=(--generation-profile "${GENERATION_PROFILE}")
fi
"${PYTHON}" -m setup.runner.run_matrix "${BASE_ARGS[@]}" --prepare-only
SERVER_PID=""
cleanup() { [[ -z "${SERVER_PID}" ]] || kill "${SERVER_PID}" 2>/dev/null || true; }
trap cleanup EXIT TERM INT
"${PYTHON}" -m setup.runner.serve \
  --manifest "${MANIFEST}" --project-root "${PROJECT_ROOT}" --port "${PORT}" \
  --command-record "${DATA_ROOT}/server_commands/server-${SLURM_JOB_ID}.json" \
  > "${DATA_ROOT}/server-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID="$!"
"${PYTHON}" -m setup.runner.wait_for_vllm --api-base "${API_BASE}" --timeout-seconds 600
"${PYTHON}" -m setup.runner.run_matrix "${BASE_ARGS[@]}"
sacct -j "${SLURM_JOB_ID}" --format=JobID,State,Elapsed,MaxRSS,AllocTRES > "${DATA_ROOT}/sacct-${SLURM_JOB_ID}.txt" || true
