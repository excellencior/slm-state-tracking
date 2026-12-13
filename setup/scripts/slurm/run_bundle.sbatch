#!/usr/bin/env bash
#SBATCH --job-name=slm-long-horizon
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=23:30:00
#SBATCH --signal=B:USR1@1800
#SBATCH --output=/data/users/%u/mabench_runs/%x-%j.out
#SBATCH --error=/data/users/%u/mabench_runs/%x-%j.err

# One policy-compliant lane: one allocated GPU and one vLLM process. Submit
# from a login node; do not execute this script directly there.
set -euo pipefail

: "${BUNDLE_INDEX:?Set BUNDLE_INDEX to one value in 0..15}"
: "${SEGMENT_INSTANCES:?Set SEGMENT_INSTANCES from measured burn-in throughput}"

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
DATA_ROOT="${DATA_ROOT:-/data/users/${USER}/mabench_runs/confirmatory}"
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
PORT="$((18000 + (SLURM_JOB_ID % 1000)))"
API_BASE="http://127.0.0.1:${PORT}/v1"

if [[ ! -d "${PROJECT_ROOT}/AQA-Bench" ]]; then
  echo "PROJECT_ROOT must contain AQA-Bench: ${PROJECT_ROOT}" >&2
  exit 2
fi
if [[ ! "${BUNDLE_INDEX}" =~ ^([0-9]|1[0-5])$ ]]; then
  echo "BUNDLE_INDEX must be in 0..15" >&2
  exit 2
fi
if [[ ! "${SEGMENT_INSTANCES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SEGMENT_INSTANCES must be a positive integer" >&2
  exit 2
fi
if [[ -n "${SMOKE_INSTANCES:-}" ]] && [[ ! "${SMOKE_INSTANCES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SMOKE_INSTANCES must be a positive integer when set" >&2
  exit 2
fi
if [[ -n "${SELECTION_START:-}" ]] && [[ ! "${SELECTION_START}" =~ ^[0-9]+$ ]]; then
  echo "SELECTION_START must be a non-negative integer when set" >&2
  exit 2
fi
if [[ -n "${SELECTION_INSTANCES:-}" ]] && [[ ! "${SELECTION_INSTANCES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SELECTION_INSTANCES must be a positive integer when set" >&2
  exit 2
fi

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${LHM_MODEL_ROOT}}"
export HF_HUB_OFFLINE=1
mkdir -p "${DATA_ROOT}/manifests" "${DATA_ROOT}/quota" "${DATA_ROOT}/server_commands" \
  "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
quota -s > "${DATA_ROOT}/quota/start-${SLURM_JOB_ID}.txt" 2>&1 || true
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader \
  > "${DATA_ROOT}/quota/gpu-${SLURM_JOB_ID}.csv"

MATRIX_ARGS=(
  --project-root "${PROJECT_ROOT}"
  --protocol "${PROTOCOL}"
  --split "${SPLIT}"
  --bundle-index "${BUNDLE_INDEX}"
  --output-root "${DATA_ROOT}"
  --manifest-out "${MANIFEST}"
  --api-base "${API_BASE}"
  --stop-after-instances "${SEGMENT_INSTANCES}"
)
if [[ -n "${SMOKE_INSTANCES:-}" ]]; then
  MATRIX_ARGS+=(--smoke-instances "${SMOKE_INSTANCES}")
fi
if [[ -n "${SELECTION_START:-}" ]]; then
  MATRIX_ARGS+=(--selection-start "${SELECTION_START}")
fi
if [[ -n "${SELECTION_INSTANCES:-}" ]]; then
  MATRIX_ARGS+=(--selection-instances "${SELECTION_INSTANCES}")
fi
if [[ -n "${PROMPT_PROFILE:-}" ]]; then
  MATRIX_ARGS+=(--prompt-profile "${PROMPT_PROFILE}")
fi
if [[ -n "${GENERATION_PROFILE:-}" ]]; then
  MATRIX_ARGS+=(--generation-profile "${GENERATION_PROFILE}")
fi
if [[ "${REQUIRE_RESUME_MARKER:-0}" == "1" ]]; then
  MATRIX_ARGS+=(--require-resume-marker)
fi

"${PYTHON}" -m setup.runner.run_matrix "${MATRIX_ARGS[@]}" --prepare-only

SERVER_PID=""
RUNNER_PID=""
cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  quota -s > "${DATA_ROOT}/quota/end-${SLURM_JOB_ID}.txt" 2>&1 || true
}
request_checkpoint() {
  echo "Slurm signal received; requesting an atomic checkpoint after the current worker wave."
  if [[ -z "${RUNNER_PID}" ]] || ! kill -0 "${RUNNER_PID}" 2>/dev/null; then
    echo "Runner was not alive when checkpoint signal arrived; refusing a successful continuation." >&2
    cleanup
    exit 1
  fi
  kill -USR1 "${RUNNER_PID}"
  set +e
  wait "${RUNNER_PID}"
  checkpoint_status="$?"
  set -e
  RUNNER_PID=""
  cleanup
  if (( checkpoint_status != 0 )); then
    echo "Runner failed while handling checkpoint request: status=${checkpoint_status}" >&2
    exit "${checkpoint_status}"
  fi
  exit 0
}
trap cleanup EXIT
trap request_checkpoint USR1 TERM INT

"${PYTHON}" -m setup.runner.serve \
  --manifest "${MANIFEST}" --project-root "${PROJECT_ROOT}" --port "${PORT}" \
  --command-record "${DATA_ROOT}/server_commands/server-${SLURM_JOB_ID}.json" \
  > "${DATA_ROOT}/server-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID="$!"

"${PYTHON}" -m setup.runner.wait_for_vllm \
  --api-base "${API_BASE}" --timeout-seconds 600

"${PYTHON}" -m setup.runner.run_matrix "${MATRIX_ARGS[@]}" &
RUNNER_PID="$!"
wait "${RUNNER_PID}"
RUNNER_STATUS="$?"
RUNNER_PID=""

exit "${RUNNER_STATUS}"
