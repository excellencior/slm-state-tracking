#!/usr/bin/env bash
#SBATCH --job-name=slm-model-prefetch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/data/users/%u/mabench_runs/%x-%j.out
#SBATCH --error=/data/users/%u/mabench_runs/%x-%j.err

# CPU-only download job. Do not add a GPU request.
set -euo pipefail

: "${PROJECT_ROOT:?Set PROJECT_ROOT to the study checkout}"
MODEL_ROOT="${LHM_MODEL_ROOT:-/data/users/${USER}/long_horizon_models}"
PYTHON="${LHM_PYTHON:-/path/to/conda/envs/vllm/bin/python3}"
PREFETCH_MODELS="${LHM_PREFETCH_MODELS:-qwen3_17b qwen35_2b qwen35_4b gemma4_e4b}"

[[ -x "${PYTHON}" ]] || { echo "Selected Python is unavailable: ${PYTHON}" >&2; exit 1; }
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}"
mkdir -p "${MODEL_ROOT}"
export HF_HOME="${MODEL_ROOT}"
echo "=== model prefetch job=${SLURM_JOB_ID} host=$(hostname) ==="
echo "model_root=${MODEL_ROOT}"
echo "models=${PREFETCH_MODELS}"
quota -s || true
du -sh "${MODEL_ROOT}" 2>/dev/null || true

read -r -a MODEL_ARGS <<< "${PREFETCH_MODELS}"
for model in "${MODEL_ARGS[@]}"; do
  case "${model}" in
    qwen3_17b|qwen35_2b|qwen35_4b|gemma4_e4b) ;;
    *) echo "Unknown study model: ${model}" >&2; exit 2 ;;
  esac
done

# Hugging Face Hub honors HF_TOKEN / HF_TOKEN_FILE. Never echo either value.
"${PYTHON}" -m setup.scripts.prefetch_models \
  --project-root "${PROJECT_ROOT}" --model-root "${MODEL_ROOT}" \
  --protocol "${PROJECT_ROOT}/setup/configs/experiments/slm_long_horizon_vi_v1.yaml" \
  --models "${MODEL_ARGS[@]}"

du -sh "${MODEL_ROOT}"
quota -s || true
