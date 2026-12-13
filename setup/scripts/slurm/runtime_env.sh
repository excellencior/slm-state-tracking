#!/usr/bin/env bash
# Shared runtime setup for the normal one-GPU study jobs.
#
# This file is sourced by batch scripts after Slurm has selected a device.  It
# deliberately retains CUDA_VISIBLE_DEVICES and drops login-shell library and
# activation state. CUDA_HOME is a build-time setting, not a requirement for
# normal PyTorch/vLLM execution, so it is used only when explicitly supplied.

: "${USER:?USER must be set by Slurm or the submission allowlist}"
: "${CUDA_VISIBLE_DEVICES:?Slurm did not set CUDA_VISIBLE_DEVICES}"

if [[ -n "${LHM_PYTHON:-}" ]]; then
  PYTHON="${LHM_PYTHON}"
  VENV="${LHM_RUNTIME_ENV:-$(dirname -- "$(dirname -- "${PYTHON}")")}"
else
  VENV="${LHM_RUNTIME_ENV:-/path/to/conda/envs/vllm}"
  PYTHON="${VENV}/bin/python3"
fi

if [[ ! -x "${PYTHON}" ]]; then
  echo "Selected Python interpreter is unavailable: ${PYTHON}" >&2
  return 2
fi

# A normal batch job must not depend on whichever conda/module/CUDA setup was
# active in the login shell when sbatch was invoked.  Do not unset the Slurm
# device variable above: it identifies the one device allocated to this job.
unset CUDA_HOME LD_LIBRARY_PATH CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONHOME PYTHONPATH
unset NVIDIA_VISIBLE_DEVICES NVIDIA_DRIVER_CAPABILITIES
unset PYTORCH_NVML_BASED_CUDA_CHECK
export PATH="${VENV}/bin:/usr/bin:/bin"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONNOUSERSITE=1

if [[ -n "${LHM_CUDA_HOME:-}" ]]; then
  if [[ ! -d "${LHM_CUDA_HOME}" ]]; then
    echo "LHM_CUDA_HOME is not a directory: ${LHM_CUDA_HOME}" >&2
    return 2
  fi
  export CUDA_HOME="${LHM_CUDA_HOME}"
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi

export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/data/users/${USER}/.vllm_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/data/users/${USER}/.triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/data/users/${USER}/.inductor_cache}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export PYTHONUNBUFFERED=1
