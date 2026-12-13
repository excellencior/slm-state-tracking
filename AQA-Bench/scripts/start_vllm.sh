#!/bin/bash
# ==============================================================================
# Start vLLM server for AQA-Bench evaluation
# Run from AQA-Bench/ so relative model paths resolve correctly.
# ==============================================================================

cd "$(dirname "$0")/.." || exit 1
source "${VENV_DIR:-.venv}/bin/activate"

MODEL="../../../models/qwen3.5-4b"

nohup vllm serve "$MODEL" \
    --reasoning-parser qwen3 \
    --language-model-only \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.90 \
    --max-model-len 32768 \
    >> vllm_server.log 2>&1 &

echo "vLLM server started (PID: $!), logging to vllm_server.log"
