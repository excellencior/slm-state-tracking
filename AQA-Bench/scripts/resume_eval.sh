#!/bin/bash
# ==============================================================================
# Auto-resume AQA-Bench evaluation after a restart.
# Waits for vLLM server to be ready before starting.
# ==============================================================================

cd "$(dirname "$0")/.." || exit 1
source "${VENV_DIR:-.venv}/bin/activate"

API_BASE="http://localhost:8000/v1"

# Wait for vLLM server to be ready (up to 5 minutes)
echo "Waiting for vLLM server at $API_BASE ..."
for i in $(seq 1 60); do
    if curl -s "$API_BASE/models" > /dev/null 2>&1; then
        echo "vLLM server is ready!"
        break
    fi
    if [ "$i" -eq 60 ]; then
        echo "ERROR: vLLM server not ready after 5 minutes. Aborting."
        exit 1
    fi
    sleep 5
done

# Resume the evaluation
nohup bash scripts/run_qwen35_4b.sh >> nohup.out 2>&1 &
echo "Evaluation resumed (PID: $!), logging to nohup.out"
