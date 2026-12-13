#!/usr/bin/env bash
# ==============================================================================
# Gemma 4 E4B AQA-Bench Evaluation
# ==============================================================================
#
# Prerequisites:
#   1. Start the vLLM server (in a separate terminal):
#
#      vllm serve ../../../models/gemma4-e4b \
#          --reasoning-parser gemma4 \
#          --default-chat-template-kwargs '{"enable_thinking": true}' \
#          --gpu-memory-utilization 0.90 \
#          --max-model-len 32768
#
#   2. Run this script:
#      bash scripts/run_gemma4_e4b.sh
#
# Experiment Matrix:
#   - Tasks: binary_search, bfs, dfs
#   - Difficulty: normal (300 instances), hard (300 instances)
#   - Thinking: enabled / disabled
# Directory Output Structure:
#   results/gemma4-e4b_<TIMESTAMP>/
#       ├── no_thinking_normal/
#       ├── no_thinking_hard/
#       ├── thinking_normal/
#       └── thinking_hard/
#
# ==============================================================================

set -euo pipefail

MODEL="../../../models/gemma4-e4b"
TASKS=("binary_search" "bfs" "dfs")
API_BASE="http://localhost:8000/v1"

NORMAL_N=300
HARD_N=300

# Token budgets:
#   - With thinking: 16384 (need room for reasoning + answer)
#   - Without thinking: 128 (bare answer is just a number)
TOKENS_THINKING=16384
TOKENS_NO_THINKING=128

# ------------------------------------------------------------------
# Output Directory Naming Setup
# ------------------------------------------------------------------
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MODEL_NAME=$(basename "$MODEL")
BASE_RESULTS_DIR="results/${MODEL_NAME}_${TIMESTAMP}"

echo "============================================================"
echo "  Gemma 4 E4B AQA-Bench Evaluation"
echo "  Tasks: ${TASKS[*]}"
echo "  Normal instances: $NORMAL_N | Hard instances: $HARD_N"
echo "  Results Directory: $BASE_RESULTS_DIR"
echo "============================================================"
echo ""

# ------------------------------------------------------------------
# 1. WITHOUT THINKING — Normal difficulty
# ------------------------------------------------------------------
OUT_NO_THINK_NORMAL="${BASE_RESULTS_DIR}/no_thinking_normal"
echo ">>> [No Thinking] tasks: ${TASKS[*]} (normal, n=$NORMAL_N)"
python main.py \
    --model "$MODEL" \
    --tasks "${TASKS[@]}" \
    --difficulty normal \
    -n "$NORMAL_N" \
    --max_new_tokens "$TOKENS_NO_THINKING" \
    --output_dir "$OUT_NO_THINK_NORMAL" \
    --api_base "$API_BASE"
echo ""

# ------------------------------------------------------------------
# 2. WITHOUT THINKING — Hard difficulty
# ------------------------------------------------------------------
OUT_NO_THINK_HARD="${BASE_RESULTS_DIR}/no_thinking_hard"
echo ">>> [No Thinking] tasks: ${TASKS[*]} (hard, n=$HARD_N)"
python main.py \
    --model "$MODEL" \
    --tasks "${TASKS[@]}" \
    --difficulty hard \
    -n "$HARD_N" \
    --max_new_tokens "$TOKENS_NO_THINKING" \
    --output_dir "$OUT_NO_THINK_HARD" \
    --api_base "$API_BASE"
echo ""

# ------------------------------------------------------------------
# 3. WITH THINKING — Normal difficulty
# ------------------------------------------------------------------
OUT_THINK_NORMAL="${BASE_RESULTS_DIR}/thinking_normal"
echo ">>> [Thinking] tasks: ${TASKS[*]} (normal, n=$NORMAL_N)"
python main.py \
    --model "$MODEL" \
    --tasks "${TASKS[@]}" \
    --difficulty normal \
    -n "$NORMAL_N" \
    --max_new_tokens "$TOKENS_THINKING" \
    --enable_thinking \
    --output_dir "$OUT_THINK_NORMAL" \
    --api_base "$API_BASE"
echo ""

# ------------------------------------------------------------------
# 4. WITH THINKING — Hard difficulty
# ------------------------------------------------------------------
OUT_THINK_HARD="${BASE_RESULTS_DIR}/thinking_hard"
echo ">>> [Thinking] tasks: ${TASKS[*]} (hard, n=$HARD_N)"
python main.py \
    --model "$MODEL" \
    --tasks "${TASKS[@]}" \
    --difficulty hard \
    -n "$HARD_N" \
    --max_new_tokens "$TOKENS_THINKING" \
    --enable_thinking \
    --output_dir "$OUT_THINK_HARD" \
    --api_base "$API_BASE"
echo ""

echo "============================================================"
echo "  All runs complete."
echo "  Results saved under: ${BASE_RESULTS_DIR}/"
echo "============================================================"
