#!/usr/bin/env bash
# ==============================================================================
# Qwen3.5-4B AQA-Bench Evaluation
# ==============================================================================
#
# Prerequisites:
#   1. Start the vLLM server:
#      python main.py --model qwen35_4b --print-server-command
#      # then run the printed command in a separate terminal
#
#   2. Run this script:
#      bash scripts/run_qwen35_4b.sh
#
# Experiment Matrix:
#   - Tasks: binary_search, bfs, dfs
#   - Difficulty: normal, hard
#   - Thinking: enabled / disabled
#   - Instances: 300 per task
#
# Directory Output Structure:
#   results/qwen3.5-4b_<TIMESTAMP>/
#       ├── no_thinking_normal/{binary_search,bfs,dfs}/
#       ├── no_thinking_hard/{binary_search,bfs,dfs}/
#       ├── thinking_normal/{binary_search,bfs,dfs}/
#       └── thinking_hard/{binary_search,bfs,dfs}/
#
# ==============================================================================

set -euo pipefail

API_BASE="http://localhost:8000/v1"
N=300

# ------------------------------------------------------------------
# Output Directory — reuse the existing run directory
# ------------------------------------------------------------------
# Comment out to create a fresh run with auto-generated timestamp.
BASE_RESULTS_DIR="results/qwen3.5-4b_20260804_103034"

echo "============================================================"
echo "  Qwen3.5-4B AQA-Bench Evaluation"
echo "  Instances: $N per task"
echo "  Results Directory: $BASE_RESULTS_DIR"
echo "============================================================"
echo ""

# ------------------------------------------------------------------
# 1. WITHOUT THINKING — Normal difficulty  [SKIPPED — already complete]
# ------------------------------------------------------------------
# echo ">>> [No Thinking] Normal"
# python main.py \
#     --model qwen35_4b \
#     --tasks binary_search bfs dfs \
#     --difficulty normal \
#     -n "$N" \
#     --output_dir "$BASE_RESULTS_DIR" \
#     --api_base "$API_BASE"
# echo ""

# ------------------------------------------------------------------
# 2. WITHOUT THINKING — Hard difficulty  [SKIPPED — already complete]
# ------------------------------------------------------------------
# echo ">>> [No Thinking] Hard"
# python main.py \
#     --model qwen35_4b \
#     --tasks binary_search bfs dfs \
#     --difficulty hard \
#     -n "$N" \
#     --output_dir "$BASE_RESULTS_DIR" \
#     --api_base "$API_BASE"
# echo ""

# ------------------------------------------------------------------
# 3. WITH THINKING — Normal difficulty
# ------------------------------------------------------------------
echo ">>> [Thinking] Normal"
python main.py \
    --model qwen35_4b \
    --tasks binary_search bfs dfs \
    --difficulty normal \
    --thinking \
    -n "$N" \
    --resume \
    --save_period 1 \
    --output_dir "$BASE_RESULTS_DIR" \
    --api_base "$API_BASE"
echo ""

# ------------------------------------------------------------------
# 4. WITH THINKING — Hard difficulty
# ------------------------------------------------------------------
echo ">>> [Thinking] Hard"
python main.py \
    --model qwen35_4b \
    --tasks binary_search bfs dfs \
    --difficulty hard \
    --thinking \
    -n "$N" \
    --resume \
    --save_period 1 \
    --output_dir "$BASE_RESULTS_DIR" \
    --api_base "$API_BASE"
echo ""

echo "============================================================"
echo "  All runs complete."
echo "  Results saved under: ${BASE_RESULTS_DIR}/"
echo "============================================================"
