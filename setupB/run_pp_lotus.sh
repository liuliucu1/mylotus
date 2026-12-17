#!/bin/bash
# Launch LOTUS on vLLM with Remote TEE + Pipeline Parallelism.
#
# Usage:
#   # Single GPU (PP=1):
#   TEE_HOST=10.0.0.1 ./run_pp_lotus.sh
#
#   # Two GPUs (PP=2):
#   TEE_HOST=10.0.0.1 PP_SIZE=2 ./run_pp_lotus.sh
#
#   # Four GPUs (PP=4, for 70B):
#   TEE_HOST=10.0.0.1 PP_SIZE=4 MODEL_PATH=/path/to/llama3-70b ./run_pp_lotus.sh
#
#   # Start as OpenAI API server:
#   TEE_HOST=10.0.0.1 PP_SIZE=2 SERVE=1 ./run_pp_lotus.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# --- Defaults ---
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the exported worker directory}"
TEE_HOST="${TEE_HOST:?Please set TEE_HOST (TEE server IP)}"
TEE_PORT="${TEE_PORT:-50051}"
PP_SIZE="${PP_SIZE:-1}"
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
PROMPT="${PROMPT:-The capital of France is}"
MAX_TOKENS="${MAX_TOKENS:-50}"
SERVE="${SERVE:-0}"
PORT="${PORT:-8000}"

# --- Find Python ---
for py in python3.11 python3.10 python3.9 python3; do
    if command -v "$py" &>/dev/null; then
        PYTHON="$py"
        break
    fi
done
echo "Using Python: $PYTHON"
echo "Model: $MODEL_PATH"
echo "TEE: $TEE_HOST:$TEE_PORT"
echo "PP=$PP_SIZE, TP=$TP_SIZE"

EXTRA_ARGS=""
if [ "$SERVE" = "1" ]; then
    EXTRA_ARGS="--serve --port $PORT"
fi

exec "$PYTHON" run_vllm_lotus.py \
    --model_path "$MODEL_PATH" \
    --tee_host "$TEE_HOST" \
    --tee_port "$TEE_PORT" \
    --pp_size "$PP_SIZE" \
    --tp_size "$TP_SIZE" \
    --max_model_len "$MAX_MODEL_LEN" \
    --prompt "$PROMPT" \
    --max_tokens "$MAX_TOKENS" \
    $EXTRA_ARGS
