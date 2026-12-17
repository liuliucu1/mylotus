#!/bin/bash
# Launch GPU worker on gn7i (A10) machine
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Find the best available Python (prefer 3.11+ over system 3.6)
if command -v python3.11 &>/dev/null; then
    PYTHON=python3.11
elif command -v python3.10 &>/dev/null; then
    PYTHON=python3.10
elif command -v python3.9 &>/dev/null; then
    PYTHON=python3.9
else
    PYTHON=python3
fi

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the exported worker directory}"
TEE_HOST="${TEE_HOST:?ERROR: Set TEE_HOST to the TEE server IP address}"
TEE_PORT="${TEE_PORT:-50051}"
GPU_DEVICE="${GPU_DEVICE:-cuda:0}"
HTTP_PORT="${HTTP_PORT:-8000}"

echo "=== LOTUS GPU Worker ==="
echo "Model: $MODEL_PATH"
echo "TEE Server: $TEE_HOST:$TEE_PORT"
echo "GPU: $GPU_DEVICE"
echo "HTTP API: 0.0.0.0:$HTTP_PORT"
echo ""

$PYTHON "$SCRIPT_DIR/gpu_worker.py" \
    --model_path "$MODEL_PATH" \
    --tee_host "$TEE_HOST" \
    --tee_port "$TEE_PORT" \
    --gpu_device "$GPU_DEVICE" \
    --http_port "$HTTP_PORT" \
    --use_v4
