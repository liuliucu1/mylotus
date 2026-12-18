#!/bin/bash
# Launch TEE server on g8i (TDX) machine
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

MODEL_PATH="${MODEL_PATH:-$HOME/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B/}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-50051}"

echo "=== LOTUS TEE Server ==="
echo "Model: $MODEL_PATH"
echo "Listen: $HOST:$PORT"
echo ""

$PYTHON "$SCRIPT_DIR/tee_server.py" \
    --model_path "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --tee_device cpu \
    --export_dir "${EXPORT_DIR:?Set EXPORT_DIR to a new worker directory}" \
    "$@"
