#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"${PYTHON:-python3}" -m pip install -e "$here/../Lotus_pub" "transformers==4.57.6" safetensors
echo "Set MODEL_PATH to the provisioned worker export before running run_gpu_worker.sh."
