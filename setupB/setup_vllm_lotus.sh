#!/usr/bin/env bash
# Install in a separate CUDA worker environment. Only the trusted loader needs a checkpoint.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"${PYTHON:-python3}" -m pip install "vllm==0.19.1" -e "$here/../Lotus_pub" -e "$here"
echo "Set MODEL_PATH to the provisioned worker export before running run_pp_lotus.sh."
