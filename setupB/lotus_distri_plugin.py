"""vLLM general plugin: register setupB LOTUS models in all worker processes."""

from __future__ import annotations

import os
import sys


def _ensure_paths() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    deploy_root = os.path.dirname(script_dir)
    lotus_pub = os.path.join(deploy_root, "Lotus_pub")
    for p in (lotus_pub, script_dir):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def init_vllm_plugin() -> None:
    """Called by vLLM in engine core and PP/TP worker subprocesses."""
    if not os.environ.get("LOTUS_TEE_HOST"):
        return
    _ensure_paths()
    model_type = os.environ.get("LOTUS_MODEL_TYPE", "qwen3")
    if model_type == "llama":
        from llama3_lotus_vllm import register_lotus_model
    else:
        from qwen3_lotus_vllm import register_lotus_model
    register_lotus_model()
