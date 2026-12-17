#!/usr/bin/env python3
"""
Launch LOTUS (Qwen3 or LLaMA3) on vLLM with Remote TEE + Pipeline Parallelism.

Auto-detects model architecture from TEE server metadata.
Uses vLLM engine natively — PagedAttention, KV cache, scheduling all work.
TEE server handles: embedding, layer 0, RMSNorm, LM head.

Usage:
    # 1. Start TEE server (auto-detects model type):
    python tee_server.py --model_path /trusted/model --export_dir /exports/run01 --port 50051

    # 2. Run vLLM with LOTUS (PP=1):
    python run_vllm_lotus.py \\
        --model_path /exports/run01 \\
        --tee_host <tee_ip> --tee_port 50051

    # 3. Run with LLaMA3:
    python run_vllm_lotus.py \\
        --model_path /exports/llama-run \\
        --tee_host <tee_ip> --tee_port 50051 \\
        --pp_size 4
"""

import argparse
import logging
import os
import sys

# Ensure local modules are importable
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEPLOY_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(DEPLOY_ROOT, "Lotus_pub"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [LOTUS-vLLM] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="LOTUS on vLLM with Remote TEE + Pipeline Parallelism"
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tee_host", type=str, required=True)
    parser.add_argument("--tee_port", type=int, default=50051)
    parser.add_argument("--pp_size", type=int, default=1,
                        help="Pipeline parallel size")
    parser.add_argument("--tp_size", type=int, default=1,
                        help="Tensor parallel size")
    parser.add_argument("--perm_seed", type=int, default=42)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    parser.add_argument("--dtype", type=str, default="float32")
    parser.add_argument("--prompt", type=str,
                        default="The capital of France is")
    parser.add_argument("--max_tokens", type=int, default=50)
    parser.add_argument("--serve", action="store_true",
                        help="Start OpenAI-compatible API server")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    # --- Step 1: Connect to Remote TEE and detect model type ---
    logger.info(f"Connecting to TEE server at {args.tee_host}:{args.tee_port} ...")
    from remote_tee import RemoteTEE

    remote_tee = RemoteTEE(args.tee_host, args.tee_port)
    remote_tee.reset_kv_cache()
    model_type = getattr(remote_tee, '_model_type', None)
    if model_type is None:
        # Fetch from metadata
        meta = remote_tee.client.call("get_metadata")
        model_type = meta.get("model_type", "qwen3")
    logger.info(f"Detected model type from TEE: {model_type}")

    # --- Step 2: Register LOTUS model with vLLM ---
    if model_type == "llama":
        from llama3_lotus_vllm import set_remote_tee as set_tee, register_lotus_model
        set_tee(remote_tee)
        register_lotus_model()
        arch_name = "Llama3LOTUSForCausalLM"
    else:
        from qwen3_lotus_vllm import set_remote_tee as set_tee, register_lotus_model
        set_tee(remote_tee)
        register_lotus_model()
        arch_name = "Qwen3LOTUSForCausalLM"
    logger.info(f"{arch_name} registered with vLLM.")

    # Workers load models via vllm.general_plugins (lotus_distri_plugin).
    os.environ["LOTUS_MODEL_TYPE"] = model_type
    os.environ["LOTUS_TEE_HOST"] = args.tee_host
    os.environ["LOTUS_TEE_PORT"] = str(args.tee_port)

    # The main process only needs TEE for metadata discovery.
    # vLLM EngineCore/worker subprocesses reconnect via LOTUS_TEE_* env vars.
    # Closing here avoids keeping an idle long-lived connection on the Master.
    # In-process workers reuse this client. Spawned ranks open their own.

    # --- Step 3: Launch vLLM ---
    if args.serve:
        _run_server(args, arch_name)
    else:
        _run_offline(args, arch_name)


def _run_offline(args, arch_name: str):
    """Run single offline inference for testing."""
    from vllm import LLM, SamplingParams

    # Export env so PP/TP worker processes can _auto_init_from_env() reconnect
    # to the TEE. The main process already holds an in-process RemoteTEE, but
    # vLLM spawns separate worker processes for PP>1 / TP>1 which lose the
    # module-level state set by set_remote_tee().
    logger.info(f"Loading model with PP={args.pp_size}, TP={args.tp_size}, arch={arch_name} ...")

    llm = LLM(
        model=args.model_path,
        dtype=args.dtype,
        pipeline_parallel_size=args.pp_size,
        tensor_parallel_size=args.tp_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,  # disable CUDA graphs for PoC
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_batched_tokens=args.max_model_len,
        max_num_seqs=32,
        hf_overrides={"architectures": [arch_name]},
    )

    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.0,
    )

    logger.info(f"Prompt: {args.prompt}")
    outputs = llm.generate([args.prompt], sampling_params)

    for output in outputs:
        text = output.outputs[0].text
        n_tokens = len(output.outputs[0].token_ids)
        logger.info(f"Output: {args.prompt}{text}")
        logger.info(f"Tokens generated: {n_tokens}")


def _run_server(args, arch_name: str):
    """Start the server in a new process with LOTUS registered by its plugin."""
    server_argv = [
        "--model", args.model_path,
        "--dtype", args.dtype,
        "--pipeline-parallel-size", str(args.pp_size),
        "--tensor-parallel-size", str(args.tp_size),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--enforce-eager",
        "--no-enable-prefix-caching", "--no-enable-chunked-prefill",
        "--max-num-batched-tokens", str(args.max_model_len), "--max-num-seqs", "32",
        "--hf-overrides", f'{{"architectures": ["{arch_name}"]}}',
        "--port", str(args.port),
    ]

    import subprocess
    subprocess.run([sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                    *server_argv], check=True)


if __name__ == "__main__":
    main()
