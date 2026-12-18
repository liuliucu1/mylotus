#!/usr/bin/env python3
"""
Example: Load a LLaMA-3 checkpoint and run LOTUS secure inference (V3 or V4).

Usage:
    python run_llama3_secure.py \
        --model_path /path/to/Llama-3.2-1B \
        --prompt "The capital of France is" \
        --version v3 \
        --tee_device cpu \
        --dtype float32
"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

# Direct invocation from a source checkout, as shown in the quick start.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lotus.masking import add_beta_arguments
from lotus.llama3 import SecureLlama3ForCausalLMV3


def main():
    parser = argparse.ArgumentParser(description="LOTUS secure LLaMA-3 inference")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to HuggingFace LLaMA-3 checkpoint")
    parser.add_argument("--prompt", type=str,
                        default="The capital of France is",
                        help="Input prompt for generation")
    parser.add_argument("--version", type=str, default="v3", choices=["v3", "v4"],
                        help="Compatibility alias: both versions use the same masked residual flow")
    parser.add_argument("--tee_device", type=str, default="cpu",
                        help="Device used as the TEE (default: cpu)")
    parser.add_argument("--gpu_device", type=str, default="cuda:0",
                        help="GPU device for computation")
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float16", "bfloat16", "float32"],
                        help="Model dtype")
    parser.add_argument("--max_new_tokens", type=int, default=64,
                        help="Maximum new tokens to generate")
    parser.add_argument("--perm_seed", type=int, default=42,
                        help="Seed for generating permutation matrices")
    add_beta_arguments(parser)
    parser.add_argument("--beta-scale", "--sigma", type=float, default=1.0,
                        help="Standard deviation for N, half-width for U")
    args = parser.parse_args()

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    print(f"[LOTUS] Loading LLaMA-3 from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    base = LlamaForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype).eval()
    secure_model = SecureLlama3ForCausalLMV3.from_llama3(
        base, tee_device=args.tee_device, layer_devices=[args.gpu_device],
        use_v4=args.version == "v4", perm_seed=args.perm_seed,
        beta_dist=args.beta_dist, beta_injection=args.beta_injection,
    ).eval()
    del base
    print(f"[LOTUS] Secure model ready ({args.version}, tee={args.tee_device})")

    inputs = tokenizer(args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(args.gpu_device)

    print(f"[LOTUS] Generating (max_new_tokens={args.max_new_tokens}) ...")
    with torch.no_grad():
        cache = DynamicCache()
        output_ids = tokens = input_ids
        for _ in range(args.max_new_tokens):
            logits = secure_model(tokens, past_key_values=cache, logits_to_keep=1, sigma=args.beta_scale)
            tokens = logits[:, -1].argmax(-1, keepdim=True).to(input_ids.device)
            output_ids = torch.cat((output_ids, tokens), dim=1)
            if tokenizer.eos_token_id is not None and (tokens == tokenizer.eos_token_id).all():
                break

    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(f"\n--- Output ---\n{output_text}\n")


if __name__ == "__main__":
    main()
