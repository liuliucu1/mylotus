#!/usr/bin/env python3
"""
Smoke test for LOTUS vLLM integration: lossless verification + latency.

Compares three inference paths:
  1. Vanilla HuggingFace (GPU, plaintext)       — reference
  2. LOTUS setupB (RemoteTEE + HuggingFace attn) — existing baseline
  3. LOTUS vLLM  (RemoteTEE + vLLM PagedAttn)    — new implementation

Checks:
  - Lossless: max |logit_diff|, token match rate
  - Latency:  prefill ms, decode ms/token

Prerequisites:
  1. TEE server running:  python tee_server.py --model_path <path> --export_dir /exports/run01 --port 50051
  2. GPU machine with CUDA
  3. Both Lotus_pub and vLLM on PYTHONPATH

Usage:
    python test_vllm_lotus.py \\
        --model_path /trusted/Qwen3-0.6B --worker_model /exports/run01 \\
        --tee_host localhost --tee_port 50051

    # Lossless only (no decode):
    python test_vllm_lotus.py --model_path ... --tee_host ... --no_decode

    # Quick sanity check:
    python test_vllm_lotus.py --model_path ... --tee_host ... --prompt "Hi"
"""

import argparse
import logging
import os
import sys
import time

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPT_DIR), "Lotus_pub"))
sys.path.insert(0, os.path.join(REPO_ROOT, "Lotus_pub"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [TEST] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# 1. Vanilla HuggingFace reference
# ──────────────────────────────────────────────────────────────────────

def run_vanilla(model_path, input_ids, device, max_new_tokens=10):
    """Run vanilla HuggingFace inference → reference logits + generation."""
    from transformers import AutoModelForCausalLM

    logger.info("Loading vanilla HuggingFace model ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float32, trust_remote_code=True,
    ).to(device).eval()

    input_ids_dev = input_ids.to(device)
    B, N = input_ids_dev.shape

    # Warmup run (compile CUDA kernels, fill caches)
    with torch.no_grad():
        _ = model(input_ids_dev, use_cache=True)
    torch.cuda.synchronize()

    # Prefill → logits
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids_dev, use_cache=True)
    torch.cuda.synchronize()
    prefill_ms = 1000 * (time.perf_counter() - t0)
    logits = out.logits  # [B, N, vocab]

    # Decode
    generated = []
    past_kv = out.past_key_values
    next_tok = logits[:, -1, :].argmax(dim=-1)
    generated.append(next_tok)
    decode_times = []
    for _ in range(max_new_tokens - 1):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            out = model(next_tok.unsqueeze(1), past_key_values=past_kv, use_cache=True)
        torch.cuda.synchronize()
        decode_times.append(1000 * (time.perf_counter() - t1))
        past_kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        generated.append(next_tok)

    gen_ids = torch.stack(generated, dim=1)
    output_ids = torch.cat([input_ids_dev, gen_ids], dim=1)

    del model
    torch.cuda.empty_cache()

    return {
        "logits": logits.cpu(),
        "output_ids": output_ids.cpu(),
        "prefill_ms": prefill_ms,
        "decode_times": decode_times,
    }


# ──────────────────────────────────────────────────────────────────────
# 2. LOTUS setupB (existing, HuggingFace attention)
# ──────────────────────────────────────────────────────────────────────

def run_lotus_setupb(model_path, input_ids, device, remote_tee, max_new_tokens=10):
    """Run existing setupB DistributedSecureModel."""
    from gpu_worker import build_distributed_model

    logger.info("Loading LOTUS setupB model ...")
    model = build_distributed_model(model_path, remote_tee, device, perm_seed=42, use_v4=True)

    input_ids_dev = input_ids.to(device)
    from transformers.cache_utils import DynamicCache

    # Warmup run
    remote_tee.reset_kv_cache()
    warmup_kv = DynamicCache()
    with torch.no_grad():
        model.forward(input_ids_dev, past_key_values=warmup_kv, logits_to_keep=0)
    torch.cuda.synchronize()
    del warmup_kv

    # Prefill → logits
    remote_tee.reset_kv_cache()
    past_kv = DynamicCache()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits = model.forward(input_ids_dev, past_key_values=past_kv, logits_to_keep=0)
    torch.cuda.synchronize()
    prefill_ms = 1000 * (time.perf_counter() - t0)

    # Decode
    generated = []
    next_tok = logits[:, -1, :].argmax(dim=-1)
    generated.append(next_tok)
    decode_times = []
    for _ in range(max_new_tokens - 1):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        next_tok = model.forward_and_sample(
            next_tok.unsqueeze(1), past_key_values=past_kv,
            temperature=0, do_sample=False,
        )
        torch.cuda.synchronize()
        decode_times.append(1000 * (time.perf_counter() - t1))
        generated.append(next_tok)

    gen_ids = torch.stack(generated, dim=1).to(input_ids_dev.device)
    output_ids = torch.cat([input_ids_dev, gen_ids], dim=1)

    del model
    torch.cuda.empty_cache()

    return {
        "logits": logits.cpu(),
        "output_ids": output_ids.cpu(),
        "prefill_ms": prefill_ms,
        "decode_times": decode_times,
    }


# ──────────────────────────────────────────────────────────────────────
# 3. LOTUS vLLM (new, PagedAttention) — standalone mode
# ──────────────────────────────────────────────────────────────────────

def run_lotus_vllm_standalone(model_path, input_ids, device, remote_tee, max_new_tokens=10):
    """
    Test the LOTUS vLLM weight-permutation + TEE RPC flow in standalone mode.

    Uses nn.Linear (no vLLM distributed init required) with the same
    trusted export as qwen3_lotus_vllm.py. Tests:
      - Weight pre-permutation correctness (matches setupB/Lotus_pub)
      - _head_rmsnorm with encrypted gamma
      - TEE RPC: init_request → attention_pair → tee_mlp_masked → finalize
      - Lossless prefill logits
    """
    from qwen3_lotus_vllm import _head_rmsnorm, set_remote_tee
    set_remote_tee(remote_tee)

    logger.info("Loading LOTUS vLLM model (standalone, nn.Linear) ...")

    from gpu_worker import build_distributed_model
    worker = build_distributed_model(model_path, remote_tee, "cpu")
    config = worker.config
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    n_heads = config.num_attention_heads
    n_kv_heads = config.num_key_value_heads
    q_sz = n_heads * head_dim
    kv_sz = n_kv_heads * head_dim
    d_ff = config.intermediate_size

    # Build RoPE (use HuggingFace's rotary embedding)
    from lotus.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    rotary_emb = Qwen3RotaryEmbedding(config=config).eval()

    # Build layers (skip layer 0, in TEE)
    layers = []
    for layer_idx in range(1, config.num_hidden_layers):
        src = worker.layers[layer_idx-1]

        # QKV: pack and pre-permute
        q_w = src.self_attn.q_proj.weight.data.clone()
        k_w = src.self_attn.k_proj.weight.data.clone()
        v_w = src.self_attn.v_proj.weight.data.clone()
        o_w = src.self_attn.o_proj.weight.data.clone()

        has_bias = src.self_attn.q_proj.bias is not None
        q_b = src.self_attn.q_proj.bias.data.clone() if has_bias else None
        k_b = src.self_attn.k_proj.bias.data.clone() if has_bias else None
        v_b = src.self_attn.v_proj.bias.data.clone() if has_bias else None

        gate_w = src.mlp.gate_proj.weight.data.clone()
        up_w = src.mlp.up_proj.weight.data.clone()
        down_w = src.mlp.down_proj.weight.data.clone()

        qkv_w = torch.cat([q_w, k_w, v_w], dim=0)
        qkv_b = torch.cat([q_b, k_b, v_b], dim=0) if has_bias else None
        o_w_perm = o_w
        gu_w = torch.cat([gate_w, up_w], dim=0)
        down_w_perm = down_w

        # Create nn.Linear layers
        qkv_proj = nn.Linear(config.hidden_size, q_sz + 2 * kv_sz, bias=has_bias)
        qkv_proj.weight.data.copy_(qkv_w)
        if has_bias:
            qkv_proj.bias.data.copy_(qkv_b)

        o_proj = nn.Linear(q_sz, config.hidden_size, bias=False)
        o_proj.weight.data.copy_(o_w_perm)

        gate_up = nn.Linear(config.hidden_size, 2 * d_ff, bias=False)
        gate_up.weight.data.copy_(gu_w)

        down = nn.Linear(d_ff, config.hidden_size, bias=False)
        down.weight.data.copy_(down_w_perm)

        layers.append({
            "idx": layer_idx,
            "qkv": qkv_proj.to(device).eval(),
            "o": o_proj.to(device).eval(),
            "gate_up": gate_up.to(device).eval(),
            "down": down.to(device).eval(),
            "attn_type": getattr(src, "attention_type", "full_attention") if hasattr(src, "attention_type") else "full_attention",
        })

        worker.layers[layer_idx-1] = None
        if layer_idx % 8 == 0:
            import gc; gc.collect()

    del worker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Helper: single forward pass through all layers ---
    from transformers.cache_utils import DynamicCache
    from lotus.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    def _forward_layers(token_ids, past_kv, seq_offset):
        """Run one forward pass (prefill or single-token decode).

        Args:
            token_ids: [B, S] input token ids
            past_kv: DynamicCache storing per-layer K,V
            seq_offset: position offset (0 for prefill, past_len for decode)

        Returns:
            logits [B, S, vocab], updated past_kv
        """
        S = token_ids.shape[1]
        positions = torch.arange(seq_offset, seq_offset + S, device=device)
        pos_2d = positions.unsqueeze(0)

        # TEE: init_request
        h_enc, encrypted_qk_gamma = tee.init_request(
            token_ids=token_ids,
            position_ids=pos_2d,
            cache_position=positions,
        )
        hidden = h_enc.squeeze(0).to(device)  # [S, d]

        # Rotary embeddings
        rotary = rotary_emb(torch.empty(1, device=device, dtype=hidden.dtype), pos_2d.to(device))

        for i, layer in enumerate(layers):
            layer_idx = layer["idx"]

            # TEE: norm
            h_3d = hidden.unsqueeze(0)
            h_norm_3d, skip = tee.attention_pair(h_3d, layer_idx)
            h_norm = h_norm_3d.squeeze(0).to(device)

            # GPU: QKV
            qkv_out = layer["qkv"](h_norm)
            q = qkv_out[:, :q_sz]
            k = qkv_out[:, q_sz:q_sz + kv_sz]
            v = qkv_out[:, q_sz + kv_sz:]

            # QK-norm with encrypted gamma
            gamma_q = encrypted_qk_gamma[layer_idx]["gamma_q"].to(device, dtype=q.dtype)
            gamma_k = encrypted_qk_gamma[layer_idx]["gamma_k"].to(device, dtype=k.dtype)
            q = _head_rmsnorm(q, gamma_q, config.rms_norm_eps)
            k = _head_rmsnorm(k, gamma_k, config.rms_norm_eps)

            # RoPE
            cos, sin = rotary
            cos_d = cos.to(device, dtype=q.dtype)
            sin_d = sin.to(device, dtype=q.dtype)
            q_4d = q.view(1, S, n_heads, head_dim).transpose(1, 2)
            k_4d = k.view(1, S, n_kv_heads, head_dim).transpose(1, 2)
            q_4d, k_4d = apply_rotary_pos_emb(q_4d, k_4d, cos_d, sin_d)

            # KV cache: store and retrieve
            v_4d = v.view(1, S, n_kv_heads, head_dim).transpose(1, 2)
            k_4d, v_4d = past_kv.update(k_4d, v_4d, layer_idx)

            # GQA expand
            if n_heads != n_kv_heads:
                rep = n_heads // n_kv_heads
                k_expanded = k_4d.repeat_interleave(rep, dim=1)
                v_expanded = v_4d.repeat_interleave(rep, dim=1)
            else:
                k_expanded, v_expanded = k_4d, v_4d

            attn_out = torch.nn.functional.scaled_dot_product_attention(
                q_4d, k_expanded, v_expanded, is_causal=(S > 1 and seq_offset == 0),
            )
            attn_out = attn_out.transpose(1, 2).reshape(S, -1)  # [S, H*d]

            # O projection
            attn_out = layer["o"](attn_out)

            # TEE: mlp norm
            attn_3d = attn_out.unsqueeze(0)
            h_mlp_3d = tee.tee_mlp_masked(skip.to(device) + attn_3d, layer_idx)
            h_mlp = h_mlp_3d.squeeze(0).to(device)

            # GPU: MLP (SiLU-gated)
            gu = layer["gate_up"](h_mlp)
            gate = gu[:, :d_ff]
            up = gu[:, d_ff:]
            hidden = layer["down"](torch.nn.functional.silu(gate) * up)

        # TEE: finalize
        logits = tee.finalize(hidden.unsqueeze(0))
        return logits.to(device), past_kv

    # --- Forward pass ---
    tee = remote_tee
    input_ids_dev = input_ids.to(device)
    B, N = input_ids_dev.shape

    # Warmup run
    tee.reset_kv_cache()
    warmup_kv = DynamicCache()
    with torch.no_grad():
        _forward_layers(input_ids_dev, warmup_kv, seq_offset=0)
    torch.cuda.synchronize()
    del warmup_kv

    # Prefill
    tee.reset_kv_cache()
    past_kv = DynamicCache()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, past_kv = _forward_layers(input_ids_dev, past_kv, seq_offset=0)
    torch.cuda.synchronize()
    prefill_ms = 1000 * (time.perf_counter() - t0)

    # Decode
    generated = []
    next_tok = logits[:, -1, :].argmax(dim=-1)
    generated.append(next_tok)
    decode_times = []
    for step in range(max_new_tokens - 1):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        seq_offset = N + step
        with torch.no_grad():
            step_logits, past_kv = _forward_layers(
                next_tok.unsqueeze(1), past_kv, seq_offset=seq_offset,
            )
        torch.cuda.synchronize()
        decode_times.append(1000 * (time.perf_counter() - t1))
        next_tok = step_logits[:, -1, :].argmax(dim=-1)
        generated.append(next_tok)

    gen_ids = torch.stack(generated, dim=1)
    output_ids = torch.cat([input_ids_dev, gen_ids], dim=1)

    return {
        "logits": logits.cpu(),
        "output_ids": output_ids.cpu(),
        "prefill_ms": prefill_ms,
        "decode_times": decode_times,
    }


# ──────────────────────────────────────────────────────────────────────
# Comparison
# ──────────────────────────────────────────────────────────────────────

def compare_results(name_a, res_a, name_b, res_b, tokenizer):
    """Compare two inference results."""
    logits_a = res_a["logits"]
    logits_b = res_b["logits"]

    # Logit comparison (prefill)
    if logits_a.shape == logits_b.shape:
        diff = (logits_a - logits_b).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        # Token-level match (argmax of last position)
        tok_a = logits_a[:, -1, :].argmax(dim=-1)
        tok_b = logits_b[:, -1, :].argmax(dim=-1)
        tok_match = (tok_a == tok_b).float().mean().item()
    else:
        max_diff = float('nan')
        mean_diff = float('nan')
        tok_match = float('nan')
        logger.warning(f"Shape mismatch: {logits_a.shape} vs {logits_b.shape}")

    # Generation match
    text_a = tokenizer.decode(res_a["output_ids"][0], skip_special_tokens=True)
    text_b = tokenizer.decode(res_b["output_ids"][0], skip_special_tokens=True)
    gen_match = text_a == text_b

    # Latency
    avg_decode_a = sum(res_a["decode_times"]) / len(res_a["decode_times"]) if res_a["decode_times"] else 0
    avg_decode_b = sum(res_b["decode_times"]) / len(res_b["decode_times"]) if res_b["decode_times"] else 0

    logger.info(f"\n{'='*60}")
    logger.info(f"  {name_a} vs {name_b}")
    logger.info(f"{'='*60}")
    logger.info(f"  Prefill logits max|diff|:  {max_diff:.6f}")
    logger.info(f"  Prefill logits mean|diff|: {mean_diff:.6f}")
    logger.info(f"  Last-token match:          {'✓' if tok_match == 1.0 else '✗'} ({tok_match:.1%})")
    logger.info(f"  Generated text match:      {'✓' if gen_match else '✗'}")
    logger.info(f"  {name_a} prefill:  {res_a['prefill_ms']:.1f}ms")
    logger.info(f"  {name_b} prefill:  {res_b['prefill_ms']:.1f}ms")
    logger.info(f"  {name_a} decode:   {avg_decode_a:.1f}ms/tok")
    logger.info(f"  {name_b} decode:   {avg_decode_b:.1f}ms/tok")
    if not gen_match:
        logger.info(f"  {name_a}: {text_a[:100]}")
        logger.info(f"  {name_b}: {text_b[:100]}")
    logger.info(f"{'='*60}\n")

    return max_diff, gen_match


def main():
    parser = argparse.ArgumentParser(description="LOTUS vLLM smoke test")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--worker_model", required=True, help="TEE export for both protected paths")
    parser.add_argument("--tee_host", type=str, required=True)
    parser.add_argument("--tee_port", type=int, default=50051)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--prompt", type=str, default="The capital of France is")
    parser.add_argument("--max_new_tokens", type=int, default=10)
    parser.add_argument("--no_decode", action="store_true",
                        help="Skip decode, only test prefill logits")
    parser.add_argument("--skip_setupb", action="store_true",
                        help="Skip setupB baseline (only compare vanilla vs vLLM)")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    max_gen = 0 if args.no_decode else args.max_new_tokens

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    logger.info(f"Prompt: '{args.prompt}' → {input_ids.shape[1]} tokens")
    logger.info(f"Device: {device}")
    logger.info(f"Max new tokens: {max_gen}")

    # --- 1. Vanilla ---
    vanilla = run_vanilla(args.model_path, input_ids, device, max_gen)
    text_v = tokenizer.decode(vanilla["output_ids"][0], skip_special_tokens=True)
    logger.info(f"Vanilla output: {text_v}")

    # --- 2. Connect to TEE ---
    from remote_tee import RemoteTEE
    logger.info(f"Connecting to TEE at {args.tee_host}:{args.tee_port} ...")
    remote_tee = RemoteTEE(args.tee_host, args.tee_port)

    # --- 3. LOTUS setupB ---
    if not args.skip_setupb:
        setupb = run_lotus_setupb(args.worker_model, input_ids, device, remote_tee, max_gen)
        text_s = tokenizer.decode(setupb["output_ids"][0], skip_special_tokens=True)
        logger.info(f"SetupB output: {text_s}")
        max_diff_vs, match_vs = compare_results("Vanilla", vanilla, "SetupB", setupb, tokenizer)
    else:
        setupb = None

    # --- 4. LOTUS vLLM ---
    vllm_res = run_lotus_vllm_standalone(args.worker_model, input_ids, device, remote_tee, max_gen)
    text_l = tokenizer.decode(vllm_res["output_ids"][0], skip_special_tokens=True)
    logger.info(f"vLLM LOTUS output: {text_l}")

    max_diff_vl, match_vl = compare_results("Vanilla", vanilla, "vLLM-LOTUS", vllm_res, tokenizer)

    if setupb is not None:
        max_diff_sl, match_sl = compare_results("SetupB", setupb, "vLLM-LOTUS", vllm_res, tokenizer)

    # --- Summary ---
    logger.info("\n" + "=" * 60)
    logger.info("  SMOKE TEST SUMMARY")
    logger.info("=" * 60)

    all_pass = True

    if max_diff_vl < 1e-3:
        logger.info("  ✓ Lossless (Vanilla vs vLLM-LOTUS): max|diff| = %.6f", max_diff_vl)
    else:
        logger.warning("  ✗ NOT lossless (Vanilla vs vLLM-LOTUS): max|diff| = %.6f", max_diff_vl)
        all_pass = False

    if match_vl:
        logger.info("  ✓ Generated text matches")
    else:
        logger.warning("  ✗ Generated text differs")
        all_pass = False

    if setupb is not None and max_diff_sl < 1e-4:
        logger.info("  ✓ Consistent (SetupB vs vLLM-LOTUS): max|diff| = %.6f", max_diff_sl)
    elif setupb is not None:
        logger.warning("  ✗ Inconsistent (SetupB vs vLLM-LOTUS): max|diff| = %.6f", max_diff_sl)
        all_pass = False

    logger.info("=" * 60)
    if all_pass:
        logger.info("  ALL CHECKS PASSED ✓")
    else:
        logger.warning("  SOME CHECKS FAILED ✗")
    logger.info("=" * 60)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
