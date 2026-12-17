"""
GPU Worker - runs on gn7i (A10) machine.

Loads GPU-side decoder layers (pre-permuted weights), connects to the
remote TEE server for security-critical operations, and serves an HTTP
API for inference requests with detailed per-layer metrics.

Usage:
    python gpu_worker.py \
        --model_path /exports/run01 \
        --tee_host <g8i_ip> --tee_port 50051 \
        --gpu_device cuda:0 --http_port 8000
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
from typing import Optional

import torch
from torch import nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "Lotus_pub"))
sys.path.insert(0, SCRIPT_DIR)

from remote_tee import RemoteTEE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [GPU] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


class DistributedSecureModel(nn.Module):
    """
    GPU-side secure model that mirrors SecureQwen3ForCausalLMV3
    but uses RemoteTEE for all TEE operations.
    Collects per-layer metrics when metrics mode is enabled.
    """

    def __init__(self, remote_tee, layers, rotary_emb, config, use_v4=False):
        super().__init__()
        self.tee = remote_tee
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.config = config
        self.use_v4 = use_v4
        self.has_sliding_layers = (
            hasattr(config, "layer_types") and "sliding_attention" in config.layer_types
        )
        self._layer_metrics: list[dict] = []
        self._collecting = False

    def forward(
        self, input_ids, attention_mask=None, position_ids=None,
        past_key_values=None, cache_position=None,
        logits_to_keep=0, sigma=1.0, qk_scale_range=2.0, **kwargs,
    ) -> torch.Tensor:
        B, N = input_ids.shape
        first_layer_device = next(self.layers[0].self_attn.q_proj.parameters()).device
        device = first_layer_device

        if cache_position is None:
            # Use first GPU layer index (not 0) since layer 0 is in TEE
            first_gpu_idx = self.layers[0].layer_idx if self.layers else 1
            past_len = past_key_values.get_seq_length(first_gpu_idx) if past_key_values else 0
            cache_position = torch.arange(past_len, past_len + N, device=device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        from lotus.qwen3.modeling_qwen3 import create_causal_mask, create_sliding_window_causal_mask

        dummy_embeds = torch.zeros(
            B, N, self.config.hidden_size,
            device=device, dtype=self.layers[0].self_attn.q_proj.weight.dtype,
        )
        _mask_base = dict(
            config=self.config, attention_mask=attention_mask,
            cache_position=cache_position, past_key_values=past_key_values,
            position_ids=position_ids,
        )

        def _make_causal(fn, **extra):
            try:
                return fn(**_mask_base, inputs_embeds=dummy_embeds, **extra)
            except TypeError:
                return fn(**_mask_base, input_embeds=dummy_embeds, **extra)

        causal_mask_mapping = {"full_attention": _make_causal(create_causal_mask)}
        if self.has_sliding_layers:
            causal_mask_mapping["sliding_attention"] = _make_causal(create_sliding_window_causal_mask)

        # === TEE: init_request ===
        t_init = time.perf_counter()
        h_enc, encrypted_qk_gamma = self.tee.init_request(
            token_ids=input_ids,
            attention_mask=causal_mask_mapping["full_attention"],
            position_ids=position_ids,
            past_key_values=None,
            cache_position=cache_position,
            sigma=sigma, qk_scale_range=qk_scale_range,
        )
        h_enc = h_enc.to(device)
        init_ms = 1000 * (time.perf_counter() - t_init)

        if self._collecting:
            self._layer_metrics.append({
                "layer": 0, "phase": "init_request",
                "device": "TEE (CPU)", "total_ms": round(init_ms, 2),
                "comm_ms": round(init_ms, 2), "compute_ms": 0,
            })

        # Precompute rotary embeddings on GPU
        rotary_cache = {}
        for _layer in self.layers:
            _dev = next(_layer.self_attn.q_proj.parameters()).device
            if _dev not in rotary_cache:
                _pid = position_ids.to(_dev)
                rotary_cache[_dev] = self.rotary_emb(
                    torch.empty(1, device=_dev, dtype=h_enc.dtype), _pid
                )

        mask_cache = {}
        gamma_cache = {}

        # === Fused V4 layer loop: r_mlp stays in TEE ===
        # Instead of each layer returning h_enc = r_mlp + mlp_output,
        # we keep r_mlp in TEE and merge it with the next layer's rmsnorm.
        # This halves the data returned by tee_mlp (1 tensor vs 2).
        mlp_output = None  # track last mlp_output for fused residual

        for i, layer in enumerate(self.layers):
            layer_device = next(layer.self_attn.q_proj.parameters()).device
            cache_position_l = (
                cache_position.to(layer_device)
                if cache_position.device != layer_device else cache_position
            )
            attn_type = layer.attention_type
            layer_mask = causal_mask_mapping[attn_type]
            if layer_mask is not None:
                cache_key = (attn_type, layer_device)
                if cache_key not in mask_cache:
                    mask_cache[cache_key] = layer_mask.to(layer_device, non_blocking=True)
                layer_mask = mask_cache[cache_key]

            if layer_device not in gamma_cache:
                gamma_cache[layer_device] = {}
            if layer.layer_idx not in gamma_cache[layer_device]:
                gamma_cache[layer_device][layer.layer_idx] = {
                    k: v.to(layer_device, non_blocking=True)
                    for k, v in encrypted_qk_gamma[layer.layer_idx].items()
                }
            layer_gamma = {layer.layer_idx: gamma_cache[layer_device][layer.layer_idx]}

            t_layer = time.perf_counter()

            # --- TEE: rmsnorm for attention ---
            h_norm_perm, skip = self.tee.attention_pair(
                h_enc if i == 0 else mlp_output, layer.layer_idx,
            )
            skip = skip.to(layer_device, non_blocking=True)
            h_norm_perm = h_norm_perm.to(layer_device, non_blocking=True)

            # --- GPU: attention ---
            attn_output, _ = layer.self_attn(
                hidden_states=h_norm_perm,
                attention_mask=layer_mask,
                position_embeddings=rotary_cache[layer_device],
                encrypted_qk_gamma=layer_gamma,
                past_key_values=past_key_values,
                cache_position=cache_position_l,
                **kwargs,
            )

            # --- TEE: mlp norm (r_mlp stays in TEE) ---
            h_norm_mlp = self.tee.tee_mlp_masked(skip + attn_output, layer.layer_idx)
            h_norm_mlp = h_norm_mlp.to(layer_device, non_blocking=True)

            # --- GPU: MLP ---
            mlp_output = layer.mlp(h_norm_mlp)

            layer_ms = 1000 * (time.perf_counter() - t_layer)
            if self._collecting:
                self._layer_metrics.append({
                    "layer": layer.layer_idx,
                    "phase": "decoder_layer",
                    "device": "GPU + TEE",
                    "total_ms": round(layer_ms, 2),
                })

        # === TEE: finalize ===
        # mlp_output is the last layer's MLP output; r_mlp is saved in TEE.
        # finalize/finalize_and_sample will add r_mlp internally if present.
        self._last_mlp_output = mlp_output
        t_fin = time.perf_counter()
        logits = self.tee.finalize(mlp_output, logits_to_keep=logits_to_keep)
        fin_ms = 1000 * (time.perf_counter() - t_fin)

        if self._collecting:
            self._layer_metrics.append({
                "layer": -1, "phase": "finalize",
                "device": "TEE (CPU)", "total_ms": round(fin_ms, 2),
                "comm_ms": round(fin_ms, 2), "compute_ms": 0,
            })

        return logits

    @torch.no_grad()
    def forward_and_sample(
        self, input_ids, attention_mask=None, position_ids=None,
        past_key_values=None, cache_position=None,
        sigma=1.0, qk_scale_range=2.0,
        temperature=0, top_k=50, top_p=0.95, do_sample=True,
        **kwargs,
    ) -> torch.Tensor:
        """
        Like forward() but uses finalize_and_sample to return token ID directly.
        Avoids transferring 608KB logits over RPC — returns [B] token tensor instead.
        """
        B, N = input_ids.shape
        first_layer_device = next(self.layers[0].self_attn.q_proj.parameters()).device
        device = first_layer_device

        if cache_position is None:
            first_gpu_idx = self.layers[0].layer_idx if self.layers else 1
            past_len = past_key_values.get_seq_length(first_gpu_idx) if past_key_values else 0
            cache_position = torch.arange(past_len, past_len + N, device=device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        from lotus.qwen3.modeling_qwen3 import create_causal_mask, create_sliding_window_causal_mask

        dummy_embeds = torch.zeros(
            B, N, self.config.hidden_size,
            device=device, dtype=self.layers[0].self_attn.q_proj.weight.dtype,
        )
        _mask_base = dict(
            config=self.config, attention_mask=attention_mask,
            cache_position=cache_position, past_key_values=past_key_values,
            position_ids=position_ids,
        )

        def _make_causal(fn, **extra):
            try:
                return fn(**_mask_base, inputs_embeds=dummy_embeds, **extra)
            except TypeError:
                return fn(**_mask_base, input_embeds=dummy_embeds, **extra)

        causal_mask_mapping = {"full_attention": _make_causal(create_causal_mask)}
        if self.has_sliding_layers:
            causal_mask_mapping["sliding_attention"] = _make_causal(create_sliding_window_causal_mask)

        # === TEE: init_request ===
        t_init = time.perf_counter()
        h_enc, encrypted_qk_gamma = self.tee.init_request(
            token_ids=input_ids,
            attention_mask=causal_mask_mapping["full_attention"],
            position_ids=position_ids,
            past_key_values=None,
            cache_position=cache_position,
            sigma=sigma, qk_scale_range=qk_scale_range,
        )
        h_enc = h_enc.to(device)
        init_ms = 1000 * (time.perf_counter() - t_init)

        if self._collecting:
            self._layer_metrics.append({
                "layer": 0, "phase": "init_request",
                "device": "TEE (CPU)", "total_ms": round(init_ms, 2),
                "comm_ms": round(init_ms, 2), "compute_ms": 0,
            })

        rotary_cache = {}
        for _layer in self.layers:
            _dev = next(_layer.self_attn.q_proj.parameters()).device
            if _dev not in rotary_cache:
                _pid = position_ids.to(_dev)
                rotary_cache[_dev] = self.rotary_emb(
                    torch.empty(1, device=_dev, dtype=h_enc.dtype), _pid
                )

        mask_cache = {}
        gamma_cache = {}
        mlp_output = None

        for i, layer in enumerate(self.layers):
            layer_device = next(layer.self_attn.q_proj.parameters()).device
            cache_position_l = (
                cache_position.to(layer_device)
                if cache_position.device != layer_device else cache_position
            )
            attn_type = layer.attention_type
            layer_mask = causal_mask_mapping[attn_type]
            if layer_mask is not None:
                cache_key = (attn_type, layer_device)
                if cache_key not in mask_cache:
                    mask_cache[cache_key] = layer_mask.to(layer_device, non_blocking=True)
                layer_mask = mask_cache[cache_key]

            if layer_device not in gamma_cache:
                gamma_cache[layer_device] = {}
            if layer.layer_idx not in gamma_cache[layer_device]:
                gamma_cache[layer_device][layer.layer_idx] = {
                    k: v.to(layer_device, non_blocking=True)
                    for k, v in encrypted_qk_gamma[layer.layer_idx].items()
                }
            layer_gamma = {layer.layer_idx: gamma_cache[layer_device][layer.layer_idx]}

            t_layer = time.perf_counter()

            h_norm_perm, skip = self.tee.attention_pair(
                h_enc if i == 0 else mlp_output, layer.layer_idx,
            )
            skip = skip.to(layer_device, non_blocking=True)
            h_norm_perm = h_norm_perm.to(layer_device, non_blocking=True)

            attn_output, _ = layer.self_attn(
                hidden_states=h_norm_perm,
                attention_mask=layer_mask,
                position_embeddings=rotary_cache[layer_device],
                encrypted_qk_gamma=layer_gamma,
                past_key_values=past_key_values,
                cache_position=cache_position_l,
                **kwargs,
            )

            h_norm_mlp = self.tee.tee_mlp_masked(skip + attn_output, layer.layer_idx)
            h_norm_mlp = h_norm_mlp.to(layer_device, non_blocking=True)
            mlp_output = layer.mlp(h_norm_mlp)

            layer_ms = 1000 * (time.perf_counter() - t_layer)
            if self._collecting:
                self._layer_metrics.append({
                    "layer": layer.layer_idx,
                    "phase": "decoder_layer",
                    "device": "GPU + TEE",
                    "total_ms": round(layer_ms, 2),
                })

        # === TEE: finalize + sample (returns token ID, not logits) ===
        t_fin = time.perf_counter()
        effective_temp = temperature if do_sample else 0
        token = self.tee.finalize_and_sample(
            mlp_output, logits_to_keep=1,
            temperature=effective_temp, top_k=top_k, top_p=top_p,
        )
        fin_ms = 1000 * (time.perf_counter() - t_fin)

        if self._collecting:
            self._layer_metrics.append({
                "layer": -1, "phase": "finalize",
                "device": "TEE (CPU)", "total_ms": round(fin_ms, 2),
                "comm_ms": round(fin_ms, 2), "compute_ms": 0,
            })

        return token

    @torch.no_grad()
    def generate_with_metrics(
        self, input_ids, max_new_tokens=100, temperature=1.0,
        top_k=50, top_p=0.95, do_sample=True,
        sigma=1.0, qk_scale_range=2.0, eos_token_id=None,
    ) -> dict:
        """Generate tokens and return detailed metrics."""
        from transformers.cache_utils import DynamicCache

        B, N = input_ids.shape
        device = input_ids.device
        past_key_values = DynamicCache()
        self.tee.reset_kv_cache()

        # Start collecting metrics
        self._collecting = True
        self._layer_metrics = []
        self.tee.start_metrics()

        # === Prefill ===
        t_prefill = time.perf_counter()
        logits = self.forward(
            input_ids, past_key_values=past_key_values,
            logits_to_keep=1, sigma=sigma, qk_scale_range=qk_scale_range,
        )
        prefill_ms = 1000 * (time.perf_counter() - t_prefill)
        prefill_layer_metrics = list(self._layer_metrics)
        prefill_tee_metrics = self.tee.stop_metrics()

        next_token = self._sample(logits[:, -1, :], temperature, top_k, top_p, do_sample)
        generated = [next_token]
        decode_steps = []

        # === Decode (uses forward_and_sample for speed) ===
        for step in range(max_new_tokens - 1):
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

            self._layer_metrics = []
            self.tee.start_metrics()
            t_step = time.perf_counter()

            next_token = self.forward_and_sample(
                next_token.unsqueeze(1), past_key_values=past_key_values,
                sigma=sigma, qk_scale_range=qk_scale_range,
                temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample,
            )
            step_ms = 1000 * (time.perf_counter() - t_step)

            step_tee_metrics = self.tee.stop_metrics()
            generated.append(next_token)

            decode_steps.append({
                "step": step,
                "time_ms": round(step_ms, 2),
                "layer_metrics": list(self._layer_metrics),
                "tee_rpc_metrics": step_tee_metrics,
            })

        self._collecting = False
        gen_tensor = torch.stack(generated, dim=1).to(input_ids.device)
        output_ids = torch.cat([input_ids, gen_tensor], dim=1)

        # Aggregate decode stats
        decode_times = [s["time_ms"] for s in decode_steps]
        avg_decode = sum(decode_times) / len(decode_times) if decode_times else 0

        # Compute per-layer comm vs compute from first decode step's TEE metrics
        first_decode_tee = decode_steps[0]["tee_rpc_metrics"] if decode_steps else []
        per_layer_detail = []
        for m in first_decode_tee:
            per_layer_detail.append({
                "layer": m["layer_idx"],
                "operation": m["method"],
                "comm_ms": m["comm_ms"],
                "tensor_shape": m["tensor_shape"],
            })

        return {
            "output_ids": output_ids,
            "tokens_generated": len(generated),
            "prefill": {
                "time_ms": round(prefill_ms, 2),
                "input_tokens": N,
                "layer_metrics": prefill_layer_metrics,
                "tee_rpc_metrics": prefill_tee_metrics,
            },
            "decode": {
                "total_steps": len(decode_steps),
                "avg_step_ms": round(avg_decode, 2),
                "total_ms": round(sum(decode_times), 2),
                "steps": decode_steps[:3],  # first 3 steps for detail
                "per_layer_detail": per_layer_detail,
            },
        }

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=100, temperature=1.0,
                 top_k=50, top_p=0.95, do_sample=True,
                 sigma=1.0, qk_scale_range=2.0, eos_token_id=None):
        from transformers.cache_utils import DynamicCache
        B, N = input_ids.shape
        device = input_ids.device
        past_key_values = DynamicCache()
        self.tee.reset_kv_cache()

        # Prefill uses forward() (returns logits) for first token
        t0 = time.perf_counter()
        logits = self.forward(
            input_ids, past_key_values=past_key_values,
            logits_to_keep=1, sigma=sigma, qk_scale_range=qk_scale_range,
        )
        logger.info(f"Prefill ({N} tokens): {1000*(time.perf_counter()-t0):.1f}ms")

        next_token = self._sample(logits[:, -1, :], temperature, top_k, top_p, do_sample)
        generated = [next_token]

        # Decode uses forward_and_sample() — token returned from TEE, no 608KB logits transfer
        for step in range(max_new_tokens - 1):
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
            t_step = time.perf_counter()
            next_token = self.forward_and_sample(
                next_token.unsqueeze(1), past_key_values=past_key_values,
                sigma=sigma, qk_scale_range=qk_scale_range,
                temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample,
            )
            generated.append(next_token)
            if (step + 1) % 10 == 0:
                logger.info(f"Decode step {step+1}: {1000*(time.perf_counter()-t_step):.1f}ms/token")

        gen_tensor = torch.stack(generated, dim=1).to(input_ids.device)
        return torch.cat([input_ids, gen_tensor], dim=1)

    @staticmethod
    def _sample(logits, temperature, top_k, top_p, do_sample):
        if not do_sample:
            return logits.argmax(dim=-1)
        logits = logits / max(temperature, 1e-8)
        if top_k > 0:
            topk_vals, _ = logits.topk(min(top_k, logits.size(-1)))
            logits[logits < topk_vals[:, -1:]] = float("-inf")
        if top_p < 1.0:
            sorted_logits, sorted_indices = logits.sort(descending=True)
            cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
            remove = cumulative - sorted_logits.softmax(dim=-1) >= top_p
            sorted_logits[remove] = float("-inf")
            logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)
        probs = logits.softmax(dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


def build_distributed_model(model_path, remote_tee, gpu_device="cuda:0", perm_seed=42, use_v4=True):
    from transformers import AutoConfig
    from lotus.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, SecureQwen3DecoderLayerV3
    from trusted_export import check_deployment, load_worker_layer

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    check_deployment(config, remote_tee)
    # AutoConfig alone does not select a backend. Build an explicit causal mask.
    config._attn_implementation = "eager"
    if config.model_type != "qwen3":
        raise ValueError("the HF worker supports Qwen3, use the vLLM worker for Llama3")
    L = config.num_hidden_layers
    secure_layers = nn.ModuleList()
    for idx in range(1, L):
        layer = SecureQwen3DecoderLayerV3(config, layer_idx=idx)
        load_worker_layer(model_path, idx, layer)
        secure_layers.append(layer.to(device=gpu_device, dtype=torch.float32).eval())
    rotary_emb = Qwen3RotaryEmbedding(config=config).eval()

    model = DistributedSecureModel(
        remote_tee=remote_tee, layers=secure_layers,
        rotary_emb=rotary_emb, config=config, use_v4=use_v4,
    )
    logger.info(f"Distributed model ready: {L-1} GPU layers on {gpu_device}")
    return model


@torch.no_grad()
def baseline_generate(model, input_ids, max_new_tokens=30, temperature=0,
                      eos_token_id=None, device="cuda:0"):
    """
    Vanilla HuggingFace-style generate with manual prefill/decode timing.
    Works for both GPU-only and CPU-only (Full-TEE) baseline models.
    """
    input_ids = input_ids.to(device)
    B, N = input_ids.shape

    # === Prefill ===
    t_prefill = time.perf_counter()
    outputs = model(input_ids, use_cache=True)
    logits = outputs.logits
    past_key_values = outputs.past_key_values
    prefill_ms = 1000 * (time.perf_counter() - t_prefill)

    # Greedy or sample first token
    if temperature <= 0:
        next_token = logits[:, -1, :].argmax(dim=-1)
    else:
        probs = (logits[:, -1, :] / max(temperature, 1e-8)).softmax(dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

    generated = [next_token]
    decode_times = []

    # === Decode ===
    for step in range(max_new_tokens - 1):
        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

        t_step = time.perf_counter()
        outputs = model(
            next_token.unsqueeze(1),
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = outputs.logits
        past_key_values = outputs.past_key_values
        step_ms = 1000 * (time.perf_counter() - t_step)
        decode_times.append(step_ms)

        if temperature <= 0:
            next_token = logits[:, -1, :].argmax(dim=-1)
        else:
            probs = (logits[:, -1, :] / max(temperature, 1e-8)).softmax(dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
        generated.append(next_token)

    gen_tensor = torch.stack(generated, dim=1).to(input_ids.device)
    output_ids = torch.cat([input_ids, gen_tensor], dim=1)
    decode_total_ms = sum(decode_times)
    avg_decode_ms = decode_total_ms / len(decode_times) if decode_times else 0

    return {
        "output_ids": output_ids,
        "tokens_generated": len(generated),
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_total_ms, 2),
        "avg_decode_ms": round(avg_decode_ms, 2),
        "total_ms": round(prefill_ms + decode_total_ms, 2),
    }


def run_http_server(model, tokenizer, host, port,
                    gpu_only_model=None, tee_only_model=None, gpu_device="cuda:0"):
    from http.server import HTTPServer, BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def _set_cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self):
            self.send_response(200)
            self._set_cors()
            self.end_headers()

        def do_POST(self):
            content_len = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(content_len))

            if self.path == "/generate":
                prompt = body.get("prompt", "Hello")
                max_new_tokens = body.get("max_new_tokens", 64)
                temperature = body.get("temperature", 1.0)

                input_ids = tokenizer(prompt, return_tensors="pt").input_ids
                device = next(model.layers[0].self_attn.q_proj.parameters()).device
                input_ids = input_ids.to(device)

                t0 = time.perf_counter()
                output_ids = model.generate(
                    input_ids, max_new_tokens=max_new_tokens,
                    temperature=temperature, eos_token_id=tokenizer.eos_token_id,
                )
                dt = time.perf_counter() - t0
                output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                n_gen = output_ids.shape[1] - input_ids.shape[1]

                resp = {
                    "text": output_text,
                    "tokens_generated": n_gen,
                    "time_seconds": round(dt, 2),
                    "tokens_per_second": round(n_gen / dt, 2) if dt > 0 else 0,
                }
                self._send_json(200, resp)

            elif self.path == "/generate_with_metrics":
                prompt = body.get("prompt", "Hello")
                max_new_tokens = body.get("max_new_tokens", 30)
                temperature = body.get("temperature", 0)

                input_ids = tokenizer(prompt, return_tensors="pt").input_ids
                device = next(model.layers[0].self_attn.q_proj.parameters()).device
                input_ids = input_ids.to(device)

                t0 = time.perf_counter()
                result = model.generate_with_metrics(
                    input_ids, max_new_tokens=max_new_tokens,
                    temperature=temperature, do_sample=(temperature > 0),
                    eos_token_id=tokenizer.eos_token_id,
                )
                dt = time.perf_counter() - t0

                output_text = tokenizer.decode(result["output_ids"][0], skip_special_tokens=True)
                n_gen = result["tokens_generated"]

                resp = {
                    "text": output_text,
                    "prompt": prompt,
                    "tokens_generated": n_gen,
                    "total_time_ms": round(1000 * dt, 2),
                    "tokens_per_second": round(n_gen / dt, 2) if dt > 0 else 0,
                    "model_info": {
                        "name": "Qwen3-0.6B",
                        "layers": model.config.num_hidden_layers,
                        "hidden_size": model.config.hidden_size,
                        "version": "V4" if model.use_v4 else "V3",
                        "gpu": "NVIDIA A10",
                        "tee": "Intel TDX (CPU)",
                    },
                    "prefill": result["prefill"],
                    "decode": result["decode"],
                }
                self._send_json(200, resp)

            elif self.path == "/compare":
                prompt = body.get("prompt", "Hello")
                max_new_tokens = body.get("max_new_tokens", 30)
                temperature = body.get("temperature", 0)

                modes = {}

                # --- GPU-Only (plaintext on GPU) ---
                if gpu_only_model is not None:
                    logger.info("Compare: running GPU-Only baseline...")
                    input_ids_gpu = tokenizer(prompt, return_tensors="pt").input_ids.to(gpu_device)
                    r = baseline_generate(
                        gpu_only_model, input_ids_gpu,
                        max_new_tokens=max_new_tokens, temperature=temperature,
                        eos_token_id=tokenizer.eos_token_id, device=gpu_device,
                    )
                    text = tokenizer.decode(r["output_ids"][0], skip_special_tokens=True)
                    tps = r["tokens_generated"] / (r["total_ms"] / 1000) if r["total_ms"] > 0 else 0
                    modes["gpu_only"] = {
                        "text": text,
                        "tokens_generated": r["tokens_generated"],
                        "total_ms": r["total_ms"],
                        "prefill_ms": r["prefill_ms"],
                        "decode_ms": r["decode_ms"],
                        "avg_decode_ms": r["avg_decode_ms"],
                        "tps": round(tps, 2),
                    }
                    logger.info(f"  GPU-Only done: {r['total_ms']:.1f}ms, {tps:.1f} tok/s")

                # --- Lotus (TEE + GPU secure) ---
                logger.info("Compare: running Lotus secure inference...")
                input_ids_lotus = tokenizer(prompt, return_tensors="pt").input_ids
                dev = next(model.layers[0].self_attn.q_proj.parameters()).device
                input_ids_lotus = input_ids_lotus.to(dev)

                t0 = time.perf_counter()
                result = model.generate_with_metrics(
                    input_ids_lotus, max_new_tokens=max_new_tokens,
                    temperature=temperature, do_sample=(temperature > 0),
                    eos_token_id=tokenizer.eos_token_id,
                )
                lotus_total_ms = 1000 * (time.perf_counter() - t0)

                text_lotus = tokenizer.decode(result["output_ids"][0], skip_special_tokens=True)
                n_gen = result["tokens_generated"]
                lotus_tps = n_gen / (lotus_total_ms / 1000) if lotus_total_ms > 0 else 0
                modes["lotus"] = {
                    "text": text_lotus,
                    "tokens_generated": n_gen,
                    "total_ms": round(lotus_total_ms, 2),
                    "prefill_ms": result["prefill"]["time_ms"],
                    "decode_ms": result["decode"]["total_ms"],
                    "avg_decode_ms": result["decode"]["avg_step_ms"],
                    "tps": round(lotus_tps, 2),
                }
                logger.info(f"  Lotus done: {lotus_total_ms:.1f}ms, {lotus_tps:.1f} tok/s")

                # --- Full-TEE (plaintext on CPU) ---
                if tee_only_model is not None:
                    logger.info("Compare: running Full-TEE (CPU) baseline...")
                    input_ids_cpu = tokenizer(prompt, return_tensors="pt").input_ids.to("cpu")
                    r = baseline_generate(
                        tee_only_model, input_ids_cpu,
                        max_new_tokens=max_new_tokens, temperature=temperature,
                        eos_token_id=tokenizer.eos_token_id, device="cpu",
                    )
                    text = tokenizer.decode(r["output_ids"][0], skip_special_tokens=True)
                    tps = r["tokens_generated"] / (r["total_ms"] / 1000) if r["total_ms"] > 0 else 0
                    modes["full_tee"] = {
                        "text": text,
                        "tokens_generated": r["tokens_generated"],
                        "total_ms": r["total_ms"],
                        "prefill_ms": r["prefill_ms"],
                        "decode_ms": r["decode_ms"],
                        "avg_decode_ms": r["avg_decode_ms"],
                        "tps": round(tps, 2),
                    }
                    logger.info(f"  Full-TEE done: {r['total_ms']:.1f}ms, {tps:.1f} tok/s")

                resp = {
                    "prompt": prompt,
                    "max_new_tokens": max_new_tokens,
                    "modes": modes,
                }
                self._send_json(200, resp)
            else:
                self.send_response(404)
                self._set_cors()
                self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/":
                # Serve the demo page
                demo_path = os.path.join(SCRIPT_DIR, "demo.html")
                if os.path.exists(demo_path):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self._set_cors()
                    self.end_headers()
                    with open(demo_path, "rb") as f:
                        self.wfile.write(f.read())
                else:
                    self._send_json(404, {"error": "demo.html not found"})
            else:
                self.send_response(404)
                self._set_cors()
                self.end_headers()

        def _send_json(self, code, data):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self._set_cors()
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, fmt, *args):
            logger.info(fmt % args)

    server = HTTPServer((host, port), Handler)
    logger.info(f"HTTP server listening on {host}:{port}")
    logger.info(f"  GET  /           - Demo page")
    logger.info(f"  POST /generate   - Generate text")
    logger.info(f"  POST /generate_with_metrics - Generate with detailed metrics")
    logger.info(f"  POST /compare    - Three-way comparison (GPU-Only / Lotus / Full-TEE)")
    logger.info(f"  GET  /health     - Health check")
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="LOTUS GPU Worker")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tee_host", type=str, required=True)
    parser.add_argument("--tee_port", type=int, default=50051)
    parser.add_argument("--gpu_device", type=str, default="cuda:0")
    parser.add_argument("--http_host", type=str, default="0.0.0.0")
    parser.add_argument("--http_port", type=int, default=8000)
    parser.add_argument("--perm_seed", type=int, default=42)
    parser.add_argument("--use_v4", action="store_true", default=True)
    parser.add_argument("--no_v4", action="store_true")
    args = parser.parse_args()

    use_v4 = args.use_v4 and not args.no_v4
    remote_tee = RemoteTEE(args.tee_host, args.tee_port)
    model = build_distributed_model(
        args.model_path, remote_tee, args.gpu_device, args.perm_seed, use_v4,
    )

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    # Plaintext comparison runs separately on the trusted evaluation host.
    gpu_only_model = tee_only_model = None

    logger.info("Running quick inference test...")
    input_ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(args.gpu_device)
    output_ids = model.generate(input_ids, max_new_tokens=20, temperature=0, do_sample=False)
    logger.info(f"Test output: {tokenizer.decode(output_ids[0], skip_special_tokens=True)}")

    run_http_server(
        model, tokenizer, args.http_host, args.http_port,
        gpu_only_model=gpu_only_model, tee_only_model=tee_only_model,
        gpu_device=args.gpu_device,
    )


if __name__ == "__main__":
    main()
