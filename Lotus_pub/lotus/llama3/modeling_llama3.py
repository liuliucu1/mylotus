"""
LLaMA3 V3/V4 Secure Inference — LOTUS Dual-Invariant Protection.

Port of LOTUS Dual-Invariant OTP scheme to LLaMA3 architecture.
Key difference from Qwen3: LLaMA3 has NO QK RMSNorm (q_norm/k_norm),
so there is no encrypted_qk_gamma / a1,a2 scaling.

Security invariants:
  - Attn invariant: h̃ = h · P₁ + β
  - MLP invariant:  h̃ = Πs · h · P₁ + β
  - Per-request OTP β, per-layer Πs, static P₁/Pf/Ph/Pc

Architecture reference: meta-llama/Llama-3.3-70B-Instruct
  - 80 layers, hidden_size=8192, intermediate_size=28672
  - num_attention_heads=64, num_key_value_heads=8 (GQA 8:1)
  - NO q_norm/k_norm, NO sliding window
  - SwiGLU MLP (gate + up + down), RoPE positional encoding

Usage:
    from transformers import LlamaForCausalLM
    base = LlamaForCausalLM.from_pretrained("meta-llama/Llama-3.3-70B-Instruct",
                                             device_map="auto", torch_dtype=torch.float16)
    secure = SecureLlama3ForCausalLMV3.from_llama3(base, tee_device="cpu", perm_seed=42)
    logits = secure(input_ids, sigma=1.0)
"""

from __future__ import annotations

import time as _time
from typing import Optional

import torch
from ..residual import ResidualFlow
import torch.nn as nn
import torch.nn.functional as F


def _reject_meta(t: torch.Tensor, name: str = "tensor") -> None:
    if t.is_meta:
        raise RuntimeError(
            f"Secure LLaMA build: {name} is on the meta device (no storage). "
            "Load LlamaForCausalLM with materialized weights (e.g. device_map='auto' "
            "to CUDA), not a meta-only checkpoint view."
        )


def _to_tee_float(t: torch.Tensor, tee_device: str) -> torch.Tensor:
    """Detach clone to TEE as float32; fails fast on meta (sharded load bug)."""
    _reject_meta(t, "weight")
    return t.detach().clone().to(device=tee_device, dtype=torch.float32)


# ═══════════════════════════════════════════════════════════════════════
# WeightPrePermuter — index-based, no dense matrices
# ═══════════════════════════════════════════════════════════════════════

class WeightPrePermuter:
    """
    One-time deployment: pre-permute Attention & MLP weights using INDEX operations.
    No dense [d,d] permutation matrices are ever materialized.
    """

    def __init__(self, config, seed: int = 42):
        self.d = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = getattr(config, "num_key_value_heads", self.n_heads)
        self.head_dim = getattr(config, "head_dim", self.d // self.n_heads)
        self.kv_group_size = self.n_heads // self.n_kv_heads

        rng = torch.Generator().manual_seed(seed)

        self.P1 = torch.randperm(self.d, generator=rng)
        self.P1_inv = torch.argsort(self.P1)

        self.head_perm_kv = torch.randperm(self.n_kv_heads, generator=rng)
        self.head_perm_q = self._expand_q_head_perm_from_kv(self.head_perm_kv)

        self.Ph = self._expand_block_perm(self.head_perm_q, self.head_dim)
        self.Ph_inv = torch.argsort(self.Ph)

        self.P3 = torch.randperm(self.head_dim, generator=rng)
        self.P3_inv = torch.argsort(self.P3)

        self.Pc = self._build_combined_perm()
        self.Pc_inv = torch.argsort(self.Pc)

        self.Ph_kv = self._expand_block_perm(self.head_perm_kv, self.head_dim)
        self.Ph_kv_inv = torch.argsort(self.Ph_kv)
        self.Pc_kv = self._build_combined_perm_kv()
        self.Pc_kv_inv = torch.argsort(self.Pc_kv)

        self.d_ff = config.intermediate_size
        self.Pf = torch.randperm(self.d_ff, generator=rng)
        self.Pf_inv = torch.argsort(self.Pf)

    @staticmethod
    def _expand_block_perm(head_perm: torch.Tensor, head_dim: int) -> torch.Tensor:
        idx = []
        for new_h in range(head_perm.numel()):
            old_h = int(head_perm[new_h].item())
            base = old_h * head_dim
            idx.extend(range(base, base + head_dim))
        return torch.tensor(idx, dtype=torch.long)

    def _expand_q_head_perm_from_kv(self, kv_perm: torch.Tensor) -> torch.Tensor:
        q_heads = []
        g = self.kv_group_size
        for new_kv in range(self.n_kv_heads):
            old_kv = int(kv_perm[new_kv].item())
            base = old_kv * g
            q_heads.extend(range(base, base + g))
        return torch.tensor(q_heads, dtype=torch.long)

    def _build_combined_perm(self) -> torch.Tensor:
        idx = []
        for new_h in range(self.n_heads):
            old_h = int(self.head_perm_q[new_h].item())
            base = old_h * self.head_dim
            for i in range(self.head_dim):
                idx.append(base + int(self.P3[i].item()))
        return torch.tensor(idx, dtype=torch.long)

    def _build_combined_perm_kv(self) -> torch.Tensor:
        idx = []
        for new_h in range(self.n_kv_heads):
            old_h = int(self.head_perm_kv[new_h].item())
            base = old_h * self.head_dim
            for i in range(self.head_dim):
                idx.append(base + int(self.P3[i].item()))
        return torch.tensor(idx, dtype=torch.long)

    def permute_attention_weights(self, layer: nn.Module) -> None:
        attn = layer.self_attn
        device = attn.q_proj.weight.device
        P1 = self.P1.to(device)
        Ph = self.Ph.to(device)
        Pc = self.Pc.to(device)
        Ph_kv = self.Ph_kv.to(device)
        Pc_kv = self.Pc_kv.to(device)
        with torch.no_grad():
            attn.q_proj.weight.data = attn.q_proj.weight.data[Ph][:, P1]
            attn.k_proj.weight.data = attn.k_proj.weight.data[Ph_kv][:, P1]
            attn.v_proj.weight.data = attn.v_proj.weight.data[Pc_kv][:, P1]
            attn.o_proj.weight.data = attn.o_proj.weight.data[P1][:, Pc]

    def permute_mlp_weights(self, layer: nn.Module) -> None:
        mlp = layer.mlp
        device = mlp.gate_proj.weight.device
        P1 = self.P1.to(device)
        Pf = self.Pf.to(device)
        with torch.no_grad():
            mlp.gate_proj.weight.data = mlp.gate_proj.weight.data[Pf][:, P1]
            mlp.up_proj.weight.data = mlp.up_proj.weight.data[Pf][:, P1]
            mlp.down_proj.weight.data = mlp.down_proj.weight.data[P1][:, Pf]

    def get_permutations(self) -> dict:
        return {
            "P1": self.P1, "P1_inv": self.P1_inv,
            "Ph": self.Ph, "Ph_inv": self.Ph_inv,
            "P3": self.P3, "P3_inv": self.P3_inv,
            "Pc": self.Pc, "Pc_inv": self.Pc_inv,
            "Ph_kv": self.Ph_kv, "Ph_kv_inv": self.Ph_kv_inv,
            "Pc_kv": self.Pc_kv, "Pc_kv_inv": self.Pc_kv_inv,
            "Pf": self.Pf, "Pf_inv": self.Pf_inv,
        }


# ═══════════════════════════════════════════════════════════════════════
# TEESecureInferenceV3 for LLaMA3 — no QK RMSNorm, no a1/a2
# ═══════════════════════════════════════════════════════════════════════

class TEESecureInferenceV3(ResidualFlow):
    """
    V3/V4 TEE for LLaMA3.  Compared to Qwen3 V3, this drops:
      - gamma_q, gamma_k (no QK RMSNorm in LLaMA3)
      - a1, a2 scaling (no QK norm => nothing to mask)
      - encrypted_qk_gamma dict

    Secrets held: β, γ_attn, γ_mlp, γ_final, P₁, Πs,
                  W_embed, W_lm, layer_0.
    """

    def __init__(
        self,
        gamma_attn: list,
        gamma_mlp: list,
        gamma_final: torch.Tensor,
        W_embed: torch.Tensor,
        W_lm: torch.Tensor,
        layer_0: nn.Module,
        rotary_emb: nn.Module,
        permutations: dict,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        num_layers: int,
        tee_device: str = "cpu",
        rms_norm_eps: float = 1e-5,
        model_dtype: Optional[torch.dtype] = None,
        beta_dist: str = "normal",
        beta_injection: str = "after_layer0",
    ):
        super().__init__(beta_dist, beta_injection)
        self.gamma_attn = gamma_attn
        self.gamma_mlp = gamma_mlp
        self.gamma_final = gamma_final
        self.W_embed = W_embed
        self.W_lm = W_lm
        self.layer_0 = layer_0
        self.rotary_emb = rotary_emb
        self.tee_device = tee_device
        self.rms_norm_eps = rms_norm_eps
        self.model_dtype = model_dtype
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.d = W_embed.shape[1]
        self._saved_h_P1: Optional[torch.Tensor] = None
        self._saved_r_mlp: Optional[torch.Tensor] = None

        self.P1 = permutations["P1"].to(tee_device)
        self.P1_inv = permutations["P1_inv"].to(tee_device)

        self.gamma_attn_P1 = [g.to(tee_device)[self.P1] for g in gamma_attn]
        self.gamma_mlp_P1 = [g.to(tee_device)[self.P1] for g in gamma_mlp]

        self.beta: Optional[torch.Tensor] = None
        self.Pi_s: Optional[list] = None
        self.Pi_s_inv: Optional[list] = None
        self._current_seq_len: Optional[int] = None
        self._timing: dict = {"embed_ms": 0.0, "layer0_ms": 0.0, "encrypt_ms": 0.0}

    def _from_gpu(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(device=self.tee_device, dtype=torch.float32)

    def _to_gpu(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        dtype = self.model_dtype if self.model_dtype is not None else ref.dtype
        return x.to(device=ref.device, dtype=dtype)

    @staticmethod
    def _rmsnorm_fused(h: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
        """Fused RMSNorm matching HuggingFace LlamaRMSNorm."""
        input_dtype = h.dtype
        h_f32 = h.to(torch.float32)
        variance = h_f32.pow(2).mean(-1, keepdim=True)
        h_normed = h_f32 * torch.rsqrt(variance + eps)
        h_normed_orig = h_normed.to(input_dtype)
        return gamma.to(input_dtype) * h_normed_orig

    @torch.no_grad()
    def init_request(
        self,
        token_ids: torch.LongTensor,
        attention_mask=None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        sigma: float = 1.0,
        **layer0_kwargs,
    ) -> torch.Tensor:
        """Init: sample β + Πs, embed, run Layer 0, encrypt.
        Returns h_enc = h₁·P₁ + β.  (No encrypted_qk_gamma for LLaMA3.)
        """
        B, N = token_ids.shape
        self._saved_r_mlp = None
        self._saved_h_P1 = None
        self._current_seq_len = N
        _t0 = _time.perf_counter()

        self.beta = self._sample_beta(B, N, sigma)
        L_minus_1 = self.num_layers - 1
        self.Pi_s = [torch.randperm(N, device=self.tee_device) for _ in range(L_minus_1)]
        self.Pi_s_inv = [torch.argsort(p) for p in self.Pi_s]

        ids = token_ids.to(self.tee_device).clamp(0, self.W_embed.shape[0] - 1)
        h_0 = F.embedding(ids, self.W_embed)
        l0_dtype = next(self.layer_0.parameters()).dtype
        h_0 = h_0.to(l0_dtype)

        if cache_position is None:
            past_len = past_key_values.get_seq_length() if past_key_values else 0
            cache_position = torch.arange(past_len, past_len + N, device=self.tee_device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        rope_device = self.rotary_emb.inv_freq.device
        position_embeddings = self.rotary_emb(
            h_0.to(rope_device), position_ids.to(rope_device))

        if attention_mask is not None:
            attention_mask = attention_mask.to(self.tee_device)
        position_ids = position_ids.to(self.tee_device)
        cache_position = cache_position.to(self.tee_device)
        position_embeddings = tuple(t.to(self.tee_device) for t in position_embeddings)
        self._timing["embed_ms"] = (_time.perf_counter() - _t0) * 1e3

        _t1 = _time.perf_counter()
        with torch.no_grad():
            h_1 = self._run_layer0(
                h_0,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
        self._timing["layer0_ms"] = (_time.perf_counter() - _t1) * 1e3

        _t2 = _time.perf_counter()
        h_1_perm = h_1.float()[:, :, self.P1]
        h_enc = h_1_perm + self.beta if self.beta_injection == "after_layer0" else h_1_perm
        if self.model_dtype is not None:
            h_enc = h_enc.to(self.model_dtype)
        self._timing["encrypt_ms"] = (_time.perf_counter() - _t2) * 1e3

        return h_enc.to(self.tee_device)

    def export_request_state(self) -> dict:
        assert self.beta is not None
        return {
            "beta": self.beta.detach().cpu(),
            "Pi_s": [p.detach().cpu() for p in self.Pi_s] if self.Pi_s else None,
            "Pi_s_inv": [p.detach().cpu() for p in self.Pi_s_inv] if self.Pi_s_inv else None,
            "current_seq_len": self._current_seq_len,
        }

    def import_request_state(self, state: dict) -> None:
        self.clear_request_state(zero_beta=False)
        self.beta = state["beta"].to(device=self.tee_device, dtype=torch.float32)
        if state.get("Pi_s") is not None:
            self.Pi_s = [p.to(device=self.tee_device, dtype=torch.long) for p in state["Pi_s"]]
        if state.get("Pi_s_inv") is not None:
            self.Pi_s_inv = [p.to(device=self.tee_device, dtype=torch.long) for p in state["Pi_s_inv"]]
        self._current_seq_len = state.get("current_seq_len")

    def clear_request_state(self, zero_beta: bool = True) -> None:
        if zero_beta and self.beta is not None:
            self.beta.zero_()
        self.beta = None
        self.Pi_s = None
        self.Pi_s_inv = None
        self._current_seq_len = None
        self._saved_h_P1 = None
        self._saved_r_mlp = None

    @torch.no_grad()
    def rmsnorm_attn_v4(self, h_enc: torch.Tensor, layer_idx: int) -> torch.Tensor:
        assert self.beta is not None
        h_enc_local = self._from_gpu(h_enc)
        gamma = self.gamma_attn_P1[layer_idx]
        if gamma.dtype != h_enc_local.dtype:
            gamma = gamma.to(h_enc_local.dtype)
        beta = self.beta.to(h_enc_local.dtype)
        if layer_idx == 1:
            h_perm = h_enc_local - beta
        else:
            Pi_prev_inv = self.Pi_s_inv[layer_idx - 2]
            h_shifted = h_enc_local - beta
            h_perm = h_shifted[:, Pi_prev_inv, :]
        h_norm_perm = self._rmsnorm_fused(h_perm, gamma, self.rms_norm_eps)
        self._saved_h_P1 = h_perm
        return self._to_gpu(h_norm_perm, h_enc)

    @torch.no_grad()
    def tee_mlp_with_residual(
        self, attn_out: torch.Tensor, layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._saved_h_P1 is not None, "call rmsnorm_attn_v4() first"
        assert self.beta is not None
        attn_out_local = self._from_gpu(attn_out)
        gamma = self.gamma_mlp_P1[layer_idx]
        if gamma.dtype != attn_out_local.dtype:
            gamma = gamma.to(attn_out_local.dtype)
        Pi_s = self.Pi_s[layer_idx - 1]
        beta = self.beta.to(self._saved_h_P1.dtype)
        h_prime_P1 = self._saved_h_P1 + attn_out_local
        h_norm_P1 = self._rmsnorm_fused(h_prime_P1, gamma, self.rms_norm_eps)
        stacked = torch.stack([h_norm_P1, h_prime_P1], dim=0)
        gathered = stacked[:, :, Pi_s, :]
        h_norm_mlp = gathered[0]
        r_mlp = gathered[1] + beta
        self._saved_h_P1 = None
        return self._to_gpu(h_norm_mlp, attn_out), self._to_gpu(r_mlp, attn_out)

    @torch.no_grad()
    def finalize(self, h_enc_final: torch.Tensor, logits_to_keep: int = 0) -> torch.Tensor:
        assert self.beta is not None
        h_enc_local = self._from_gpu(h_enc_final)
        if self._saved_r_mlp is not None:
            h_enc_local = self._saved_r_mlp + h_enc_local
            self._saved_r_mlp = None
        Pi_last_inv = self.Pi_s_inv[-1]
        gamma_final = self.gamma_final
        if gamma_final.dtype != h_enc_local.dtype:
            gamma_final = gamma_final.to(h_enc_local.dtype)
        h_shifted = h_enc_local - self.beta
        h_L_P1 = h_shifted[:, Pi_last_inv, :]
        h_L = h_L_P1[:, :, self.P1_inv]
        h_fin = self._rmsnorm_fused(h_L, gamma_final, self.rms_norm_eps)
        if logits_to_keep > 0:
            h_fin = h_fin[:, -logits_to_keep:, :]
        logits = F.linear(h_fin, self.W_lm.to(device=self.tee_device, dtype=torch.float32))
        self.clear_request_state()
        return logits


# ═══════════════════════════════════════════════════════════════════════
# GPU-side Attention — LLaMA3 (no QK RMSNorm)
# ═══════════════════════════════════════════════════════════════════════

def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    b, n_kv, s, d = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(b, n_kv, n_rep, s, d)
    return hidden_states.reshape(b, n_kv * n_rep, s, d)


class SecureLlama3AttentionV3(nn.Module):
    """GPU attention with pre-permuted weights. No QK RMSNorm.
    Input: h_norm·P₁,  Output: attn_out·P₁."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(config, "num_key_value_heads", self.num_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        bias = getattr(config, "attention_bias", False)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, cache_position=None, **kwargs):
        bsz, q_len, _ = hidden_states.shape
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs)

        if self.num_kv_groups > 1:
            key_states = _repeat_kv(key_states, self.num_kv_groups)
            value_states = _repeat_kv(value_states, self.num_kv_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            m = attention_mask
            if m.dim() == 2:
                m = m[:, None, None, :]
            attn_weights = attn_weights + m
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(attn_output)


# ═══════════════════════════════════════════════════════════════════════
# GPU-side MLP & Decoder Layer
# ═══════════════════════════════════════════════════════════════════════

class _LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        bias = getattr(config, "mlp_bias", False)
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SecureLlama3DecoderLayerV3(nn.Module):
    """V3/V4 GPU-side decoder layer with Dual-Invariant protection."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = SecureLlama3AttentionV3(config, layer_idx)
        self.mlp = _LlamaMLP(config)

    def forward(
        self, hidden_states_enc, tee, attention_mask=None, position_ids=None,
        past_key_values=None, cache_position=None, position_embeddings=None,
        use_v4: bool = False, **kwargs,
    ):
        layer_device = next(self.self_attn.q_proj.parameters()).device

        # use_v4 is retained for callers of both historical interfaces.
        h_norm_perm, residual_enc = tee.rmsnorm_attn(hidden_states_enc, self.layer_idx)
        if h_norm_perm.device != layer_device:
            h_norm_perm = h_norm_perm.to(layer_device, non_blocking=True)
            residual_enc = residual_enc.to(layer_device, non_blocking=True)

        attn_output = self.self_attn(
            hidden_states=h_norm_perm,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
            cache_position=cache_position, **kwargs)
        masked_sum = residual_enc + attn_output
        mlp_input = tee.tee_mlp_input(masked_sum, self.layer_idx, phase="prepare").to(layer_device)
        mlp_output = self.mlp(mlp_input)
        return tee.tee_mlp_input(mlp_output, self.layer_idx, phase="finish").to(layer_device)


# ═══════════════════════════════════════════════════════════════════════
# End-to-end Secure Model
# ═══════════════════════════════════════════════════════════════════════

class SecureLlama3ForCausalLMV3(nn.Module):
    """
    V3/V4 End-to-end secure LLaMA3 LM with Dual-Invariant protection.

    Usage:
        base = LlamaForCausalLM.from_pretrained(...)
        secure = SecureLlama3ForCausalLMV3.from_llama3(base, tee_device="cpu")
        logits = secure(input_ids, sigma=1.0)
    """

    def __init__(self, tee, layers, rotary_emb, config, use_v4: bool = False):
        super().__init__()
        self.tee = tee
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.config = config
        self.use_v4 = use_v4

    @staticmethod
    def _resolve_layer_device_plan(model, num_layers, layer_devices=None):
        if num_layers <= 0:
            return []
        resolved = []
        if layer_devices:
            for d in layer_devices:
                ds = str(torch.device(d.strip()))
                if ds not in resolved:
                    resolved.append(ds)
        else:
            cuda_devs = []
            for li in range(1, model.config.num_hidden_layers):
                try:
                    dev = next(model.model.layers[li].parameters()).device
                except StopIteration:
                    continue
                if dev.type == "meta":
                    continue
                ds = str(dev)
                if dev.type == "cuda" and ds not in cuda_devs:
                    cuda_devs.append(ds)
            resolved = cuda_devs or [str(next(model.parameters()).device)]
        return [resolved[i % len(resolved)] for i in range(num_layers)]

    @staticmethod
    def _build_secure_layer(src, config, layer_idx, permuter, model_dtype, target_device):
        slayer = SecureLlama3DecoderLayerV3(config, layer_idx)
        slayer.self_attn.q_proj.load_state_dict(src.self_attn.q_proj.state_dict())
        slayer.self_attn.k_proj.load_state_dict(src.self_attn.k_proj.state_dict())
        slayer.self_attn.v_proj.load_state_dict(src.self_attn.v_proj.state_dict())
        slayer.self_attn.o_proj.load_state_dict(src.self_attn.o_proj.state_dict())
        slayer.mlp.load_state_dict(src.mlp.state_dict())
        # The trusted loader transforms CPU copies before moving them to a worker.
        slayer = slayer.to(device="cpu", dtype=model_dtype)
        permuter.permute_attention_weights(slayer)
        permuter.permute_mlp_weights(slayer)
        return slayer.to(target_device).eval()

    @classmethod
    def prepare_runtime_from_llama3(
        cls, model, tee_device="cpu", perm_seed=42, layer_devices=None,
        beta_dist="normal", beta_injection="after_layer0",
    ):
        config = model.config
        L = config.num_hidden_layers
        n_heads = config.num_attention_heads
        n_kv_heads = getattr(config, "num_key_value_heads", n_heads)
        head_dim = getattr(config, "head_dim", config.hidden_size // n_heads)

        gamma_attn = [
            _to_tee_float(model.model.layers[l].input_layernorm.weight, tee_device)
            for l in range(L)]
        gamma_mlp = [
            _to_tee_float(model.model.layers[l].post_attention_layernorm.weight, tee_device)
            for l in range(L)]
        gamma_final = _to_tee_float(model.model.norm.weight, tee_device)
        W_embed = _to_tee_float(model.model.embed_tokens.weight, tee_device)
        W_lm = _to_tee_float(model.lm_head.weight, tee_device)

        model_dtype = next(model.parameters()).dtype
        is_cuda_tee = isinstance(tee_device, str) and "cuda" in tee_device
        l0_dtype = model_dtype if is_cuda_tee else torch.float32

        layer_0_cls = type(model.model.layers[0])
        layer_0 = layer_0_cls(config, layer_idx=0)
        layer_0_sd = {}
        for k, v in model.model.layers[0].state_dict().items():
            _reject_meta(v, f"model.model.layers[0].{k}")
            layer_0_sd[k] = v.detach().clone()
        layer_0.load_state_dict(layer_0_sd)
        layer_0 = layer_0.to(device=tee_device, dtype=l0_dtype).eval()

        if hasattr(model.model, "rotary_emb"):
            rotary_emb_cls = type(model.model.rotary_emb)
            rotary_emb = rotary_emb_cls(config=config).eval()
        else:
            rotary_emb = model.model.rotary_emb

        permuter = WeightPrePermuter(config, seed=perm_seed)
        permutations = permuter.get_permutations()
        dev_plan = cls._resolve_layer_device_plan(model, max(L - 1, 0), layer_devices)

        tee = TEESecureInferenceV3(
            gamma_attn=gamma_attn, gamma_mlp=gamma_mlp, gamma_final=gamma_final,
            W_embed=W_embed, W_lm=W_lm, layer_0=layer_0, rotary_emb=rotary_emb,
            permutations=permutations, n_heads=n_heads, n_kv_heads=n_kv_heads,
            head_dim=head_dim, num_layers=L, tee_device=tee_device,
            rms_norm_eps=getattr(config, "rms_norm_eps", 1e-5),
            model_dtype=model_dtype,
            beta_dist=beta_dist, beta_injection=beta_injection,
        )
        return {
            "config": config, "tee": tee, "rotary_emb": rotary_emb,
            "permuter": permuter, "model_dtype": model_dtype,
            "layer_devices": dev_plan,
        }

    @classmethod
    def from_llama3(
        cls, model, tee_device="cpu", perm_seed=42, layer_devices=None, use_v4: bool = True,
        beta_dist="normal", beta_injection="after_layer0",
    ):
        """Build V3/V4 secure model from LlamaForCausalLM."""
        for n, p in model.named_parameters():
            if p.is_meta:
                raise RuntimeError(
                    f"Llama parameter '{n}' is meta (unmaterialized). "
                    "Reload with device_map placing weights on real devices.")
        runtime = cls.prepare_runtime_from_llama3(
            model, tee_device, perm_seed, layer_devices,
            beta_dist=beta_dist, beta_injection=beta_injection,
        )
        config = runtime["config"]
        tee = runtime["tee"]
        permuter = runtime["permuter"]
        model_dtype = runtime["model_dtype"]
        dev_plan = runtime["layer_devices"]

        L = config.num_hidden_layers
        secure_layers = nn.ModuleList()
        for l in range(1, L):
            src = model.model.layers[l]
            slayer = cls._build_secure_layer(
                src, config, l, permuter, model_dtype, dev_plan[l - 1])
            secure_layers.append(slayer)

        return cls(
            tee=tee, layers=secure_layers,
            rotary_emb=runtime["rotary_emb"], config=config, use_v4=use_v4,
        )

    def forward(self, input_ids, attention_mask=None, position_ids=None,
                past_key_values=None, cache_position=None,
                logits_to_keep=0, sigma=1.0, **kwargs):
        B, N = input_ids.shape
        first_dev = next(self.layers[0].self_attn.q_proj.parameters()).device
        if input_ids.device != first_dev:
            input_ids = input_ids.to(first_dev, non_blocking=True)
        device = input_ids.device

        if cache_position is None:
            past_len = past_key_values.get_seq_length() if past_key_values else 0
            cache_position = torch.arange(past_len, past_len + N, device=device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        dtype = self.layers[0].self_attn.q_proj.weight.dtype
        if attention_mask is not None and attention_mask.dim() == 2:
            expanded = attention_mask[:, None, None, :].to(dtype=dtype)
            causal_upper = torch.triu(
                torch.full((N, N), torch.finfo(dtype).min, device=device, dtype=dtype),
                diagonal=1,
            ).unsqueeze(0).unsqueeze(0)
            causal_mask = causal_upper + (1.0 - expanded) * torch.finfo(dtype).min
        else:
            causal_mask = torch.triu(
                torch.full((N, N), torch.finfo(dtype).min, device=device, dtype=dtype),
                diagonal=1,
            ).unsqueeze(0).unsqueeze(0)

        h_enc = self.tee.init_request(
            token_ids=input_ids, attention_mask=causal_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            cache_position=cache_position, sigma=sigma)
        h_enc = h_enc.to(device)

        mask_cache = {}
        for layer in self.layers:
            ld = next(layer.self_attn.q_proj.parameters()).device
            if h_enc.device != ld:
                h_enc = h_enc.to(ld, non_blocking=True)
            pid = position_ids.to(ld) if position_ids.device != ld else position_ids
            cp = cache_position.to(ld) if cache_position.device != ld else cache_position
            lm = causal_mask
            if lm is not None and lm.device != ld:
                if ld not in mask_cache:
                    mask_cache[ld] = lm.to(ld, non_blocking=True)
                lm = mask_cache[ld]
            pe = self.rotary_emb(h_enc, pid)
            if pe[0].device != ld:
                pe = tuple(t.to(ld, non_blocking=True) for t in pe)

            h_enc = layer(
                h_enc, tee=self.tee, attention_mask=lm, position_ids=pid,
                past_key_values=past_key_values, cache_position=cp,
                position_embeddings=pe, use_v4=self.use_v4, **kwargs)

        return self.tee.finalize(h_enc, logits_to_keep=logits_to_keep)


__all__ = [
    "WeightPrePermuter",
    "TEESecureInferenceV3",
    "SecureLlama3AttentionV3",
    "SecureLlama3DecoderLayerV3",
    "SecureLlama3ForCausalLMV3",
]
