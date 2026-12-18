"""Shared Fig. 15 block boundaries for Qwen3 and Llama3."""

import math
from contextlib import nullcontext

import torch

from .masking import beta_distribution, beta_injection_point


class ResidualFlow:
    """TEE-side operations. Only masked skips may cross the attention boundary."""

    def __init__(self, beta_dist="normal", beta_injection="after_layer0"):
        self.beta_dist = beta_distribution(beta_dist)
        self.beta_injection = beta_injection_point(beta_injection)

    def _sample_beta(self, batch, tokens, sigma, generator=None):
        """The legacy sigma parameter is the standard deviation for N and radius for U."""
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError("beta scale must be finite and nonnegative")
        shape = (batch, tokens, self.d)
        if self.beta_dist == "uniform":
            return torch.empty(shape, device=self.tee_device, dtype=torch.float32).uniform_(
                -sigma, sigma, generator=generator)
        return torch.randn(shape, device=self.tee_device, dtype=torch.float32,
                           generator=generator) * sigma

    def _run_layer0(self, embeddings, **kwargs):
        """Run the entire first block inside the TEE, in its original feature order."""
        if self.beta_injection == "after_layer0":
            result = self.layer_0(embeddings, **kwargs)
            return result[0] if isinstance(result, tuple) else result

        # beta is stored in the worker's feature order. Reindex it once here
        # so applying P1 at the boundary yields precisely one copy of beta.
        beta = self.beta[..., self.P1_inv]
        residual = embeddings.float() + beta
        layer = self.layer_0
        attn_input = layer.input_layernorm((residual - beta).to(embeddings.dtype))
        attn, _ = layer.self_attn(hidden_states=attn_input, **kwargs)
        residual = residual + attn
        mlp_input = layer.post_attention_layernorm((residual - beta).to(embeddings.dtype))
        return residual + layer.mlp(mlp_input)

    def _measure(self, name, layer_idx):
        profiler = getattr(self, "_operator_profiler", None)
        return profiler.measure(name, layer_idx) if profiler is not None else nullcontext()

    @torch.no_grad()
    def rmsnorm_attn(self, h_enc: torch.Tensor, layer_idx: int):
        """Return attention input and masked skip in canonical token order."""
        if self.beta is None:
            raise RuntimeError("call init_request() before attention")
        local = self._from_gpu(h_enc)
        with self._measure("next_layer_mask_remove", layer_idx):
            h = local - self.beta
        skip = local
        if layer_idx > 1 and h.shape[1] > 1:
            with self._measure("next_layer_inverse_sequence", layer_idx):
                h = h[:, self.Pi_s_inv[layer_idx - 2], :]
                # beta is indexed by canonical row and must not be permuted.
                skip = h + self.beta
        with self._measure("rmsnorm_attn", layer_idx):
            norm = self._rmsnorm_fused(h, self.gamma_attn_P1[layer_idx], self.rms_norm_eps)
        return self._to_gpu(norm, h_enc), self._to_gpu(skip, h_enc)

    @torch.no_grad()
    def tee_mlp_input(self, h_enc_attn: torch.Tensor, layer_idx: int, *, phase=None):
        """Keep the original two-tensor API and the RPC name allowed by experiment proxies.

        The public decoder uses separate prepare/finish calls to let hooks see
        the complete block. Fused serving consumes the same skip at the next RPC.
        """
        if phase == "finish":
            return self.finish_mlp(h_enc_attn)
        if phase not in (None, "prepare"):
            raise ValueError(f"unknown MLP phase: {phase}")
        norm = self.tee_mlp_masked(h_enc_attn, layer_idx)
        if phase == "prepare":
            return norm
        skip = self._saved_r_mlp
        self._saved_r_mlp = None
        return norm, self._to_gpu(skip, h_enc_attn)

    @torch.no_grad()
    def tee_mlp_masked(self, masked_sum: torch.Tensor, layer_idx: int):
        """Receive the GPU attention sum. Keep the MLP skip on the trusted device."""
        if self._saved_r_mlp is not None:
            raise RuntimeError("previous MLP residual has not been consumed")
        with self._measure("rmsnorm_mlp", layer_idx):
            h = self._from_gpu(masked_sum) - self.beta
            norm = self._rmsnorm_fused(h, self.gamma_mlp_P1[layer_idx], self.rms_norm_eps)
        if h.shape[1] > 1:
            with self._measure("sequence_gather_mlp", layer_idx):
                order = self.Pi_s[layer_idx - 1]
                norm = norm[:, order, :]
                h = h[:, order, :]
        with self._measure("mask_add_mlp", layer_idx):
            self._saved_r_mlp = h + self.beta
        return self._to_gpu(norm, masked_sum)

    @torch.no_grad()
    def finish_mlp(self, mlp_output: torch.Tensor):
        """Return a complete masked block output for existing experiment hooks."""
        if self._saved_r_mlp is None:
            raise RuntimeError("missing MLP residual")
        output = self._from_gpu(mlp_output)
        block = self._saved_r_mlp + output
        self._saved_r_mlp = None
        return self._to_gpu(block, mlp_output)

    @torch.no_grad()
    def attention_pair(self, hidden_states: torch.Tensor, layer_idx: int):
        """Fused serving: finish the previous MLP within the next attention RPC."""
        if layer_idx > 1:
            hidden_states = self.finish_mlp(hidden_states)
        return self.rmsnorm_attn(hidden_states, layer_idx)
