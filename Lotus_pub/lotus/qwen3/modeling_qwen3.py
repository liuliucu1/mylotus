# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Qwen3 model with LOTUS Dual-Invariant Secure Inference (V3/V4).

This file contains:
  1. Vanilla Qwen3 HuggingFace model (Qwen3ForCausalLM, etc.)
  2. LOTUS secure inference classes:
     - WeightPrePermuter: offline weight pre-permutation
     - TEESecureInferenceV3: TEE orchestrator (secrets, RMSNorm, encrypt/decrypt)
     - SecureQwen3AttentionV3: GPU attention with pre-permuted weights
     - SecureQwen3DecoderLayerV3: GPU decoder layer (V3/V4 interface aliases)
     - SecureQwen3ForCausalLMV3: end-to-end secure model with generation

Security invariants:
  β  — per-request OTP [B,N,d]
  P₁ — static feature permutation [d]
  Πs — per-request per-layer sequence permutation [N]
  γ  — all RMSNorm weights secret in TEE
  Layer 0 — fully executed in TEE

Dual invariant:
  Attn phase: h̃ = h·P₁ + β
  MLP  phase: h̃ = Πs·h·P₁ + β
"""

from collections.abc import Callable
from typing import Optional

from contextlib import contextmanager
import gc
import time

import logging
import torch
from ..residual import ResidualFlow
from torch import nn

from transformers.activations import ACT2FN

logger = logging.getLogger(__name__)
_attn_backend_warned: set[str] = set()
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin

try:
    from transformers.integrations import use_kernel_forward_from_hub, use_kernel_func_from_hub, use_kernelized_func
except ImportError:
    def use_kernel_forward_from_hub(name):
        def decorator(cls):
            return cls
        return decorator

    def use_kernel_func_from_hub(name):
        def decorator(func):
            return func
        return decorator

    def use_kernelized_func(func):
        def decorator(cls):
            return cls
        return decorator

try:
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
except ImportError:
    def create_causal_mask(config, inputs_embeds, attention_mask, cache_position, past_key_values, position_ids=None, **kwargs):
        if attention_mask is None:
            return None
        device = inputs_embeds.device
        dtype  = inputs_embeds.dtype
        if attention_mask.dim() == 2:
            if attention_mask.all():
                return None
            bsz, seq_len = attention_mask.shape
            causal = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=dtype))
            padding = attention_mask[:, None, None, :].to(dtype=dtype)
            combined = causal.unsqueeze(0).unsqueeze(0) * padding
            combined = (1.0 - combined) * torch.finfo(dtype).min
            return combined
        return attention_mask

    def create_sliding_window_causal_mask(config, inputs_embeds, attention_mask, cache_position, past_key_values, position_ids=None, **kwargs):
        return create_causal_mask(config, inputs_embeds, attention_mask, cache_position, past_key_values, position_ids, **kwargs)

from transformers.modeling_flash_attention_utils import FlashAttentionKwargs

try:
    from transformers.modeling_layers import (
        GenericForQuestionAnswering,
        GenericForSequenceClassification,
        GenericForTokenClassification,
        GradientCheckpointingLayer,
    )
except ImportError:
    class GradientCheckpointingLayer(nn.Module):
        pass
    GenericForQuestionAnswering = None
    GenericForSequenceClassification = None
    GenericForTokenClassification = None

from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack

try:
    from transformers.utils import TransformersKwargs, can_return_tuple
except ImportError:
    TransformersKwargs = dict
    def can_return_tuple(func):
        return func

def auto_docstring(func_or_cls):
    """No-op decorator to avoid transformers auto_docstring bug with union types."""
    return func_or_cls

try:
    from transformers.utils.generic import maybe_autocast
except ImportError:
    @contextmanager
    def maybe_autocast(device_type=None, enabled=True):
        if enabled and device_type not in (None, "cpu"):
            with torch.autocast(device_type=device_type, enabled=enabled):
                yield
        else:
            yield

try:
    from transformers.utils.generic import merge_with_config_defaults
except ImportError:
    def merge_with_config_defaults(func):
        return func

try:
    from transformers.utils.output_capturing import capture_outputs
except ImportError:
    def capture_outputs(func):
        return func

from .configuration_qwen3 import Qwen3Config


@contextmanager
def _operator_measure(owner, operator: str, layer_id: int):
    """Measure one semantic leaf when an experiment profiler is attached.

    The profiler is deliberately duck-typed so the model package does not
    depend on the experiment package. Normal inference leaves
    ``_operator_profiler`` unset and takes the no-op branch.
    """
    profiler = getattr(owner, "_operator_profiler", None)
    if profiler is None:
        yield
        return
    with profiler.measure(operator, layer_id):
        yield


# ═══════════════════════════════════════════════════════════════════════
# Vanilla Qwen3 Model Components
# ═══════════════════════════════════════════════════════════════════════

@use_kernel_forward_from_hub("RMSNorm")
class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen3MLP(nn.Module):
    def __init__(self, config, layer_idx: int = -1):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self._operator_profiler = None
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        with _operator_measure(self, "mlp_gate_up", self.layer_idx):
            gate = self.gate_proj(x)
        with _operator_measure(self, "mlp_activation", self.layer_idx):
            activated = self.act_fn(gate)
        with _operator_measure(self, "mlp_gate_up", self.layer_idx):
            up = self.up_proj(x)
        with _operator_measure(self, "mlp_activation", self.layer_idx):
            activated = activated * up
        with _operator_measure(self, "mlp_down", self.layer_idx):
            down_proj = self.down_proj(activated)
        return down_proj

    def set_operator_profiler(self, profiler) -> None:
        self._operator_profiler = profiler


class Qwen3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: Qwen3Config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        # transformers 4.53.x doesn't expose `rope_parameters` on Qwen3Config; fall
        # back to rope_scaling / rope_theta accessors.
        rope_params = getattr(self.config, "rope_parameters", None) or {
            "rope_type": (getattr(self.config, "rope_scaling", None) or {}).get("rope_type", "default"),
            "rope_theta": getattr(self.config, "rope_theta", 1000000.0),
        }
        self.rope_type = rope_params["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(
        config: Qwen3Config | None = None,
        device: Optional["torch.device"] = None,
        seq_len: int | None = None,
    ) -> tuple["torch.Tensor", float]:
        rope_params = getattr(config, "rope_parameters", None) or {
            "rope_type": (getattr(config, "rope_scaling", None) or {}).get("rope_type", "default"),
            "rope_theta": getattr(config, "rope_theta", 1000000.0),
        }
        base = rope_params["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@use_kernel_func_from_hub("rotary_pos_emb")
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


@use_kernelized_func(apply_rotary_pos_emb)
class Qwen3Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self._operator_profiler = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        with _operator_measure(self, "qkv_projection", self.layer_idx):
            query_states = self.q_proj(hidden_states).view(hidden_shape)
        with _operator_measure(self, "qk_rmsnorm", self.layer_idx):
            query_states = self.q_norm(query_states).transpose(1, 2)
        with _operator_measure(self, "qkv_projection", self.layer_idx):
            key_states = self.k_proj(hidden_states).view(hidden_shape)
        with _operator_measure(self, "qk_rmsnorm", self.layer_idx):
            key_states = self.k_norm(key_states).transpose(1, 2)
        with _operator_measure(self, "qkv_projection", self.layer_idx):
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        with _operator_measure(self, "rope", self.layer_idx):
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            with _operator_measure(self, "kv_cache_update", self.layer_idx):
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface: Callable = eager_attention_forward
        if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
        elif hasattr(ALL_ATTENTION_FUNCTIONS, "get"):
            attention_interface = ALL_ATTENTION_FUNCTIONS.get(
                self.config._attn_implementation, eager_attention_forward
            )

        with _operator_measure(self, "attention", self.layer_idx):
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )

        with _operator_measure(self, "output_projection", self.layer_idx):
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    def set_operator_profiler(self, profiler) -> None:
        self._operator_profiler = profiler


class Qwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.is_final_layer = layer_idx == config.num_hidden_layers - 1
        self._operator_profiler = None

        self.self_attn = Qwen3Attention(config=config, layer_idx=layer_idx)

        self.mlp = Qwen3MLP(config, layer_idx=layer_idx)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        with _operator_measure(self, "rmsnorm_attn", self.layer_idx):
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        with _operator_measure(self, "attention_residual", self.layer_idx):
            hidden_states = residual + hidden_states

        residual = hidden_states
        with _operator_measure(self, "rmsnorm_mlp", self.layer_idx):
            hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        residual_operator = "final_residual" if self.is_final_layer else "next_layer_residual"
        with _operator_measure(self, residual_operator, self.layer_idx):
            hidden_states = residual + hidden_states
        return hidden_states

    def set_operator_profiler(self, profiler) -> None:
        self._operator_profiler = profiler
        self.self_attn.set_operator_profiler(profiler)
        self.mlp.set_operator_profiler(profiler)


@auto_docstring
class Qwen3PreTrainedModel(PreTrainedModel):
    config: Qwen3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen3DecoderLayer,
        "attentions": Qwen3Attention,
    }


@auto_docstring
class Qwen3Model(Qwen3PreTrainedModel):
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types
        self._operator_profiler = None

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            with _operator_measure(self, "embedding", -1):
                inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            import inspect as _inspect
            _mask_params = set(_inspect.signature(create_causal_mask).parameters)
            _embed_key = "inputs_embeds" if "inputs_embeds" in _mask_params else "input_embeds"
            mask_kwargs = {
                "config": self.config,
                _embed_key: inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            if "cache_position" in _mask_params:
                past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
                mask_kwargs["cache_position"] = torch.arange(
                    past_seen, past_seen + inputs_embeds.shape[1], device=inputs_embeds.device
                )
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            if i == 0:
                with _operator_measure(self, "layer0", 0):
                    hidden_states = decoder_layer(
                        hidden_states,
                        attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        use_cache=use_cache,
                        **kwargs,
                    )
            else:
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    **kwargs,
                )

        with _operator_measure(self, "final_rmsnorm", -1):
            hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )

    def set_operator_profiler(self, profiler) -> None:
        """Attach a semantic profiler without changing the public forward API."""
        self._operator_profiler = profiler
        # Layer 0 is intentionally measured as one boundary so plaintext and
        # LOTUS use the same layer-0 granularity. Protected layers are split.
        for layer in self.layers[1:]:
            layer.set_operator_profiler(profiler)


@auto_docstring
class Qwen3ForCausalLM(Qwen3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._operator_profiler = None

        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        with _operator_measure(self, "lm_head", -1):
            logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def set_operator_profiler(self, profiler) -> None:
        self._operator_profiler = profiler
        self.model.set_operator_profiler(profiler)


# Newer transformers releases dropped the Generic* mixins from
# transformers.models.qwen3 (the try/except above falls back to None), and
# even when present their metaclass may not match Qwen3PreTrainedModel. The
# LOTUS pipeline only consumes Qwen3 ForCausalLM, so we only define the
# auxiliary heads when their mixins are actually importable. Otherwise the
# bare unconditional `class X(None, ...)` raised TypeError at import time
# and broke every downstream import (tee_server, smoke, pytest).
if GenericForSequenceClassification is not None:
    class Qwen3ForSequenceClassification(GenericForSequenceClassification, Qwen3PreTrainedModel):
        pass

if GenericForTokenClassification is not None:
    class Qwen3ForTokenClassification(GenericForTokenClassification, Qwen3PreTrainedModel):
        pass

if GenericForQuestionAnswering is not None:
    class Qwen3ForQuestionAnswering(GenericForQuestionAnswering, Qwen3PreTrainedModel):
        base_model_prefix = "transformer"


# ═══════════════════════════════════════════════════════════════════════
# LOTUS Secure Inference: Dual-Invariant Protection
#
# Security primitives (ALL retained):
#   β  — per-request OTP [B,N,d]
#   P₁ — static feature permutation [d]
#   Πs — per-request per-layer sequence permutation [N]
#   γ  — all RMSNorm weights secret in TEE
#   Layer 0 — fully executed in TEE
#
# Dual invariant:
#   Attn phase: h̃ = h·P₁ + β
#   MLP  phase: h̃ = Πs·h·P₁ + β
# ═══════════════════════════════════════════════════════════════════════


class WeightPrePermuter:
    """
    One-time deployment tool: pre-permute Attention + MLP weights before storing on GPU.

    Generates from seeded RNG:
      P₁[d]             — feature permutation
      Pₕ[n_heads·hd]    — Q head permutation (block-expanded, GQA-consistent)
      Pₕ_kv[n_kv·hd]    — KV head permutation
      P₃[hd]            — intra-head permutation
      Pc[n_heads·hd]     — combined V/O permutation = Pₕ ∘ (I ⊗ P₃)
      Pc_kv[n_kv·hd]     — combined KV permutation
      Pf[d_ff]           — MLP intermediate permutation
    """

    def __init__(self, config: Qwen3Config, seed: int = 42):
        self.config = config
        self.d = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", self.d // self.n_heads)
        self.kv_group_size = self.n_heads // self.n_kv_heads
        self.d_ff = config.intermediate_size

        rng = torch.Generator().manual_seed(seed)

        self.P1 = torch.randperm(self.d, generator=rng)
        self.P1_inv = torch.argsort(self.P1)

        self.head_perm_kv = torch.randperm(self.n_kv_heads, generator=rng)
        self.head_perm_q = self._expand_q_head_perm(self.head_perm_kv)

        self.Ph = self._expand_block_perm(self.head_perm_q, self.head_dim)
        self.Ph_inv = torch.argsort(self.Ph)

        self.P3 = torch.randperm(self.head_dim, generator=rng)
        self.P3_inv = torch.argsort(self.P3)

        self.Pc = self._build_combined_perm(self.head_perm_q, self.n_heads)
        self.Pc_inv = torch.argsort(self.Pc)

        self.Ph_kv = self._expand_block_perm(self.head_perm_kv, self.head_dim)
        self.Ph_kv_inv = torch.argsort(self.Ph_kv)
        self.Pc_kv = self._build_combined_perm(self.head_perm_kv, self.n_kv_heads)
        self.Pc_kv_inv = torch.argsort(self.Pc_kv)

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

    def _expand_q_head_perm(self, kv_head_perm: torch.Tensor) -> torch.Tensor:
        q_heads = []
        g = self.kv_group_size
        for new_kv in range(self.n_kv_heads):
            old_kv = int(kv_head_perm[new_kv].item())
            base = old_kv * g
            q_heads.extend(range(base, base + g))
        return torch.tensor(q_heads, dtype=torch.long)

    def _build_combined_perm(self, head_perm: torch.Tensor, n_heads: int) -> torch.Tensor:
        idx = []
        for new_h in range(n_heads):
            old_h = int(head_perm[new_h].item())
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


class TEESecureInferenceV3(ResidualFlow):
    """
    V3/V4 TEE implementation with Dual-Invariant + Permutation Protection.

    Secrets held (never leave this object):
        β, γ_attn/mlp/q/k, P₁/Pₕ/P₃, Πs, a₁/a₂, W_embed, W_lm, layer_0
    """

    def __init__(
        self,
        gamma_attn: list,
        gamma_mlp: list,
        gamma_final: torch.Tensor,
        gamma_q: list,
        gamma_k: list,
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
        rms_norm_eps: float = 1e-6,
        model_dtype: Optional[torch.dtype] = None,
        beta_dist: str = "normal",
        beta_injection: str = "after_layer0",
    ):
        super().__init__(beta_dist, beta_injection)
        self.gamma_attn = gamma_attn
        self.gamma_mlp = gamma_mlp
        self.gamma_final = gamma_final
        self.gamma_q = gamma_q
        self.gamma_k = gamma_k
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

        self.P1 = permutations["P1"].to(tee_device)
        self.P1_inv = permutations["P1_inv"].to(tee_device)
        self.Ph_kv = permutations["Ph_kv"].to(tee_device)

        self.gamma_attn_P1 = [g.to(tee_device)[self.P1] for g in gamma_attn]
        self.gamma_mlp_P1 = [g.to(tee_device)[self.P1] for g in gamma_mlp]

        self.beta: Optional[torch.Tensor] = None
        self.a1: Optional[torch.Tensor] = None
        self.a2: Optional[torch.Tensor] = None
        self.Pi_s: Optional[list] = None
        self.Pi_s_inv: Optional[list] = None
        self.encrypted_qk_gamma: Optional[dict] = None
        self._current_seq_len: Optional[int] = None
        self._saved_h_P1: Optional[torch.Tensor] = None
        self._saved_r_mlp: Optional[torch.Tensor] = None

        # Column-streaming (v5) per-rank slice caches. Indexed by rank ∈ [0, tp).
        # Lazily allocated by the v5 prep ops; the handler is responsible for
        # tp-way barrier synchronization. See docs/COLUMN_STREAMING_DESIGN.md.
        self._saved_h_P1_slices: Optional[list] = None
        self._saved_r_mlp_slices: Optional[list] = None

        self._layer0_past_key_values: Optional[DynamicCache] = None
        self._operator_profiler = None

    def set_operator_profiler(self, profiler) -> None:
        self._operator_profiler = profiler

    def _from_gpu(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(device=self.tee_device, dtype=torch.float32)

    def _to_gpu(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        dtype = self.model_dtype if self.model_dtype is not None else ref.dtype
        return x.to(device=ref.device, dtype=dtype)

    @staticmethod
    def _rmsnorm_fused(h: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
        input_dtype = h.dtype
        h_f32 = h.to(torch.float32)
        variance = h_f32.pow(2).mean(-1, keepdim=True)
        h_normed = h_f32 * torch.rsqrt(variance + eps)
        return (gamma.to(torch.float32) * h_normed).to(input_dtype)

    def _rmsnorm(self, h: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        return self._rmsnorm_fused(h, gamma.to(torch.float32), self.rms_norm_eps)

    def _encrypt_qk_gamma(self) -> dict:
        result = {}
        out_dtype = self.model_dtype if self.model_dtype is not None else torch.float32
        for l in range(1, self.num_layers):
            gamma_q_l = self.gamma_q[l].to(self.tee_device)
            gamma_k_l = self.gamma_k[l].to(self.tee_device)
            a1_l = self.a1[l - 1]
            a2_l = self.a2[l - 1]
            result[l] = {
                "gamma_q": (gamma_q_l * a1_l).to(out_dtype),
                "gamma_k": (gamma_k_l * a2_l).to(out_dtype),
            }
        return result

    @torch.no_grad()
    def init_request(
        self,
        token_ids: torch.LongTensor,
        attention_mask=None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        sigma: float = 1.0,
        qk_scale_range: float = 2.0,
        init_rng_seed: Optional[int] = None,
        **layer0_kwargs,
    ) -> tuple[torch.Tensor, dict]:
        B, N = token_ids.shape
        self._saved_r_mlp = None
        self._saved_h_P1 = None
        self._current_seq_len = N
        is_decode = N == 1 and self._layer0_past_key_values is not None
        L_minus_1 = self.num_layers - 1

        # Phase 3.5a R7: optional deterministic per-request RNG so that bit-identical
        # solo-vs-concurrent tests can verify state mux correctness. None ⇒ original
        # behavior (global RNG, untouched for production paths).
        rng = None
        if init_rng_seed is not None:
            rng = torch.Generator(device=self.tee_device)
            rng.manual_seed(int(init_rng_seed))

        with _operator_measure(self, "beta_generate", -1):
            self.beta = self._sample_beta(B, N, sigma, rng)

        # a1/a2 must persist across decode steps because KV cache K entries
        # have baked-in a2 scaling. Regenerating a1/a2 would break the
        # a1*a2=1 cancellation for cached K states.
        if self.a1 is None or not is_decode:
            with _operator_measure(self, "qk_scale_generate", -1):
                if qk_scale_range > 1.0:
                    c = qk_scale_range
                    log_c = torch.tensor(c).log()
                    if rng is None:
                        log_a1 = torch.empty(L_minus_1, device=self.tee_device).uniform_(-log_c, log_c)
                    else:
                        log_a1 = torch.empty(L_minus_1, device=self.tee_device).uniform_(
                            -log_c.item(), log_c.item(), generator=rng
                        )
                    self.a1 = log_a1.exp()
                    self.a2 = 1.0 / self.a1
                else:
                    self.a1 = torch.ones(L_minus_1, device=self.tee_device)
                    self.a2 = torch.ones(L_minus_1, device=self.tee_device)

        with _operator_measure(self, "sequence_permutation_generate", -1):
            if N > 1:
                if rng is None:
                    self.Pi_s = [torch.randperm(N, device=self.tee_device) for _ in range(L_minus_1)]
                else:
                    self.Pi_s = [torch.randperm(N, device=self.tee_device, generator=rng) for _ in range(L_minus_1)]
                self.Pi_s_inv = [torch.argsort(p) for p in self.Pi_s]
            else:
                identity = torch.arange(1, device=self.tee_device)
                self.Pi_s = [identity for _ in range(L_minus_1)]
                self.Pi_s_inv = [identity for _ in range(L_minus_1)]

        # encrypted_qk_gamma depends only on gamma_q/k (static) and a1/a2
        # (immutable during decode). Cache it to avoid redundant recomputation.
        if not is_decode or self.encrypted_qk_gamma is None:
            with _operator_measure(self, "qk_gamma_encrypt", -1):
                self.encrypted_qk_gamma = self._encrypt_qk_gamma()

        with _operator_measure(self, "embedding", -1):
            ids_clamped = token_ids.to(self.tee_device).clamp(0, self.W_embed.shape[0] - 1)
            h_0 = torch.nn.functional.embedding(ids_clamped, self.W_embed)
            layer_0_dtype = next(self.layer_0.parameters()).dtype
            h_0 = h_0.to(layer_0_dtype)

        if cache_position is None:
            past_len = 0
            if self._layer0_past_key_values is not None:
                past_len = self._layer0_past_key_values.get_seq_length()
            elif past_key_values is not None:
                past_len = past_key_values.get_seq_length()
            cache_position = torch.arange(past_len, past_len + N, device=self.tee_device)
        else:
            cache_position = cache_position.to(self.tee_device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        else:
            position_ids = position_ids.to(self.tee_device)

        layer0_kv = self._layer0_past_key_values
        if layer0_kv is None and not is_decode:
            layer0_kv = DynamicCache()

        with _operator_measure(self, "layer0", 0):
            rope_device = self.rotary_emb.inv_freq.device
            position_embeddings = self.rotary_emb(
                h_0.to(rope_device), position_ids.to(rope_device)
            )
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.tee_device)
            position_embeddings = tuple(
                t.to(self.tee_device) for t in position_embeddings
            )
            with torch.no_grad():
                h_1 = self._run_layer0(
                    h_0,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=layer0_kv,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
        self._layer0_past_key_values = layer0_kv

        with _operator_measure(self, "initial_feature_permutation", 0):
            h_1_perm = h_1.float()[:, :, self.P1]
        # In before_layer0 mode the addition is part of the layer0 timing.
        h_enc = h_1_perm
        if self.beta_injection == "after_layer0":
            with _operator_measure(self, "initial_mask_add", 0):
                h_enc = h_1_perm + self.beta
        if self.model_dtype is not None:
            h_enc = h_enc.to(self.model_dtype)

        return h_enc.to(self.tee_device), self.encrypted_qk_gamma

    def clear_request_state(self, zero_beta: bool = True) -> None:
        if zero_beta and self.beta is not None:
            self.beta.zero_()
        self.beta = None
        # NOTE: a1/a2 are NOT cleared here — they must persist across decode
        # steps because KV cache K entries have baked-in a2 scaling.
        # They are cleared in reset_kv_cache() at the start of a new generation.
        # NOTE: encrypted_qk_gamma is also NOT cleared here — it depends only
        # on a1/a2 (immutable during decode) and static gamma_q/k weights.
        # It is cleared in reset_kv_cache() together with a1/a2.
        self.Pi_s = None
        self.Pi_s_inv = None
        self._current_seq_len = None
        self._saved_h_P1 = None
        self._saved_r_mlp = None
        self._saved_h_P1_slices = None
        self._saved_r_mlp_slices = None

    def reset_kv_cache(self) -> None:
        self._layer0_past_key_values = None
        # Clear a1/a2 and encrypted_qk_gamma when KV cache is reset
        # (new generation session — a1/a2 will be regenerated in next init_request)
        self.a1 = None
        self.a2 = None
        self.encrypted_qk_gamma = None

    def export_request_state(self) -> dict:
        assert self.beta is not None, "call init_request() first"
        return {
            "beta": self.beta.detach().cpu(),
            "a1": self.a1.detach().cpu() if self.a1 is not None else None,
            "a2": self.a2.detach().cpu() if self.a2 is not None else None,
            "Pi_s": [p.detach().cpu() for p in self.Pi_s] if self.Pi_s else None,
            "Pi_s_inv": [p.detach().cpu() for p in self.Pi_s_inv] if self.Pi_s_inv else None,
            "current_seq_len": self._current_seq_len,
        }

    def import_request_state(self, state: dict) -> None:
        self.clear_request_state(zero_beta=False)
        self.beta = state["beta"].to(device=self.tee_device, dtype=torch.float32)
        if state.get("a1") is not None:
            self.a1 = state["a1"].to(device=self.tee_device, dtype=torch.float32)
            self.a2 = state["a2"].to(device=self.tee_device, dtype=torch.float32)
        if state.get("Pi_s") is not None:
            self.Pi_s = [p.to(device=self.tee_device, dtype=torch.long) for p in state["Pi_s"]]
            self.Pi_s_inv = [p.to(device=self.tee_device, dtype=torch.long) for p in state["Pi_s_inv"]]
        self._current_seq_len = state.get("current_seq_len")
        if self.a1 is not None:
            self.encrypted_qk_gamma = self._encrypt_qk_gamma()

    @torch.no_grad()
    def rmsnorm_attn_v4(self, h_enc: torch.Tensor, layer_idx: int) -> torch.Tensor:
        assert self.beta is not None, "call init_request() first"
        h_enc_local = self._from_gpu(h_enc)
        gamma = self.gamma_attn_P1[layer_idx].to(torch.float32)

        with _operator_measure(self, "next_layer_mask_remove", layer_idx):
            h_perm = h_enc_local - self.beta
        # When N>1, apply inverse sequence permutation from previous layer.
        # When N=1, Pi_s_inv is identity [0] so indexing is a no-op — skip it.
        if layer_idx > 1 and h_perm.shape[1] > 1:
            with _operator_measure(self, "next_layer_inverse_sequence", layer_idx):
                Pi_prev_inv = self.Pi_s_inv[layer_idx - 2]
                h_perm = h_perm[:, Pi_prev_inv, :]

        with _operator_measure(self, "rmsnorm_attn", layer_idx):
            h_norm_perm = self._rmsnorm_fused(h_perm, gamma, self.rms_norm_eps)
        self._saved_h_P1 = h_perm
        return self._to_gpu(h_norm_perm, h_enc)

    @torch.no_grad()
    def tee_mlp_with_residual(self, attn_out: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._saved_h_P1 is not None, "call rmsnorm_attn_v4() first"
        assert self.beta is not None, "call init_request() first"

        attn_out_local = self._from_gpu(attn_out)
        gamma = self.gamma_mlp_P1[layer_idx].to(torch.float32)

        with _operator_measure(self, "attention_residual", layer_idx):
            h_prime_P1 = self._saved_h_P1 + attn_out_local
        with _operator_measure(self, "rmsnorm_mlp", layer_idx):
            h_norm_P1 = self._rmsnorm_fused(h_prime_P1, gamma, self.rms_norm_eps)

        # When N>1, apply sequence permutation Pi_s to both norm and residual.
        # When N=1, Pi_s is identity [0] — skip stack+gather to avoid overhead.
        if h_prime_P1.shape[1] > 1:
            Pi_s = self.Pi_s[layer_idx - 1]
            with _operator_measure(self, "sequence_gather_mlp", layer_idx):
                stacked = torch.stack([h_norm_P1, h_prime_P1], dim=0)
                gathered = stacked[:, :, Pi_s, :]
                h_norm_mlp = gathered[0]
                r_mlp_base = gathered[1]
            with _operator_measure(self, "mask_add_mlp", layer_idx):
                r_mlp = r_mlp_base + self.beta
        else:
            h_norm_mlp = h_norm_P1
            with _operator_measure(self, "mask_add_mlp", layer_idx):
                r_mlp = h_prime_P1 + self.beta

        self._saved_h_P1 = None
        return self._to_gpu(h_norm_mlp, attn_out), self._to_gpu(r_mlp, attn_out)

    @torch.no_grad()
    def tee_mlp_v4_fused(self, attn_out: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Like tee_mlp_with_residual but returns only h_norm_mlp; saves r_mlp internally."""
        assert self._saved_h_P1 is not None, "call rmsnorm_attn_v4() first"
        assert self.beta is not None, "call init_request() first"

        attn_out_local = self._from_gpu(attn_out)
        gamma = self.gamma_mlp_P1[layer_idx].to(torch.float32)

        with _operator_measure(self, "attention_residual", layer_idx):
            h_prime_P1 = self._saved_h_P1 + attn_out_local
        with _operator_measure(self, "rmsnorm_mlp", layer_idx):
            h_norm_P1 = self._rmsnorm_fused(h_prime_P1, gamma, self.rms_norm_eps)

        if h_prime_P1.shape[1] > 1:
            Pi_s = self.Pi_s[layer_idx - 1]
            with _operator_measure(self, "sequence_gather_mlp", layer_idx):
                h_norm_mlp = h_norm_P1[:, Pi_s, :]
                r_mlp_base = h_prime_P1[:, Pi_s, :]
            with _operator_measure(self, "mask_add_mlp", layer_idx):
                r_mlp = r_mlp_base + self.beta
        else:
            h_norm_mlp = h_norm_P1
            with _operator_measure(self, "mask_add_mlp", layer_idx):
                r_mlp = h_prime_P1 + self.beta

        self._saved_h_P1 = None
        self._saved_r_mlp = r_mlp  # keep in TEE, not returned
        return self._to_gpu(h_norm_mlp, attn_out)

    @torch.no_grad()
    def tee_add_residual_and_rmsnorm_v4(self, mlp_output: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Add saved r_mlp + mlp_output to form h_enc, then do rmsnorm_attn_v4."""
        assert self._saved_r_mlp is not None, "call tee_mlp_v4_fused() first"
        assert self.beta is not None, "call init_request() first"

        mlp_local = self._from_gpu(mlp_output)
        with _operator_measure(self, "next_layer_residual", layer_idx):
            h_enc_local = self._saved_r_mlp + mlp_local
        self._saved_r_mlp = None

        gamma = self.gamma_attn_P1[layer_idx].to(torch.float32)
        with _operator_measure(self, "next_layer_mask_remove", layer_idx):
            h_perm = h_enc_local - self.beta
        if layer_idx > 1 and h_perm.shape[1] > 1:
            with _operator_measure(self, "next_layer_inverse_sequence", layer_idx):
                Pi_prev_inv = self.Pi_s_inv[layer_idx - 2]
                h_perm = h_perm[:, Pi_prev_inv, :]

        with _operator_measure(self, "rmsnorm_attn", layer_idx):
            h_norm_perm = self._rmsnorm_fused(h_perm, gamma, self.rms_norm_eps)
        self._saved_h_P1 = h_perm
        return self._to_gpu(h_norm_perm, mlp_output)

    # ================================================================
    # Column-streaming v5 ops (LOTUS_TP_MODE=columnstream)
    #
    # Each TP rank submits its own [B, N, d/tp] column slice. The two-phase
    # protocol (prep / finalize) lets Master accumulate sum_sq across tp
    # arrivals before broadcasting rms_inv back. The handler in
    # tee_server.py is responsible for the tp-way barrier and per-rank
    # finalize fan-out; these methods are pure column-wise math.
    #
    # Slice convention matches ColumnSliceLinear: rank-r holds the columns
    # [r*chunk : (r+1)*chunk] where chunk = d // tp. β is sliced lazily
    # via _beta_slice — storage stays full [B, N, d] for compatibility with
    # init_request / finalize / clear_request_state.
    # ================================================================

    def _column_chunk(self, tp: int) -> int:
        if tp <= 0:
            raise RuntimeError(f"column-stream: tp={tp} must be positive")
        if self.d % tp != 0:
            raise RuntimeError(
                f"column-stream: hidden dim d={self.d} not divisible by tp={tp}"
            )
        return self.d // tp

    @torch.no_grad()
    def _beta_slice(self, rank: int, tp: int) -> torch.Tensor:
        """Column slice of beta for rank-r (view, no copy)."""
        assert self.beta is not None, "call init_request() first"
        chunk = self._column_chunk(tp)
        return self.beta[..., rank * chunk:(rank + 1) * chunk]

    @torch.no_grad()
    def _gamma_attn_P1_slice(self, layer_idx: int, rank: int, tp: int) -> torch.Tensor:
        chunk = self._column_chunk(tp)
        return self.gamma_attn_P1[layer_idx][rank * chunk:(rank + 1) * chunk].to(torch.float32)

    @torch.no_grad()
    def _gamma_mlp_P1_slice(self, layer_idx: int, rank: int, tp: int) -> torch.Tensor:
        chunk = self._column_chunk(tp)
        return self.gamma_mlp_P1[layer_idx][rank * chunk:(rank + 1) * chunk].to(torch.float32)

    def _ensure_slice_caches(self, tp: int) -> None:
        if self._saved_h_P1_slices is None or len(self._saved_h_P1_slices) != tp:
            self._saved_h_P1_slices = [None] * tp
        if self._saved_r_mlp_slices is None or len(self._saved_r_mlp_slices) != tp:
            self._saved_r_mlp_slices = [None] * tp

    @torch.no_grad()
    def rmsnorm_attn_v5_columnstream_prep(
        self, h_enc_slice: torch.Tensor, layer_idx: int, rank: int, tp: int,
    ) -> torch.Tensor:
        """Column-streaming RMSNorm stage 1 (rank-r).

        Equivalent column-sliced version of rmsnorm_attn_v4 up to the point
        BEFORE the rms × γ application. Returns h_perm_slice on TEE device
        (float32). The handler accumulates partial_sum_sq across tp ranks
        and invokes _finalize after barrier.
        """
        assert self.beta is not None, "call init_request() first"
        self._ensure_slice_caches(tp)
        h_local = self._from_gpu(h_enc_slice)
        beta_slice = self._beta_slice(rank, tp)
        h_perm_slice = h_local - beta_slice
        if layer_idx > 1 and h_perm_slice.shape[1] > 1:
            Pi_prev_inv = self.Pi_s_inv[layer_idx - 2]
            h_perm_slice = h_perm_slice[:, Pi_prev_inv, :]
        return h_perm_slice

    @torch.no_grad()
    def rmsnorm_attn_v5_columnstream_finalize(
        self, h_perm_slice: torch.Tensor, rms_inv: torch.Tensor,
        layer_idx: int, rank: int, tp: int, ref_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Column-streaming RMSNorm stage 2 (rank-r): × rms_inv × γ_slice.

        rms_inv is the post-barrier accumulator on TEE device, shape [B, N].
        ref_tensor carries the slice's original device/dtype for _to_gpu.
        """
        gamma_slice = self._gamma_attn_P1_slice(layer_idx, rank, tp)
        h_norm_slice = h_perm_slice.float() * rms_inv.unsqueeze(-1) * gamma_slice
        # Cache h_perm_slice for the next op in the residual chain.
        self._ensure_slice_caches(tp)
        self._saved_h_P1_slices[rank] = h_perm_slice
        return self._to_gpu(h_norm_slice, ref_tensor)

    @torch.no_grad()
    def tee_mlp_v5_columnstream_prep(
        self, attn_out_slice: torch.Tensor, layer_idx: int, rank: int, tp: int,
    ) -> torch.Tensor:
        """Column-streaming MLP norm stage 1 (rank-r).

        Reads cached h_P1_slice for rank-r (set by rmsnorm_attn_v5 finalize),
        adds attn_out_slice → h_prime_P1_slice. Returns the unrenormalized
        slice; handler accumulates partial_sum_sq and invokes _finalize.
        """
        assert self.beta is not None, "call init_request() first"
        assert (
            self._saved_h_P1_slices is not None
            and self._saved_h_P1_slices[rank] is not None
        ), "rmsnorm_attn_v5_columnstream() must run first for this rank"
        attn_local = self._from_gpu(attn_out_slice)
        h_prime_P1_slice = self._saved_h_P1_slices[rank] + attn_local
        return h_prime_P1_slice

    @torch.no_grad()
    def tee_mlp_v5_columnstream_finalize(
        self, h_prime_P1_slice: torch.Tensor, rms_inv: torch.Tensor,
        layer_idx: int, rank: int, tp: int, ref_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Column-streaming MLP norm stage 2 (rank-r).

        Applies × rms_inv × γ_slice, then Π_s on the seq dim. Caches
        r_mlp_slice for the next layer's add_residual op and clears
        h_P1_slice (consumed).
        """
        self._ensure_slice_caches(tp)
        gamma_slice = self._gamma_mlp_P1_slice(layer_idx, rank, tp)
        h_norm_P1_slice = h_prime_P1_slice.float() * rms_inv.unsqueeze(-1) * gamma_slice

        beta_slice = self._beta_slice(rank, tp)
        if h_prime_P1_slice.shape[1] > 1:
            Pi_s = self.Pi_s[layer_idx - 1]
            h_norm_mlp_slice = h_norm_P1_slice[:, Pi_s, :]
            r_mlp_slice = h_prime_P1_slice[:, Pi_s, :] + beta_slice
        else:
            h_norm_mlp_slice = h_norm_P1_slice
            r_mlp_slice = h_prime_P1_slice + beta_slice

        self._saved_r_mlp_slices[rank] = r_mlp_slice
        self._saved_h_P1_slices[rank] = None
        return self._to_gpu(h_norm_mlp_slice, ref_tensor)

    @torch.no_grad()
    def tee_add_residual_and_rmsnorm_v5_columnstream_prep(
        self, mlp_output_slice: torch.Tensor, layer_idx: int, rank: int, tp: int,
    ) -> torch.Tensor:
        """Column-streaming add_residual + rmsnorm stage 1 (rank-r).

        h_enc_slice = saved_r_mlp_slice[rank] + mlp_output_slice.
        Then shift by β_slice and (optionally) apply Π_s_inv. Returns the
        unrenormalized slice for sum_sq accumulation.
        """
        assert self.beta is not None, "call init_request() first"
        assert (
            self._saved_r_mlp_slices is not None
            and self._saved_r_mlp_slices[rank] is not None
        ), "tee_mlp_v5_columnstream() must run first for this rank"
        mlp_local = self._from_gpu(mlp_output_slice)
        h_enc_local_slice = self._saved_r_mlp_slices[rank] + mlp_local
        self._saved_r_mlp_slices[rank] = None

        beta_slice = self._beta_slice(rank, tp)
        h_perm_slice = h_enc_local_slice - beta_slice
        if layer_idx > 1 and h_perm_slice.shape[1] > 1:
            Pi_prev_inv = self.Pi_s_inv[layer_idx - 2]
            h_perm_slice = h_perm_slice[:, Pi_prev_inv, :]
        return h_perm_slice

    @torch.no_grad()
    def tee_add_residual_and_rmsnorm_v5_columnstream_finalize(
        self, h_perm_slice: torch.Tensor, rms_inv: torch.Tensor,
        layer_idx: int, rank: int, tp: int, ref_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Column-streaming add_residual + rmsnorm stage 2 (rank-r).

        Mirrors rmsnorm_attn_v5_columnstream_finalize but uses gamma_attn
        (next layer's attn norm). Caches h_perm_slice for the next round.
        """
        self._ensure_slice_caches(tp)
        gamma_slice = self._gamma_attn_P1_slice(layer_idx, rank, tp)
        h_norm_slice = h_perm_slice.float() * rms_inv.unsqueeze(-1) * gamma_slice
        self._saved_h_P1_slices[rank] = h_perm_slice
        return self._to_gpu(h_norm_slice, ref_tensor)

    @torch.no_grad()
    def finalize_and_sample(
        self, final_input: torch.Tensor, logits_to_keep: int = 0,
        temperature: float = 0, top_k: int = 0, top_p: float = 1.0,
    ) -> torch.Tensor:
        """Finalize + sample token inside TEE. Returns token ID [B] instead of logits [B,N,V]."""
        assert self.beta is not None, "call init_request() first"
        local = self._from_gpu(final_input)

        # If fused path left r_mlp in TEE, complete the residual addition
        if self._saved_r_mlp is not None:
            with _operator_measure(self, "final_residual", -1):
                local = self._saved_r_mlp + local
            self._saved_r_mlp = None

        Pi_last_inv = self.Pi_s_inv[-1]
        gamma_final = self.gamma_final.to(torch.float32)

        beta_fin = self.beta
        if logits_to_keep > 0 and local.shape[1] > logits_to_keep:
            keep_src = Pi_last_inv[-logits_to_keep:]
            local = local[:, keep_src, :]
            beta_fin = self.beta[:, keep_src, :]
            Pi_last_inv = torch.arange(logits_to_keep, device=self.tee_device, dtype=torch.long)

        with _operator_measure(self, "final_mask_remove", -1):
            h_shifted = local - beta_fin
        if h_shifted.shape[1] > 1:
            with _operator_measure(self, "final_inverse_sequence", -1):
                h_L_P1 = h_shifted[:, Pi_last_inv, :]
        else:
            h_L_P1 = h_shifted
        with _operator_measure(self, "final_inverse_feature", -1):
            h_L = h_L_P1[:, :, self.P1_inv]
        with _operator_measure(self, "final_rmsnorm", -1):
            h_fin = self._rmsnorm_fused(h_L, gamma_final, self.rms_norm_eps)

        if logits_to_keep > 0 and h_fin.shape[1] > logits_to_keep:
            h_fin = h_fin[:, -logits_to_keep:, :]

        with _operator_measure(self, "lm_head", -1):
            logits = torch.nn.functional.linear(
                h_fin,
                self.W_lm.to(device=self.tee_device, dtype=torch.float32),
            )
        self.clear_request_state()

        # Sample
        with _operator_measure(self, "token_select", -1):
            last_logits = logits[:, -1, :]
            if temperature <= 0:
                return last_logits.argmax(dim=-1)
            last_logits = last_logits / max(temperature, 1e-8)
            if top_k > 0:
                topk_vals, _ = last_logits.topk(min(top_k, last_logits.size(-1)))
                last_logits[last_logits < topk_vals[:, -1:]] = float("-inf")
            if top_p < 1.0:
                sorted_logits, sorted_indices = last_logits.sort(descending=True)
                cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
                remove = cumulative - sorted_logits.softmax(dim=-1) >= top_p
                sorted_logits[remove] = float("-inf")
                last_logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)
            probs = last_logits.softmax(dim=-1)
            return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @torch.no_grad()
    def finalize(self, h_enc_final: torch.Tensor, logits_to_keep: int = 0) -> torch.Tensor:
        assert self.beta is not None, "call init_request() first"
        h_enc_local = self._from_gpu(h_enc_final)
        # If fused path left r_mlp in TEE, complete the residual addition
        if self._saved_r_mlp is not None:
            with _operator_measure(self, "final_residual", -1):
                h_enc_local = self._saved_r_mlp + h_enc_local
            self._saved_r_mlp = None
        Pi_last_inv = self.Pi_s_inv[-1]
        gamma_final = self.gamma_final.to(torch.float32)

        beta_fin = self.beta
        if logits_to_keep > 0 and h_enc_local.shape[1] > logits_to_keep:
            keep_src = Pi_last_inv[-logits_to_keep:]
            h_enc_local = h_enc_local[:, keep_src, :]
            beta_fin = self.beta[:, keep_src, :]
            Pi_last_inv = torch.arange(logits_to_keep, device=self.tee_device, dtype=torch.long)

        with _operator_measure(self, "final_mask_remove", -1):
            h_shifted = h_enc_local - beta_fin
        # When N=1, Pi_last_inv is identity [0] — skip the no-op indexing.
        if h_shifted.shape[1] > 1:
            with _operator_measure(self, "final_inverse_sequence", -1):
                h_L_P1 = h_shifted[:, Pi_last_inv, :]
        else:
            h_L_P1 = h_shifted
        with _operator_measure(self, "final_inverse_feature", -1):
            h_L = h_L_P1[:, :, self.P1_inv]
        with _operator_measure(self, "final_rmsnorm", -1):
            h_fin = self._rmsnorm_fused(h_L, gamma_final, self.rms_norm_eps)

        if logits_to_keep > 0 and h_fin.shape[1] > logits_to_keep:
            h_fin = h_fin[:, -logits_to_keep:, :]

        with _operator_measure(self, "lm_head", -1):
            logits = torch.nn.functional.linear(
                h_fin,
                self.W_lm.to(device=self.tee_device, dtype=torch.float32),
            )
        self.clear_request_state()
        return logits


@use_kernelized_func(apply_rotary_pos_emb)
class SecureQwen3AttentionV3(nn.Module):
    """
    V3 Attention with pre-permuted weights and encrypted QK γ from TEE.
    Input: h_norm·P₁. Output: attn_out·P₁.
    """

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)

        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self._operator_profiler = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple,
        attention_mask: torch.Tensor | None,
        encrypted_qk_gamma: dict,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        with _operator_measure(self, "qkv_projection", self.layer_idx):
            query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        gamma_q = encrypted_qk_gamma[self.layer_idx]["gamma_q"].to(hidden_states.device)
        gamma_k = encrypted_qk_gamma[self.layer_idx]["gamma_k"].to(hidden_states.device)
        with _operator_measure(self, "qk_rmsnorm", self.layer_idx):
            query_states = self._head_rmsnorm(query_states, gamma_q)
            key_states = self._head_rmsnorm(key_states, gamma_k)

        cos, sin = position_embeddings
        cos = cos.to(device=query_states.device, dtype=query_states.dtype)
        sin = sin.to(device=query_states.device, dtype=query_states.dtype)
        with _operator_measure(self, "rope", self.layer_idx):
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            with _operator_measure(self, "kv_cache_update", self.layer_idx):
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )

        if attention_mask is not None:
            attention_mask = attention_mask.to(device=query_states.device)

        attention_interface: Callable = eager_attention_forward
        if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
        elif hasattr(ALL_ATTENTION_FUNCTIONS, "get"):
            attention_interface = ALL_ATTENTION_FUNCTIONS.get(
                self.config._attn_implementation, eager_attention_forward
            )

        with _operator_measure(self, "attention", self.layer_idx):
            attn_output, attn_weights = attention_interface(
                self,
                query_states, key_states, value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )

        with _operator_measure(self, "output_projection", self.layer_idx):
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    def set_operator_profiler(self, profiler) -> None:
        self._operator_profiler = profiler

    def _head_rmsnorm(self, x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f = x.to(torch.float32)
        variance = x_f.pow(2).mean(-1, keepdim=True)
        x_normed = x_f * torch.rsqrt(variance + self.config.rms_norm_eps)
        if gamma.dim() == 1:
            gamma = gamma.view(1, 1, 1, -1)
        else:
            n_rep = x.shape[1] // gamma.shape[0]
            if n_rep > 1:
                gamma = gamma.unsqueeze(1).expand(-1, n_rep, -1).reshape(-1, gamma.shape[-1])
            gamma = gamma.unsqueeze(0).unsqueeze(2)
        return (gamma.to(input_dtype) * x_normed.to(input_dtype))


class SecureQwen3DecoderLayerV3(nn.Module):
    """V3/V4 GPU-side decoder layer with Dual-Invariant protection."""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_final_layer = layer_idx == config.num_hidden_layers - 1
        self.self_attn = SecureQwen3AttentionV3(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config, layer_idx=layer_idx)
        self.attention_type = (
            config.layer_types[layer_idx]
            if hasattr(config, "layer_types") else "full_attention"
        )
        self._operator_profiler = None

    def set_operator_profiler(self, profiler) -> None:
        self._operator_profiler = profiler
        self.self_attn.set_operator_profiler(profiler)
        self.mlp.set_operator_profiler(profiler)

    def forward(
        self,
        hidden_states_enc: torch.Tensor,
        tee: "TEESecureInferenceV3",
        encrypted_qk_gamma: dict,
        attention_mask=None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings=None,
        use_v4: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        layer_device = next(self.self_attn.q_proj.parameters()).device
        # Both historical flags select the same residual placement.
        return self._forward_v4(
            hidden_states_enc, tee, encrypted_qk_gamma,
            attention_mask, past_key_values, cache_position,
            position_embeddings, layer_device, **kwargs,
        )

    def _forward_v4(
        self, hidden_states_enc, tee, encrypted_qk_gamma,
        attention_mask, past_key_values, cache_position,
        position_embeddings, layer_device, **kwargs,
    ) -> torch.Tensor:
        h_norm_perm, residual_enc = tee.rmsnorm_attn(hidden_states_enc, self.layer_idx)
        if h_norm_perm.device != layer_device:
            h_norm_perm = h_norm_perm.to(layer_device, non_blocking=True)
            residual_enc = residual_enc.to(layer_device, non_blocking=True)

        attn_output, _ = self.self_attn(
            hidden_states=h_norm_perm,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            encrypted_qk_gamma=encrypted_qk_gamma,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )
        with _operator_measure(self, "attention_residual", self.layer_idx):
            masked_sum = residual_enc + attn_output
        mlp_input = tee.tee_mlp_input(masked_sum, self.layer_idx, phase="prepare").to(layer_device)
        mlp_output = self.mlp(mlp_input)
        residual_operator = "final_residual" if self.is_final_layer else "next_layer_residual"
        with _operator_measure(self, residual_operator, self.layer_idx):
            return tee.tee_mlp_input(mlp_output, self.layer_idx, phase="finish").to(layer_device)

    _forward_v3 = _forward_v4


class SecureQwen3ForCausalLMV3(nn.Module):
    """
    V3/V4 End-to-end secure causal LM with Dual-Invariant protection.

    Usage:
        base_model = Qwen3ForCausalLM.from_pretrained(...)
        secure_model = SecureQwen3ForCausalLMV3.from_qwen3(base_model, perm_seed=42, use_v4=True)
        logits = secure_model(input_ids, sigma=1.0)  # single forward
        tokens = secure_model.generate(input_ids, max_new_tokens=100)  # autoregressive
    """

    def __init__(
        self,
        tee: TEESecureInferenceV3,
        layers: nn.ModuleList,
        rotary_emb: nn.Module,
        config: Qwen3Config,
        use_v4: bool = False,
    ):
        super().__init__()
        self.tee = tee
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.config = config
        self.use_v4 = use_v4
        self.has_sliding_layers = "sliding_attention" in config.layer_types
        self._operator_profiler = None

    def set_operator_profiler(self, profiler) -> None:
        """Attach one collector to every direct LOTUS-GT semantic boundary."""
        self._operator_profiler = profiler
        self.tee.set_operator_profiler(profiler)
        for layer in self.layers:
            layer.set_operator_profiler(profiler)

    @staticmethod
    def _resolve_layer_device_plan(
        model: "Qwen3ForCausalLM",
        num_secure_layers: int,
        layer_devices: Optional[list[str]] = None,
        tee_device: Optional[str] = None,
    ) -> list[str]:
        if num_secure_layers <= 0:
            return []

        tee_device_str = None
        if tee_device is not None:
            try:
                tee_device_str = str(torch.device(tee_device))
            except Exception:
                tee_device_str = tee_device

        resolved: list[str] = []
        if layer_devices:
            for d in layer_devices:
                ds = str(torch.device(d.strip()))
                if ds not in resolved:
                    resolved.append(ds)
        else:
            seen: list[str] = []
            for l in range(1, model.config.num_hidden_layers):
                src = model.model.layers[l]
                if src is None:
                    continue
                try:
                    dev = str(next(src.parameters()).device)
                except StopIteration:
                    continue
                if dev not in seen and "meta" not in dev:
                    seen.append(dev)
            resolved = seen or [str(next(model.parameters()).device)]

        if tee_device_str:
            non_tee = [d for d in resolved if d != tee_device_str]
            if non_tee:
                resolved = non_tee

        return [resolved[i % len(resolved)] for i in range(num_secure_layers)]

    @staticmethod
    def _build_secure_layer(
        src: nn.Module,
        config: Qwen3Config,
        layer_idx: int,
        permuter: WeightPrePermuter,
        model_dtype: torch.dtype,
        target_device: str,
    ) -> "SecureQwen3DecoderLayerV3":
        slayer = SecureQwen3DecoderLayerV3(config, layer_idx=layer_idx)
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
    def prepare_runtime_from_qwen3(
        cls,
        model: "Qwen3ForCausalLM",
        tee_device: str = "cpu",
        perm_seed: int = 42,
        layer_devices: Optional[list[str]] = None,
        beta_dist: str = "normal", beta_injection: str = "after_layer0",
    ) -> dict:
        config = model.config
        L = config.num_hidden_layers
        n_heads = config.num_attention_heads
        n_kv_heads = config.num_key_value_heads
        head_dim = getattr(config, "head_dim", config.hidden_size // n_heads)

        def _tee_w(t):
            return t.detach().clone().to(device=tee_device, dtype=torch.float32)

        gamma_attn = [_tee_w(model.model.layers[l].input_layernorm.weight) for l in range(L)]
        gamma_mlp = [_tee_w(model.model.layers[l].post_attention_layernorm.weight) for l in range(L)]
        gamma_final = _tee_w(model.model.norm.weight)
        gamma_q = [_tee_w(model.model.layers[l].self_attn.q_norm.weight) for l in range(L)]
        gamma_k = [_tee_w(model.model.layers[l].self_attn.k_norm.weight) for l in range(L)]
        W_embed = _tee_w(model.model.embed_tokens.weight)
        W_lm = _tee_w(model.lm_head.weight)

        model_dtype = next(model.parameters()).dtype
        is_cuda_tee = isinstance(tee_device, str) and "cuda" in tee_device
        layer_0_dtype = model_dtype if is_cuda_tee else torch.float32
        layer_0 = Qwen3DecoderLayer(config, layer_idx=0)
        layer_0.load_state_dict({k: v.detach().clone() for k, v in model.model.layers[0].state_dict().items()})
        layer_0 = layer_0.to(device=tee_device, dtype=layer_0_dtype).eval()

        rotary_emb = Qwen3RotaryEmbedding(config=config).eval()
        permuter = WeightPrePermuter(config, seed=perm_seed)

        layer_device_plan = cls._resolve_layer_device_plan(
            model, max(L - 1, 0), layer_devices=layer_devices, tee_device=tee_device
        )

        tee = TEESecureInferenceV3(
            gamma_attn=gamma_attn, gamma_mlp=gamma_mlp, gamma_final=gamma_final,
            gamma_q=gamma_q, gamma_k=gamma_k,
            W_embed=W_embed, W_lm=W_lm,
            layer_0=layer_0, rotary_emb=rotary_emb,
            permutations=permuter.get_permutations(),
            n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim,
            num_layers=L, tee_device=tee_device,
            rms_norm_eps=config.rms_norm_eps, model_dtype=model_dtype,
            beta_dist=beta_dist, beta_injection=beta_injection,
        )

        return {
            "config": config, "tee": tee, "rotary_emb": rotary_emb,
            "permuter": permuter, "model_dtype": model_dtype,
            "layer_devices": layer_device_plan,
        }

    @classmethod
    def from_qwen3(
        cls,
        model: "Qwen3ForCausalLM",
        tee_device: str = "cpu",
        perm_seed: int = 42,
        layer_devices: Optional[list[str]] = None,
        use_v4: bool = False,
        beta_dist: str = "normal", beta_injection: str = "after_layer0",
        release_source_layers: bool = True,
    ) -> "SecureQwen3ForCausalLMV3":
        runtime = cls.prepare_runtime_from_qwen3(
            model, tee_device=tee_device, perm_seed=perm_seed, layer_devices=layer_devices,
            beta_dist=beta_dist, beta_injection=beta_injection,
        )
        config = runtime["config"]
        tee = runtime["tee"]
        permuter = runtime["permuter"]
        model_dtype = runtime["model_dtype"]
        layer_device_plan = runtime["layer_devices"]

        L = config.num_hidden_layers
        secure_layers = nn.ModuleList()
        for l in range(1, L):
            src = model.model.layers[l]
            slayer = cls._build_secure_layer(
                src, config=config, layer_idx=l, permuter=permuter,
                model_dtype=model_dtype, target_device=layer_device_plan[l - 1],
            )
            secure_layers.append(slayer)
            if release_source_layers:
                model.model.layers[l] = None
            if l % 8 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return cls(
            tee=tee, layers=secure_layers, rotary_emb=runtime["rotary_emb"],
            config=config, use_v4=use_v4,
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask=None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: int = 0,
        sigma: float = 1.0,
        qk_scale_range: float = 2.0,
        init_rng_seed: Optional[int] = None,
        **kwargs,
    ) -> torch.Tensor:
        B, N = input_ids.shape
        first_layer_device = next(self.layers[0].self_attn.q_proj.parameters()).device
        if input_ids.device != first_layer_device:
            input_ids = input_ids.to(first_layer_device, non_blocking=True)
        device = input_ids.device

        if cache_position is None:
            # Use layer_idx=1 (first GPU layer) since layer 0 is in TEE
            # and doesn't populate the external DynamicCache.
            first_gpu_layer_idx = self.layers[0].layer_idx if self.layers else 1
            past_len = past_key_values.get_seq_length(first_gpu_layer_idx) if past_key_values else 0
            cache_position = torch.arange(past_len, past_len + N, device=device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        dummy_embeds = torch.zeros(
            B, N, self.config.hidden_size,
            device=device, dtype=self.layers[0].self_attn.q_proj.weight.dtype,
        )
        _mask_base = dict(
            config=self.config, attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        def _make_causal(fn, **extra):
            import inspect as _inspect
            _params = set(_inspect.signature(fn).parameters)
            kwargs = {k: v for k, v in _mask_base.items() if k in _params}
            if "cache_position" in _params:
                kwargs["cache_position"] = cache_position
            embed_key = "inputs_embeds" if "inputs_embeds" in _params else "input_embeds"
            return fn(**kwargs, **{embed_key: dummy_embeds}, **extra)

        causal_mask_mapping = {"full_attention": _make_causal(create_causal_mask)}
        if self.has_sliding_layers:
            causal_mask_mapping["sliding_attention"] = _make_causal(create_sliding_window_causal_mask)

        h_enc, encrypted_qk_gamma = self.tee.init_request(
            token_ids=input_ids,
            attention_mask=causal_mask_mapping["full_attention"],
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            sigma=sigma, qk_scale_range=qk_scale_range,
            init_rng_seed=init_rng_seed,
        )
        h_enc = h_enc.to(device)

        rotary_cache: dict = {}
        for _layer in self.layers:
            _dev = next(_layer.self_attn.q_proj.parameters()).device
            if _dev not in rotary_cache:
                _pid = position_ids.to(_dev) if position_ids.device != _dev else position_ids
                rotary_cache[_dev] = self.rotary_emb(
                    torch.empty(1, device=_dev, dtype=h_enc.dtype), _pid
                )

        mask_cache: dict = {}
        gamma_cache: dict = {}

        for layer in self.layers:
            layer_device = next(layer.self_attn.q_proj.parameters()).device
            if h_enc.device != layer_device:
                h_enc = h_enc.to(layer_device, non_blocking=True)

            cache_position_l = cache_position.to(layer_device) if cache_position.device != layer_device else cache_position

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

            h_enc = layer(
                h_enc,
                tee=self.tee,
                encrypted_qk_gamma=layer_gamma,
                attention_mask=layer_mask,
                past_key_values=past_key_values,
                cache_position=cache_position_l,
                position_embeddings=rotary_cache[layer_device],
                use_v4=self.use_v4,
                **kwargs,
            )

        return self.tee.finalize(h_enc, logits_to_keep=logits_to_keep)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        do_sample: bool = True,
        sigma: float = 1.0,
        qk_scale_range: float = 2.0,
        eos_token_id: Optional[int] = None,
    ) -> torch.LongTensor:
        B, N = input_ids.shape
        device = input_ids.device

        past_key_values = DynamicCache()
        self.tee.reset_kv_cache()

        logits = self.forward(
            input_ids, past_key_values=past_key_values,
            logits_to_keep=1, sigma=sigma, qk_scale_range=qk_scale_range,
        )

        next_token = self._sample(logits[:, -1, :], temperature, top_k, top_p, do_sample)
        generated = [next_token]

        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

            logits = self.forward(
                next_token.unsqueeze(1),
                past_key_values=past_key_values,
                logits_to_keep=1, sigma=sigma, qk_scale_range=qk_scale_range,
            )

            next_token = self._sample(logits[:, -1, :], temperature, top_k, top_p, do_sample)
            generated.append(next_token)

        gen_tensor = torch.stack(generated, dim=1).to(input_ids.device)
        return torch.cat([input_ids, gen_tensor], dim=1)

    @staticmethod
    def _sample(
        logits: torch.Tensor, temperature: float,
        top_k: int, top_p: float, do_sample: bool,
    ) -> torch.LongTensor:
        if not do_sample:
            return logits.argmax(dim=-1)

        logits = logits / max(temperature, 1e-6)

        if top_k > 0:
            top_k = min(top_k, logits.size(-1))
            kth_val = logits.topk(top_k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < kth_val, float("-inf"))

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
            cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
            mask = cumulative_probs - sorted_logits.softmax(dim=-1) >= top_p
            sorted_logits[mask] = float("-inf")
            logits = sorted_logits.scatter(1, sorted_idx, sorted_logits)

        probs = logits.softmax(dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


def build_secure_model(
    plaintext_model: "Qwen3ForCausalLM",
    tee_device: str = "cuda:1",
    perm_seed: int = 42,
    use_v4: bool = True,
    layer_devices: Optional[list[str]] = None,
    beta_dist: str = "normal", beta_injection: str = "after_layer0",
) -> SecureQwen3ForCausalLMV3:
    return SecureQwen3ForCausalLMV3.from_qwen3(
        plaintext_model, tee_device=tee_device,
        perm_seed=perm_seed, layer_devices=layer_devices, use_v4=use_v4,
        beta_dist=beta_dist, beta_injection=beta_injection,
    )


__all__ = [
    "Qwen3ForCausalLM",
    "Qwen3ForQuestionAnswering",
    "Qwen3PreTrainedModel",
    "Qwen3Model",
    "Qwen3ForSequenceClassification",
    "Qwen3ForTokenClassification",
    "WeightPrePermuter",
    "TEESecureInferenceV3",
    "SecureQwen3AttentionV3",
    "SecureQwen3DecoderLayerV3",
    "SecureQwen3ForCausalLMV3",
    "build_secure_model",
]
