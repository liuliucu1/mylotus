"""
LOTUS LLaMA3 for vLLM with Remote TEE + Pipeline Parallelism.

Key difference from Qwen3: LLaMA3 has NO QK RMSNorm (q_norm/k_norm),
so there is no encrypted_qk_gamma / a1,a2 scaling.

Uses vLLM-native PagedAttention for KV cache management.
TEE handles: embedding, layer 0, all RMSNorms, LM head, finalize.
GPU handles: QKV projection (pre-permuted weights), attention, MLP.

Architecture:
    TEE Server (remote CPU/TDX) ←→ TCP RPC
    PP Stage 0 (GPU:0): Layers 1 .. k       ← vLLM PagedAttention + MLP
    PP Stage 1 (GPU:1): Layers k+1 .. N-1   ← vLLM PagedAttention + MLP

Row-parallel block (two RPCs):
    TEE: finish previous MLP addition, return normalized input and masked skip.
    GPU: add attention output to the skip.
    TEE: normalize and permute the sum, keep the MLP skip.
    GPU: return MLP output for the next boundary or finalization.

Why PagedAttention works:
    - Attention phase has NO sequence permutation (Πs only in MLP phase)
    - P₁ is feature-dim permutation → Q·P₁ @ (K·P₁)^T = Q @ K^T (orthogonal)
    - RoPE uses correct (unpermuted) positions

Usage:
    python run_vllm_lotus.py \\
        --model_path /path/to/llama3 \\
        --tee_host <tee_ip> --tee_port 50051
"""

import gc
import logging
import os
import sys
from collections.abc import Iterable
from itertools import islice
from typing import Optional, Union

import torch
from torch import nn

# ---------------------------------------------------------------------------
# Path setup for Lotus_pub imports
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEPLOY_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
_lotus_path = os.path.join(DEPLOY_ROOT, "Lotus_pub")
if _lotus_path not in sys.path:
    sys.path.insert(0, _lotus_path)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from remote_tee import RemoteTEE, run_masked_decoder

# vLLM imports
from vllm.model_executor.layers.attention import Attention
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state: RemoteTEE connection (no encrypted gamma for LLaMA3)
# ---------------------------------------------------------------------------
_REMOTE_TEE: Optional[RemoteTEE] = None


def set_remote_tee(tee: RemoteTEE):
    global _REMOTE_TEE
    _REMOTE_TEE = tee


def _auto_init_from_env():
    global _REMOTE_TEE
    host = os.environ.get("LOTUS_TEE_HOST")
    port = os.environ.get("LOTUS_TEE_PORT", "50051")
    if host:
        logger.info(f"Auto-connecting to TEE from env: {host}:{port}")
        tee = RemoteTEE(host, int(port))
        set_remote_tee(tee)
        logger.info("TEE auto-connection established.")


def get_remote_tee() -> RemoteTEE:
    if _REMOTE_TEE is None:
        _auto_init_from_env()
    assert _REMOTE_TEE is not None, (
        "No TEE connection. Call set_remote_tee() or set LOTUS_TEE_HOST env var."
    )
    return _REMOTE_TEE


# ---------------------------------------------------------------------------
# LOTUS Attention: vLLM PagedAttention + pre-permuted weights (NO QK-norm)
# ---------------------------------------------------------------------------

class Llama3LOTUSAttention(nn.Module):
    """
    LLaMA3 attention with LOTUS security + vLLM PagedAttention.
    No QK RMSNorm — simpler than Qwen3 version.

    Input:  h_norm·P₁  (from TEE RMSNorm, P₁ feature-permuted, correct positions)
    Output: attn_out·P₁ (same P₁ space, for TEE to undo)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_position: int = 131072,
        rope_theta: float = 500000,
        rope_scaling: Optional[dict] = None,
        rope_parameters: Optional[dict] = None,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        from lotus_tp_boundary import local_heads
        self.num_heads, self.num_kv_heads = local_heads(
            num_heads, num_kv_heads, get_tensor_model_parallel_world_size())
        self.head_dim = head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        self.scaling = head_dim ** -0.5
        self.layer_index = extract_layer_index(prefix)

        # QKV + O projections (weights transformed before loading)
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            head_dim,
            num_heads,
            num_kv_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # RoPE
        if rope_parameters is not None:
            self.rotary_emb = get_rope(
                head_dim,
                max_position=max_position,
                rope_parameters=rope_parameters,
            )
        else:
            self.rotary_emb = get_rope(
                head_dim,
                rotary_dim=head_dim,
                max_position=max_position,
                base=rope_theta,
                rope_scaling=rope_scaling,
            )

        # vLLM PagedAttention
        self.attn = Attention(
            self.num_heads,
            head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # QKV projection (pre-permuted weights)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # NO QK-norm for LLaMA3 (unlike Qwen3)

        # RoPE (correct positions, no sequence permutation in attention phase)
        q, k = self.rotary_emb(positions, q, k)

        # PagedAttention with KV cache
        attn_output = self.attn(q, k, v)

        # O projection (pre-permuted weights)
        output, _ = self.o_proj(attn_output)
        return output


# ---------------------------------------------------------------------------
# MLP (standard, weights will be pre-permuted)
# ---------------------------------------------------------------------------

class Llama3LOTUSMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}")
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


# ---------------------------------------------------------------------------
# Decoder Layer: TEE RMSNorm + vLLM Attention + TEE MLP-norm + vLLM MLP
# ---------------------------------------------------------------------------

class Llama3LOTUSDecoderLayer(nn.Module):
    """
    Decoder layer with Remote TEE for RMSNorm, vLLM for attention + MLP.

    The TEE retains the MLP skip across layers.
    """

    def __init__(
        self,
        config,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_index = extract_layer_index(prefix)

        rope_theta = getattr(config, "rope_theta", 500000)
        rope_scaling = getattr(config, "rope_scaling", None)
        rope_parameters = getattr(config, "rope_parameters", None)
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        attention_bias = getattr(config, "attention_bias", False)

        self.self_attn = Llama3LOTUSAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            max_position=config.max_position_embeddings,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            rope_parameters=rope_parameters,
            cache_config=cache_config,
            quant_config=quant_config,
            bias=attention_bias,
            prefix=f"{prefix}.self_attn",
        )

        mlp_bias = getattr(config, "mlp_bias", False)
        self.mlp = Llama3LOTUSMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            bias=mlp_bias,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        from lotus_req_context import get_current_req_id
        return run_masked_decoder(
            self, get_remote_tee(), positions, hidden_states, get_current_req_id(),
        )


# ---------------------------------------------------------------------------
# Model backbone with PP support
# ---------------------------------------------------------------------------

class Llama3LOTUSModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.worker_dtype = vllm_config.model_config.dtype

        self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: self._make_layer(config, cache_config, quant_config, prefix),
            prefix=f"{prefix}.layers",
        )

        self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    @staticmethod
    def _make_layer(config, cache_config, quant_config, prefix):
        layer_idx = extract_layer_index(prefix)
        if layer_idx == 0:
            return PPMissingLayer()
        return Llama3LOTUSDecoderLayer(
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        # --- Phase 3.5a: stamp req_id on every Master RPC --------------
        from lotus_req_context import try_extract_vllm_req_id, set_current_req_id
        _req_id_u64 = try_extract_vllm_req_id()
        _req_ctx = set_current_req_id(_req_id_u64)
        _req_ctx.__enter__()
        try:
            return self._forward_impl(input_ids, positions, intermediate_tensors, inputs_embeds, _req_id_u64)
        except BaseException:
            # R5: forward aborted before finalize → clear Master state.
            try:
                from lotus_tp_boundary import tee_clear_rank0
                _tee_for_cleanup = get_remote_tee()
                tee_clear_rank0(_tee_for_cleanup.clear_request_state, req_id=_req_id_u64)
            except Exception:  # pragma: no cover
                logger.exception("forward cleanup tee_clear_rank0 failed")
            raise
        finally:
            _req_ctx.__exit__(None, None, None)

    def _forward_impl(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors],
        inputs_embeds: Optional[torch.Tensor],
        req_id: int,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        from lotus_req_context import in_warmup
        if in_warmup():
            hidden = torch.zeros(positions.shape[0], self.config.hidden_size,
                                 device=positions.device, dtype=self.worker_dtype)
            for layer in islice(self.layers, self.start_layer, self.end_layer):
                if not isinstance(layer, PPMissingLayer):
                    hidden = layer.mlp(layer.self_attn(positions=positions, hidden_states=hidden))
            if not get_pp_group().is_last_rank:
                return IntermediateTensors({"hidden_states": hidden, "residual": torch.zeros_like(hidden)})
            return hidden.new_zeros((len(positions), self.config.vocab_size))
        tee = get_remote_tee()

        if get_pp_group().is_first_rank:
            input_ids_2d = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
            pos_2d = positions.unsqueeze(0) if positions.dim() == 1 else positions
            cache_pos = positions if positions.dim() == 1 else positions.squeeze(0)

            # LLaMA3 init_request returns (h_enc, encrypted_qk_gamma) where
            # encrypted_qk_gamma is None for LLaMA3 (no QK-norm). Under TP>1
            # only rank 0 calls Master; h_enc is broadcast to TP group.
            from lotus_tp_boundary import tee_init_request_rank0
            h_enc, _ = tee_init_request_rank0(
                tee.init_request,
                token_ids=input_ids_2d,
                position_ids=pos_2d,
                cache_position=cache_pos,
                gpu_device=positions.device,
                has_qk_gamma=False,
                req_id=req_id,
            )

            hidden_states = h_enc.squeeze(0).to(positions.device, dtype=self.worker_dtype)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            if residual.numel() == 0:
                residual = torch.empty(0, device=hidden_states.device)

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            if isinstance(layer, PPMissingLayer):
                continue
            hidden_states, residual = layer(positions, hidden_states, residual)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({
                "hidden_states": hidden_states,
                "residual": torch.zeros_like(hidden_states),
            })

        # TEE: finalize — under TP>1 only rank 0 calls Master; broadcast logits.
        from lotus_tp_boundary import tee_finalize_rank0
        logits = tee_finalize_rank0(
            tee.finalize, hidden_states.unsqueeze(0),
            gpu_device=positions.device,
            req_id=req_id,
        )
        hidden_states = logits.squeeze(0).to(positions.device)

        return hidden_states


# ---------------------------------------------------------------------------
# Top-level CausalLM — register with vLLM ModelRegistry
# ---------------------------------------------------------------------------

class Llama3LOTUSForCausalLM(nn.Module, SupportsPP):
    """
    LOTUS-protected LLaMA3 for vLLM serving with Remote TEE.
    No QK RMSNorm — simpler weight loading than Qwen3.
    """

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config

        self.model = Llama3LOTUSModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )

        self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("LOTUS embeddings are handled by TEE")

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the trusted export and apply standard TP sharding."""
        from trusted_export import check_deployment
        check_deployment(self.config, get_remote_tee())
        # Standard vLLM loaders shard the already transformed global tensors.
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            # Skip weights that belong to TEE
            if "rotary_emb.inv_freq" in name:
                continue
            if "embed_tokens" in name or "lm_head" in name:
                continue
            if "input_layernorm" in name or "post_attention_layernorm" in name:
                continue
            if "model.norm." in name:
                continue
            # LLaMA3 has no q_norm/k_norm, but skip if present in checkpoint
            if "q_norm" in name or "k_norm" in name:
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict.get(name)
                if param is None:
                    continue
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader:
                    weight_loader(param, loaded_weight, shard_id)
                else:
                    param.data.copy_(loaded_weight)
                break
            else:
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict.get(name)
                if param is None:
                    continue
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader:
                    weight_loader(param, loaded_weight)
                else:
                    param.data.copy_(loaded_weight)
            loaded_params.add(name)

        return loaded_params


def register_lotus_model():
    """Register Llama3LOTUSForCausalLM with vLLM's ModelRegistry."""
    get_remote_tee()

    # Phase 3.5a R1 fix: hook execute_model so model.forward sees the real req_id.
    from lotus_req_context import install_vllm_req_id_hook
    install_vllm_req_id_hook()

    from vllm.model_executor.models import ModelRegistry
    ModelRegistry.register_model(
        "Llama3LOTUSForCausalLM", Llama3LOTUSForCausalLM
    )
