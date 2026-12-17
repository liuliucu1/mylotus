"""
LOTUS Qwen3 for vLLM with Remote TEE + Pipeline Parallelism.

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
    - a1/a2 persist across decode → cached K scaling is consistent
    - RoPE uses correct (unpermuted) positions

Usage:
    python run_vllm_lotus.py \\
        --model_path /path/to/Qwen3 \\
        --tee_host <tee_ip> --tee_port 50051 \\
        --pp_devices cuda:0,cuda:1
"""

import gc
import logging
import os
import sys
import time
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
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size, get_tp_group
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
# Global state: RemoteTEE connection + per-request encrypted gamma
# ---------------------------------------------------------------------------
_REMOTE_TEE: Optional[RemoteTEE] = None
_ENCRYPTED_QK_GAMMA: Optional[tuple] = None  # set per-request by init_request
# vLLM profile_run executes PP ranks without TEE state sync; skip TEE RPC then.
_LOTUS_BYPASS_TEE: bool = False

# TP split mode for o_proj / down_proj. Default "row_parallel" matches the
# stock LOTUS path (RowParallelLinear + all-reduce + rank-0 RPC). Setting
# LOTUS_TP_MODE=columnstream swaps in ColumnSliceLinear (reduce-scatter →
# per-rank column slice) and routes the TEE RPC through the v5 streaming
# protocol — every rank submits its [num_tokens, d/tp] slice to Master,
# which streams sum_sq accumulation and fans normalized slices back.
# See docs/COLUMN_STREAMING_DESIGN.md.
_LOTUS_TP_MODE: str = os.environ.get("LOTUS_TP_MODE", "row_parallel").lower()
logger.info(
    f"[DIAG-CS] qwen3_lotus_vllm module imported pid={os.getpid()} "
    f"LOTUS_TP_MODE={_LOTUS_TP_MODE!r} (env raw={os.environ.get('LOTUS_TP_MODE')!r})"
)


def _output_proj_cls():
    """RowParallelLinear-compatible class used by o_proj / down_proj.

    Returns ColumnSliceLinear when LOTUS_TP_MODE=columnstream, else stock
    RowParallelLinear. Importing ColumnSliceLinear lazily so the column-stream
    code path stays inert when the env var is unset.
    """
    if _LOTUS_TP_MODE == "columnstream":
        from column_slice_linear import ColumnSliceLinear
        logger.info(f"[DIAG-CS] _output_proj_cls pid={os.getpid()} → ColumnSliceLinear")
        return ColumnSliceLinear
    logger.info(f"[DIAG-CS] _output_proj_cls pid={os.getpid()} → RowParallelLinear (mode={_LOTUS_TP_MODE!r})")
    return RowParallelLinear


def _columnstream_enabled() -> bool:
    return _LOTUS_TP_MODE == "columnstream"


def set_lotus_bypass_tee(enabled: bool) -> None:
    global _LOTUS_BYPASS_TEE
    _LOTUS_BYPASS_TEE = enabled


def _lotus_bypass_tee() -> bool:
    from lotus_req_context import in_warmup
    return _LOTUS_BYPASS_TEE or in_warmup()


def _pp_fetch_encrypted_qk_gamma(tee: RemoteTEE, device):
    """PP stage > 0: init_request runs only on PP rank 0; pull gamma from Master."""
    from vllm.distributed import get_pp_group
    if get_pp_group().is_first_rank:
        return None
    from lotus_tp_boundary import tee_fetch_encrypted_qk_gamma_rank0
    return tee_fetch_encrypted_qk_gamma_rank0(tee.get_encrypted_qk_gamma, device)


def _pp_placeholder_residual(hidden_states: torch.Tensor) -> torch.Tensor:
    """vLLM PP buffers need [num_tokens, hidden_size]; real residual lives in TEE."""
    return torch.zeros_like(hidden_states)


def set_remote_tee(tee: RemoteTEE):
    global _REMOTE_TEE
    _REMOTE_TEE = tee


def _auto_init_from_env():
    """Auto-initialize TEE connection from environment variables.

    Called when _REMOTE_TEE is None but LOTUS_TEE_HOST is set (server mode:
    vLLM spawns a subprocess, so the parent's set_remote_tee() is lost).
    """
    global _REMOTE_TEE
    host = os.environ.get("LOTUS_TEE_HOST")
    port = os.environ.get("LOTUS_TEE_PORT", "50051")
    if not host:
        return
    # Resolve slave_device from vLLM's TP rank if NCCL is already initialized
    # (which it is by the time the model __init__ triggers the first
    # get_remote_tee → _auto_init_from_env). This anchors the ShmRpcClient's
    # down_ring to the SAME physical GPU that vLLM puts the per-worker model
    # on, so submit_columnstream returns tensors already on the model's
    # device and the AG-side .to(gpu_device) fallback becomes a no-op.
    # Without this, TP1's down_ring lives on cuda:0 (= phys1) while the
    # model lives on cuda:1 (= phys2), and every tee_call pays the cost of
    # a cross-device copy (~50 μs × 28 layers × 2 RPC × tokens) — observed
    # as the ~150 ms TPOT gap vs row mode in the 2026-06-24 matrix run.
    slave_device = None
    # vLLM 0.19.1 init order (observed via DIAG logs):
    #   1. torch.distributed init (rank known here)
    #   2. _auto_init_from_env triggers (during registration)
    #   3. initialize_model_parallel — TP/PP subgroups created
    #   4. model.forward
    # So `get_tensor_model_parallel_rank()` is NOT yet usable at #2, but
    # `torch.distributed.get_rank()` IS (the default group is up). For
    # TP=N,PP=1 the world rank == TP rank, so this gives the right
    # cuda index. For PP > 1 the world rank includes PP offset; we keep
    # the TP-group attempt as the preferred path for that case (will
    # succeed once moved later or already initialized in re-entries).
    try:
        from vllm.distributed import get_tensor_model_parallel_rank
        rank = get_tensor_model_parallel_rank()
        if torch.cuda.is_available():
            slave_device = torch.device(f"cuda:{int(rank)}")
            logger.info(f"Resolved slave_device from vLLM TP rank: {slave_device}")
    except Exception:
        pass
    if slave_device is None:
        try:
            import torch.distributed as dist
            if dist.is_initialized() and torch.cuda.is_available():
                rank = dist.get_rank()
                world_size = dist.get_world_size()
                # Map world rank → local cuda index. With vLLM multiproc on a
                # single node, world rank == local rank, and the per-worker
                # model sits on cuda:local_rank.
                slave_device = torch.device(f"cuda:{int(rank)}")
                logger.info(
                    f"Resolved slave_device from torch.distributed rank "
                    f"{rank}/{world_size}: {slave_device}"
                )
        except Exception as exc:
            logger.info(
                f"Could not resolve slave_device: {type(exc).__name__}: {exc} "
                "— falling back to current_device()"
            )
    logger.info(
        f"Auto-connecting to TEE from env: {host}:{port}, slave_device={slave_device}"
    )
    tee = RemoteTEE(host, int(port), slave_device=slave_device)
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
# QK-norm with encrypted gamma (replaces vLLM's standard RMSNorm q_norm/k_norm)
# ---------------------------------------------------------------------------

def _head_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-head RMSNorm with encrypted gamma scaling.

    Args:
        x: [num_tokens, num_heads * head_dim]  (flat)
        gamma: [num_heads, head_dim] or [head_dim]  (encrypted: γ_q * a1 or γ_k * a2)
    """
    # Reshape to per-head
    head_dim = gamma.shape[-1]
    num_heads = x.shape[-1] // head_dim
    x_heads = x.view(*x.shape[:-1], num_heads, head_dim)

    # RMSNorm per head
    variance = x_heads.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x_normed = x_heads * torch.rsqrt(variance + eps)

    # Apply encrypted gamma
    if gamma.dim() == 1:
        g = gamma.view(1, 1, head_dim)
    elif gamma.dim() == 2:
        # [num_kv_heads, head_dim] → expand to num_heads if GQA
        n_rep = num_heads // gamma.shape[0]
        if n_rep > 1:
            g = gamma.unsqueeze(1).expand(-1, n_rep, -1).reshape(-1, head_dim)
        else:
            g = gamma
        g = g.unsqueeze(0)  # [1, num_heads, head_dim]
    else:
        g = gamma

    result = (g.to(x_normed.dtype) * x_normed).view(*x.shape[:-1], -1)
    return result.to(x.dtype)


# ---------------------------------------------------------------------------
# LOTUS Attention: vLLM PagedAttention + pre-permuted weights + encrypted QK-norm
# ---------------------------------------------------------------------------

class Qwen3LOTUSAttention(nn.Module):
    """
    Qwen3 attention with LOTUS security + vLLM PagedAttention.

    Input:  h_norm·P₁  (from TEE RMSNorm, P₁ feature-permuted, correct positions)
    Output: attn_out·P₁ (same P₁ space, for TEE to undo)

    GPU-side operations:
        1. QKV projection (weights pre-permuted by P₁, Pₕ, etc.)
        2. QK-norm with encrypted gamma (γ_q*a1, γ_k*a2)
        3. RoPE (standard, correct positions)
        4. PagedAttention (vLLM KV cache)
        5. O projection (weights pre-permuted)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float = 1e-6,
        max_position: int = 131072,
        rope_theta: float = 1000000,
        rope_scaling: Optional[dict] = None,
        rope_parameters: Optional[dict] = None,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        attention_bias: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        self.total_num_kv_heads = num_kv_heads
        from lotus_tp_boundary import local_heads
        self.num_heads, self.num_kv_heads = local_heads(num_heads, num_kv_heads, tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = head_dim ** -0.5
        self.rms_norm_eps = rms_norm_eps
        self.layer_index = extract_layer_index(prefix)

        # QKV + O projections (weights transformed before loading)
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = _output_proj_cls()(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # RoPE (standard, positions are correct in attention phase)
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

        # vLLM PagedAttention (per-TP-rank head counts)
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
        """
        Args:
            positions: [num_tokens]  (absolute positions, NOT permuted)
            hidden_states: [num_tokens, hidden_size]  (h_norm·P₁ from TEE)
        """
        # QKV projection (pre-permuted weights)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # QK-norm with encrypted gamma (replaces standard q_norm/k_norm)
        if not _lotus_bypass_tee():
            from lotus_req_context import get_current_req_id, slices
            parts = slices(get_current_req_id(), q.shape[0])
            if not _ENCRYPTED_QK_GAMMA or len(parts) != len(_ENCRYPTED_QK_GAMMA):
                raise RuntimeError("missing per-request encrypted QK scales")
            qs, ks = [], []
            for (_, span), table in zip(parts, _ENCRYPTED_QK_GAMMA):
                scales = table[self.layer_index]
                qs.append(_head_rmsnorm(q[span], scales["gamma_q"].to(q), self.rms_norm_eps))
                ks.append(_head_rmsnorm(k[span], scales["gamma_k"].to(k), self.rms_norm_eps))
            q, k = torch.cat(qs), torch.cat(ks)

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

class Qwen3LOTUSMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = _output_proj_cls()(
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

class Qwen3LOTUSDecoderLayer(nn.Module):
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

        rope_theta = getattr(config, "rope_theta", 1000000)
        rope_scaling = getattr(config, "rope_scaling", None)
        rope_parameters = getattr(config, "rope_parameters", None)
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )

        self.self_attn = Qwen3LOTUSAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=config.rms_norm_eps,
            max_position=config.max_position_embeddings,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            rope_parameters=rope_parameters,
            cache_config=cache_config,
            quant_config=quant_config,
            attention_bias=getattr(config, "attention_bias", False),
            prefix=f"{prefix}.self_attn",
        )

        self.mlp = Qwen3LOTUSMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

        # NOTE: input_layernorm and post_attention_layernorm weights are NOT loaded.
        # RMSNorm is done by Remote TEE which holds the secret γ weights.

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            hidden_states: for first layer in first stage: h_enc from init_request
                           for other layers: mlp_output from previous layer
            residual: always None (residual managed by TEE in V4 mode)

        Returns:
            (mlp_output, None)
        """
        gpu_device = hidden_states.device

        if _lotus_bypass_tee():
            # In columnstream mode the o_proj / down_proj are ColumnSliceLinear
            # (reduce-scatter output per-rank d/tp), so attn_output / mlp_output
            # come back as per-rank slices. The non-bypass path's TEE helpers
            # all-gather these back to full; here we must do it manually before
            # feeding gate_up_proj (and downstream) which expects FULL input.
            cs = _columnstream_enabled()
            attn_output = self.self_attn(positions=positions, hidden_states=hidden_states)
            _tp_sz = get_tensor_model_parallel_world_size()
            if cs and _tp_sz > 1 and attn_output.shape[-1] == self.hidden_size // _tp_sz:
                _gathered = [torch.empty_like(attn_output) for _ in range(_tp_sz)]
                torch.distributed.all_gather(_gathered, attn_output.contiguous(), group=get_tp_group().device_group)
                attn_output = torch.cat(_gathered, dim=-1)
            mlp_output = self.mlp(attn_output)
            if cs and _tp_sz > 1 and mlp_output.shape[-1] == self.hidden_size // _tp_sz:
                _gathered = [torch.empty_like(mlp_output) for _ in range(_tp_sz)]
                torch.distributed.all_gather(_gathered, mlp_output.contiguous(), group=get_tp_group().device_group)
                mlp_output = torch.cat(_gathered, dim=-1)
            return mlp_output, torch.empty(0, device=gpu_device)

        tee = get_remote_tee()

        from lotus_req_context import get_current_req_id
        _rid = get_current_req_id()
        if not _columnstream_enabled():
            return run_masked_decoder(self, tee, positions, hidden_states, _rid)

        # The independent V5 column-stream protocol operates on per-rank slices.
        # vLLM uses flat [num_tokens, d] tensors; TEE expects [B, N, d].
        # For single-request: num_tokens = N, B = 1.
        need_unsqueeze = hidden_states.dim() == 2
        if need_unsqueeze:
            hidden_states_3d = hidden_states.unsqueeze(0)  # [1, N, d_full or d/tp]
        else:
            hidden_states_3d = hidden_states

        # --- TEE: input RMSNorm (undo OTP/Πs, add residual, norm, re-encrypt P₁) ---
        # residual=None → first layer after init_request → rmsnorm_attn_v4
        # residual=sentinel (empty tensor) → subsequent layer → tee_add_residual_and_rmsnorm_v4
        # Under TP>1, only rank 0 calls TEE; result is broadcast to TP group.
        # Output of fused RMSNorm/MLP ops preserves input shape and dtype, so
        # we can skip the per-call metadata broadcast in the TP fast path.
        is_first_after_init = residual is None
        # Hint shape is ALWAYS the full [B, N, d_full] — this is what
        # downstream (qkv_proj / gate_up_proj) consume. In columnstream mode
        # the layer's `hidden_states_3d` may be a per-rank [B, N, d/tp]
        # slice (for layers > 1, since the previous layer's down_proj /
        # ColumnSliceLinear emits per-rank slices); the helper reconstructs
        # full via all-gather.
        tp_size = get_tensor_model_parallel_world_size()
        full_d = self.hidden_size
        _hint_shape_full = (hidden_states_3d.shape[0], hidden_states_3d.shape[1], full_d)
        _hint_dtype = hidden_states_3d.dtype

        from lotus_tp_boundary import tee_call_columnstream_tensor
        # Layer 1's input is the FULL h_enc from init_request; layers > 1
        # receive a per-rank slice from the previous mlp_output (down_proj
        # ColumnSliceLinear → reduce-scatter). The helper handles both.
        cs_input_is_sliced = (
            tp_size > 1
            and hidden_states_3d.shape[-1] == full_d // tp_size
        )
        if is_first_after_init:
            h_norm_3d = tee_call_columnstream_tensor(
                tee.rmsnorm_attn_v4, hidden_states_3d, self.layer_index,
                gpu_device=gpu_device,
                shape_hint=_hint_shape_full,
                dtype_hint=_hint_dtype,
                input_is_sliced=cs_input_is_sliced,
                req_id=_rid,
            )
        else:
            h_norm_3d = tee_call_columnstream_tensor(
                tee.tee_add_residual_and_rmsnorm_v4, hidden_states_3d,
                self.layer_index,
                gpu_device=gpu_device,
                shape_hint=_hint_shape_full,
                dtype_hint=_hint_dtype,
                input_is_sliced=cs_input_is_sliced,
                req_id=_rid,
            )
        # Back to vLLM flat format [num_tokens, d_full]
        # (TP>1 path already returns GPU tensor on gpu_device; .to() is a no-op)
        h_norm = h_norm_3d.squeeze(0).to(gpu_device) if need_unsqueeze else h_norm_3d.to(gpu_device)
        import sys as _sys
        print(f"[DIAG-DEC] pid={os.getpid()} layer={self.layer_index} h_norm.shape={tuple(h_norm.shape)} → calling self_attn", flush=True, file=_sys.stderr)

        # --- GPU: Attention (vLLM PagedAttention) ---
        # In columnstream mode the attn output (post-o_proj ColumnSliceLinear)
        # is per-rank [num_tokens, d/tp]; in row mode it is full after AR.
        attn_output = self.self_attn(positions=positions, hidden_states=h_norm)
        print(f"[DIAG-DEC] pid={os.getpid()} layer={self.layer_index} self_attn returned attn_output.shape={tuple(attn_output.shape)}", flush=True, file=_sys.stderr)

        # --- TEE: post-attention norm (residual + Πs for MLP, stays in TEE) ---
        attn_3d = attn_output.unsqueeze(0) if need_unsqueeze else attn_output
        from lotus_tp_boundary import tee_call_columnstream_tensor
        # attn_3d is per-rank (TP>1) or full (TP=1) — `input_is_sliced`
        # picks the right branch in the helper.
        cs_mlp_sliced = (
            tp_size > 1 and attn_3d.shape[-1] == full_d // tp_size
        )
        h_mlp_3d = tee_call_columnstream_tensor(
            tee.tee_mlp_v4_fused, attn_3d, self.layer_index,
            gpu_device=gpu_device,
            shape_hint=(attn_3d.shape[0], attn_3d.shape[1], full_d),
            dtype_hint=attn_3d.dtype,
            input_is_sliced=cs_mlp_sliced,
            req_id=_rid,
        )
        h_mlp = h_mlp_3d.squeeze(0).to(gpu_device) if need_unsqueeze else h_mlp_3d.to(gpu_device)

        # --- GPU: MLP ---
        # In columnstream mode mlp_output is per-rank [num_tokens, d/tp]
        # (down_proj is ColumnSliceLinear); the next decoder layer's helper
        # detects this and skips the slice step (input_is_sliced=True).
        mlp_output = self.mlp(h_mlp)

        # Return (mlp_output, sentinel) — sentinel tells next layer to use
        # tee_add_residual_and_rmsnorm_v4 instead of rmsnorm_attn_v4
        _sentinel = torch.empty(0, device=gpu_device)
        return mlp_output, _sentinel


# ---------------------------------------------------------------------------
# Model backbone with PP support
# ---------------------------------------------------------------------------

class Qwen3LOTUSModel(nn.Module):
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

        # Layer 0 + embedding are in TEE, so no embed_tokens on any rank.
        # But vLLM weight loading may reference it, so keep PPMissingLayer.
        self.embed_tokens = PPMissingLayer()

        # Distribute layers 0..N-1 across PP ranks.
        # Layer 0 is PPMissingLayer (in TEE).
        # Layers 1..N-1 are Qwen3LOTUSDecoderLayer.
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: self._make_layer(config, cache_config, quant_config, prefix),
            prefix=f"{prefix}.layers",
        )

        # Final norm is in TEE (done by finalize), so PPMissingLayer on all ranks
        self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    @staticmethod
    def _make_layer(config, cache_config, quant_config, prefix):
        layer_idx = extract_layer_index(prefix)
        if layer_idx == 0:
            # Layer 0 runs entirely in TEE
            return PPMissingLayer()
        return Qwen3LOTUSDecoderLayer(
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
        global _ENCRYPTED_QK_GAMMA

        # --- Phase 3.5a: stamp req_id on every Master RPC --------------
        # Best-effort extract from vLLM forward context; falls back to 0
        # (singleton mode) if vLLM doesn't expose request_ids or if multiple
        # seqs are batched in this forward (row-mixed batching is Phase 3.5b).
        from lotus_req_context import try_extract_vllm_req_id, set_current_req_id
        _req_id_u64 = try_extract_vllm_req_id()
        # set_current_req_id is a contextmanager; bind it to forward scope
        _req_ctx = set_current_req_id(_req_id_u64)
        _req_ctx.__enter__()
        try:
            return self._forward_impl(input_ids, positions, intermediate_tensors, inputs_embeds, _req_id_u64)
        except BaseException:
            # R5: forward aborted before finalize → Master's per-req state
            # (KV cache, β, Πs, encrypted γ) is orphaned. Fire a best-effort
            # clear so it doesn't sit in _req_states until the TTL sweeper
            # catches it. Re-raise unchanged.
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
        global _ENCRYPTED_QK_GAMMA

        if _lotus_bypass_tee():
            if get_pp_group().is_first_rank:
                hidden_states = torch.zeros(
                    positions.shape[0],
                    self.config.hidden_size,
                    dtype=self.worker_dtype,
                    device=positions.device,
                )
                residual = None
            else:
                assert intermediate_tensors is not None
                hidden_states = intermediate_tensors["hidden_states"]
                residual = torch.empty(0, device=hidden_states.device)

            for layer in islice(self.layers, self.start_layer, self.end_layer):
                if isinstance(layer, PPMissingLayer):
                    continue
                hidden_states, residual = layer(positions, hidden_states, residual)

            if not get_pp_group().is_last_rank:
                return IntermediateTensors({
                    "hidden_states": hidden_states,
                    "residual": _pp_placeholder_residual(hidden_states),
                })

            return torch.zeros(
                positions.shape[0],
                self.config.vocab_size,
                dtype=torch.float32,
                device=positions.device,
            )

        tee = get_remote_tee()

        if get_pp_group().is_first_rank:
            # --- TEE: init_request (embedding + layer 0 + encrypt) ---
            # vLLM passes flat input_ids [num_tokens]; TEE expects [B, N]
            input_ids_2d = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
            N = input_ids_2d.shape[1]

            # Build position_ids and cache_position for TEE's layer 0
            # positions from vLLM is [num_tokens] with absolute positions
            pos_2d = positions.unsqueeze(0) if positions.dim() == 1 else positions
            cache_pos = positions if positions.dim() == 1 else positions.squeeze(0)

            # Under TP>1, only PP-first ∧ TP-rank-0 calls Master; result
            # (h_enc, encrypted_qk_gamma) is broadcast to the TP group.
            from lotus_tp_boundary import tee_init_request_rank0
            h_enc, encrypted_qk_gamma = tee_init_request_rank0(
                tee.init_request,
                token_ids=input_ids_2d,
                position_ids=pos_2d,
                cache_position=cache_pos,
                gpu_device=positions.device,
                has_qk_gamma=True,
                req_id=req_id,
            )
            _ENCRYPTED_QK_GAMMA = encrypted_qk_gamma
            # h_enc already on positions.device under TP>1; .to() is no-op
            hidden_states = h_enc.squeeze(0).to(positions.device, dtype=self.worker_dtype)  # [N, d]
            residual = None  # sentinel: first layer uses rmsnorm_attn_v4
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            # PP placeholder residual is zeros; LOTUS sentinel triggers
            # tee_add_residual_and_rmsnorm_v4 on the first layer of this stage.
            residual = torch.empty(0, device=hidden_states.device)
            # init_request (and encrypted_qk_gamma) only runs on PP rank 0.
            _ENCRYPTED_QK_GAMMA = _pp_fetch_encrypted_qk_gamma(tee, positions.device)

        # Process layers in [start_layer, end_layer)
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            if isinstance(layer, PPMissingLayer):
                continue  # skip layer 0 placeholder
            hidden_states, residual = layer(positions, hidden_states, residual)

        # Columnstream: the last decoder layer returned a per-rank [num_tokens,
        # d/tp] slice (the down_proj ColumnSliceLinear emitted it). Both PP
        # boundary serialization and finalize() expect FULL [num_tokens, d_full],
        # so gather here. In row mode this is a no-op (hidden_states is already
        # full). For TP=1 the shape check fails fast → no AG.
        tp_size = get_tensor_model_parallel_world_size()
        if (
            _columnstream_enabled()
            and tp_size > 1
            and hidden_states.shape[-1] == self.config.hidden_size // tp_size
        ):
            _gathered = [torch.empty_like(hidden_states) for _ in range(tp_size)]
            torch.distributed.all_gather(
                _gathered, hidden_states.contiguous(),
                group=get_tp_group().device_group,
            )
            hidden_states = torch.cat(_gathered, dim=-1)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({
                "hidden_states": hidden_states,
                "residual": _pp_placeholder_residual(hidden_states),
            })

        # --- TEE: finalize (undo Πs, undo P₁, final norm, LM head) ---
        # Reshape back to [B, N, d] for TEE
        # Under TP>1: only TP rank 0 calls Master; logits broadcast to TP group.
        from lotus_tp_boundary import tee_finalize_rank0
        logits = tee_finalize_rank0(
            tee.finalize, hidden_states.unsqueeze(0),
            gpu_device=positions.device,
            req_id=req_id,
        )
        hidden_states = logits.squeeze(0).to(positions.device)  # [N, vocab]

        return hidden_states


# ---------------------------------------------------------------------------
# Top-level CausalLM — register with vLLM ModelRegistry
# ---------------------------------------------------------------------------

class Qwen3LOTUSForCausalLM(nn.Module, SupportsPP):
    """
    LOTUS-protected Qwen3 for vLLM serving with Remote TEE.

    Before creating the vLLM engine, call:
        from qwen3_lotus_vllm import set_remote_tee
        set_remote_tee(RemoteTEE(host, port))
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

        self.model = Qwen3LOTUSModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )

        # LM head is in TEE. On last rank we still need logits_processor,
        # but the actual projection is done by TEE's finalize().
        self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Embedding is done by TEE in init_request; this stub satisfies
        # vLLM's VllmModel protocol check. Should not be called directly.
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
        # hidden_states is already logits from TEE finalize()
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
                continue  # embedding and LM head are in TEE
            if "input_layernorm" in name or "post_attention_layernorm" in name:
                continue  # RMSNorm weights are secret in TEE
            if "q_norm" in name or "k_norm" in name:
                continue  # QK-norm weights → encrypted gamma from TEE
            if "model.norm." in name:
                continue  # final norm in TEE

            # Handle stacked parameters (qkv_proj, gate_up_proj)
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
    """Register Qwen3LOTUSForCausalLM with vLLM's ModelRegistry.

    Also ensures TEE connection is established (from env vars if needed),
    to verify the deployment identifier when loading the worker checkpoint.
    """
    # Ensure TEE is connected (handles subprocess case in server mode)
    get_remote_tee()

    # Phase 3.5a R1 fix: hook execute_model so model.forward sees the real req_id.
    from lotus_req_context import install_vllm_req_id_hook
    install_vllm_req_id_hook()

    from vllm.model_executor.models import ModelRegistry
    ModelRegistry.register_model(
        "Qwen3LOTUSForCausalLM", Qwen3LOTUSForCausalLM
    )
