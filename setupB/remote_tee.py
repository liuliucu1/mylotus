"""
Remote TEE proxy - drop-in replacement for TEESecureInferenceV3.

Forwards all TEE method calls to a remote TEE server over TCP.
Tensors arrive on CPU; the existing decoder layer code handles .to(gpu_device).
Collects per-call metrics for dashboard visualization.
"""

import json
import logging
import os
import time
from collections import defaultdict
from typing import Optional

import torch

from shm_transport import make_rpc_client

logger = logging.getLogger(__name__)


class RemoteTEE:
    """
    Proxy for TEESecureInferenceV3 that forwards calls to a remote TEE server.
    Collects structured metrics for every RPC call.
    """

    def __init__(self, host: str, port: int,
                 slave_device: Optional[torch.device] = None):
        self.client = make_rpc_client(host, port, slave_device=slave_device)
        self.client.connect()
        # Zero-copy detection: when the transport is shm (cuda IPC), input
        # tensors can be passed as GPU tensors — ShmRpcClient peer-copies them
        # directly into the up_ring slot. The default .cpu() round trip is a
        # TCP-era artifact: it serializes for pickle then ShmRpcClient
        # immediately .to(slave_device) it back to the GPU. Measured at ~7 ms
        # extra per RPC × 84 RPC/tok × 20 tok = ~12 s of the shm wall gap.
        from shm_transport import ShmRpcClient
        self._is_zero_copy = isinstance(self.client, ShmRpcClient)
        meta = self.client.call("get_metadata")
        self.deployment_id = meta.get("deployment_id")
        self._model_dtype_str = meta["model_dtype"]
        self._tee_device = meta["tee_device"]
        self._num_layers = meta["num_layers"]
        self._hidden_size = meta["hidden_size"]
        self._model_type = meta.get("model_type", "qwen3")
        logger.info(
            f"Connected to TEE server ({self._model_type}): {self._num_layers} layers, "
            f"d={self._hidden_size}, dtype={self._model_dtype_str}"
        )
        # Metrics accumulator: reset per generate() call
        self._metrics: list[dict] = []
        self._collecting = False
        self._profile_enabled = os.environ.get("LOTUS_PROFILE", "").lower() in (
            "1", "true", "yes",
        )
        self._diag_enabled = os.environ.get("LOTUS_DIAG", "").lower() in (
            "1", "true", "yes",
        )

    def start_metrics(self):
        self._metrics = []
        self._collecting = True

    def stop_metrics(self) -> list[dict]:
        self._collecting = False
        return self._metrics

    def _record(self, method: str, layer_idx: int, dt_ms: float, tensor_shape: tuple, payload_kb: float = 0):
        if self._collecting or self._profile_enabled:
            self._metrics.append({
                "method": method,
                "layer_idx": layer_idx,
                "comm_ms": round(dt_ms, 2),
                "tensor_shape": list(tensor_shape),
                "payload_kb": round(payload_kb, 1),
            })

    def _summarize_metrics(self) -> dict:
        by_method: dict = defaultdict(lambda: {"count": 0, "ms_total": 0.0})
        for row in self._metrics:
            m = row["method"]
            by_method[m]["count"] += 1
            by_method[m]["ms_total"] += row["comm_ms"]
        summary = {}
        for m, v in sorted(by_method.items()):
            summary[m] = {
                "count": v["count"],
                "ms_total": round(v["ms_total"], 2),
                "ms_mean": round(v["ms_total"] / v["count"], 3),
            }
        return {
            "rpc_calls": len(self._metrics),
            "ms_total": round(sum(r["comm_ms"] for r in self._metrics), 2),
            "by_method": summary,
        }

    def _maybe_flush_profile(self, phase: str) -> None:
        if not self._profile_enabled or not self._metrics:
            return
        payload = {"phase": phase, **self._summarize_metrics()}
        logger.info("LOTUS_PROFILE_JSON %s", json.dumps(payload, separators=(",", ":")))
        self._metrics = []

    @property
    def tee_device(self) -> str:
        return "cpu"

    @property
    def model_dtype(self) -> Optional[torch.dtype]:
        dtype_map = {
            "torch.float32": torch.float32,
            "torch.float16": torch.float16,
            "torch.bfloat16": torch.bfloat16,
            "None": None,
        }
        return dtype_map.get(self._model_dtype_str)

    def init_request(
        self, token_ids, attention_mask=None, position_ids=None,
        past_key_values=None, cache_position=None,
        sigma: float = 1.0, qk_scale_range: float = 2.0,
        req_id: int = 0,
        init_rng_seed: Optional[int] = None,
        **kwargs,
    ) -> tuple:
        if self._diag_enabled:
            return self._init_request_diag(
                token_ids, attention_mask, position_ids, cache_position,
                sigma, qk_scale_range, req_id, init_rng_seed,
            )
        t0 = time.perf_counter()
        token_ids_cpu = token_ids.cpu()
        am_cpu = attention_mask.cpu() if attention_mask is not None else None
        pid_cpu = position_ids.cpu() if position_ids is not None else None
        cp_cpu = cache_position.cpu() if cache_position is not None else None
        result = self.client.call(
            "init_request",
            token_ids_cpu, am_cpu, pid_cpu, cp_cpu, sigma, qk_scale_range,
            req_id=int(req_id),
            init_rng_seed=init_rng_seed,
        )
        h_enc, encrypted_qk_gamma = result
        dt = 1000 * (time.perf_counter() - t0)
        self._record("init_request", 0, dt, tuple(token_ids.shape))
        logger.info(f"init_request(req={req_id}): {dt:.1f}ms")
        return h_enc, encrypted_qk_gamma

    def _init_request_diag(
        self, token_ids, attention_mask, position_ids, cache_position,
        sigma, qk_scale_range, req_id,
        init_rng_seed: Optional[int] = None,
    ) -> tuple:
        # Per-input breakdown of the cpu_prep segment. We tag each input's
        # source device so a 0us .cpu() on an already-CPU tensor is
        # distinguishable from a true D2H copy.
        def _dev(t):
            return "none" if t is None else str(t.device)

        def _step(t):
            if t is None:
                return None, 0.0
            s = time.perf_counter()
            out = t.cpu()
            return out, (time.perf_counter() - s) * 1e6

        t0 = time.perf_counter()
        tok_dev = _dev(token_ids)
        am_dev = _dev(attention_mask)
        pid_dev = _dev(position_ids)
        cp_dev = _dev(cache_position)

        token_ids_cpu, tok_us = _step(token_ids)
        am_cpu, am_us = _step(attention_mask)
        pid_cpu, pid_us = _step(position_ids)
        cp_cpu, cp_us = _step(cache_position)
        cpu_prep_us = (time.perf_counter() - t0) * 1e6
        other_us = cpu_prep_us - (tok_us + am_us + pid_us + cp_us)

        t_rpc = time.perf_counter()
        result = self.client.call(
            "init_request",
            token_ids_cpu, am_cpu, pid_cpu, cp_cpu, sigma, qk_scale_range,
            req_id=int(req_id),
            init_rng_seed=init_rng_seed,
        )
        rpc_us = (time.perf_counter() - t_rpc) * 1e6
        h_enc, encrypted_qk_gamma = result
        total_us = (time.perf_counter() - t0) * 1e6

        self._record("init_request", 0, total_us / 1000.0, tuple(token_ids.shape))
        logger.info(
            "init_request_slave_diag req=%d shape=%s "
            "tok_dev=%s am_dev=%s pid_dev=%s cp_dev=%s "
            "tok_cpu_us=%.1f am_cpu_us=%.1f pid_cpu_us=%.1f cp_cpu_us=%.1f "
            "other_prep_us=%.1f cpu_prep_us=%.1f rpc_us=%.1f total_us=%.1f",
            req_id, tuple(token_ids.shape),
            tok_dev, am_dev, pid_dev, cp_dev,
            tok_us, am_us, pid_us, cp_us,
            other_us, cpu_prep_us, rpc_us, total_us,
        )
        return h_enc, encrypted_qk_gamma

    @torch.no_grad()
    def attention_pair(self, hidden_states, layer_idx, req_id=0):
        start = time.perf_counter()
        inp = hidden_states if self._is_zero_copy else hidden_states.cpu()
        pair = self.client.call("attention_pair", inp, layer_idx, req_id=int(req_id))
        self._record("rmsnorm_attn_v4", layer_idx, 1000 * (time.perf_counter() - start),
                     tuple(inp.shape))
        return pair

    @torch.no_grad()
    def tee_mlp_masked(self, masked_sum, layer_idx, req_id=0):
        start = time.perf_counter()
        inp = masked_sum if self._is_zero_copy else masked_sum.cpu()
        result = self.client.call("tee_mlp_masked", inp, layer_idx, req_id=int(req_id))
        self._record("tee_mlp_v4_fused", layer_idx, 1000 * (time.perf_counter() - start),
                     tuple(inp.shape))
        return result

    @torch.no_grad()
    def rmsnorm_attn(self, h_enc: torch.Tensor, layer_idx: int, req_id: int = 0) -> tuple:
        t0 = time.perf_counter()
        h_cpu = h_enc.cpu()
        result = self.client.call("rmsnorm_attn", h_cpu, layer_idx, req_id=int(req_id))
        dt = 1000 * (time.perf_counter() - t0)
        self._record("rmsnorm_attn", layer_idx, dt, tuple(h_enc.shape))
        return result

    @torch.no_grad()
    def rmsnorm_attn_v4(self, h_enc: torch.Tensor, layer_idx: int, req_id: int = 0) -> torch.Tensor:
        t0 = time.perf_counter()
        inp = h_enc if self._is_zero_copy else h_enc.cpu()
        result = self.client.call("rmsnorm_attn_v4", inp, layer_idx, req_id=int(req_id))
        dt = 1000 * (time.perf_counter() - t0)
        self._record("rmsnorm_attn_v4", layer_idx, dt, tuple(h_enc.shape))
        return result

    @torch.no_grad()
    def tee_mlp_input(self, h_enc_attn: torch.Tensor, layer_idx: int, req_id: int = 0, *, phase=None):
        t0 = time.perf_counter()
        h_cpu = h_enc_attn.cpu()
        options = {} if phase is None else {"phase": phase}
        result = self.client.call("tee_mlp_input", h_cpu, layer_idx, req_id=int(req_id), **options)
        dt = 1000 * (time.perf_counter() - t0)
        self._record("tee_mlp_input", layer_idx, dt, tuple(h_enc_attn.shape))
        return result

    @torch.no_grad()
    def tee_mlp_with_residual(self, attn_out: torch.Tensor, layer_idx: int, req_id: int = 0) -> tuple:
        t0 = time.perf_counter()
        h_cpu = attn_out.cpu()
        result = self.client.call("tee_mlp_with_residual", h_cpu, layer_idx, req_id=int(req_id))
        dt = 1000 * (time.perf_counter() - t0)
        self._record("tee_mlp_with_residual", layer_idx, dt, tuple(attn_out.shape))
        return result

    @torch.no_grad()
    def tee_mlp_v4_fused(self, attn_out: torch.Tensor, layer_idx: int, req_id: int = 0) -> torch.Tensor:
        t0 = time.perf_counter()
        inp = attn_out if self._is_zero_copy else attn_out.cpu()
        result = self.client.call("tee_mlp_v4_fused", inp, layer_idx, req_id=int(req_id))
        dt = 1000 * (time.perf_counter() - t0)
        self._record("tee_mlp_v4_fused", layer_idx, dt, tuple(attn_out.shape))
        return result

    @torch.no_grad()
    def tee_add_residual_and_rmsnorm_v4(self, mlp_output: torch.Tensor, layer_idx: int, req_id: int = 0) -> torch.Tensor:
        t0 = time.perf_counter()
        inp = mlp_output if self._is_zero_copy else mlp_output.cpu()
        result = self.client.call(
            "tee_add_residual_and_rmsnorm_v4", inp, layer_idx, req_id=int(req_id),
        )
        dt = 1000 * (time.perf_counter() - t0)
        self._record("tee_add_residual_and_rmsnorm_v4", layer_idx, dt, tuple(mlp_output.shape))
        return result

    # ---- Column-streaming v5 RPC delegates -----------------------------
    # Each call submits ONE rank's column slice. The TEE handler returns
    # `(None, None)` for the first tp-1 arrivals and `(list[Tensor],
    # list[tuple])` on the tp-th arrival. The smoke driver drives all tp
    # ranks sequentially from a single TCP client, so it sees the same
    # tuple shape.
    def _v5_columnstream(self, method: str, slice_t: torch.Tensor, layer_idx: int,
                         req_id: int, rank: int, tp: int, pending_entry):
        t0 = time.perf_counter()
        inp = slice_t if self._is_zero_copy else slice_t.cpu()
        result = self.client.call(
            method, inp, layer_idx,
            req_id=int(req_id), rank=int(rank), tp=int(tp),
            pending_entry=pending_entry,
        )
        dt = 1000 * (time.perf_counter() - t0)
        self._record(method, layer_idx, dt, tuple(slice_t.shape))
        return result

    @torch.no_grad()
    def rmsnorm_attn_v5_columnstream(self, h_enc_slice: torch.Tensor, layer_idx: int,
                                      req_id: int = 0, rank: int = 0, tp: int = 1,
                                      pending_entry=None):
        return self._v5_columnstream(
            "rmsnorm_attn_v5_columnstream",
            h_enc_slice, layer_idx, req_id, rank, tp, pending_entry,
        )

    @torch.no_grad()
    def tee_mlp_v5_columnstream(self, attn_out_slice: torch.Tensor, layer_idx: int,
                                 req_id: int = 0, rank: int = 0, tp: int = 1,
                                 pending_entry=None):
        return self._v5_columnstream(
            "tee_mlp_v5_columnstream",
            attn_out_slice, layer_idx, req_id, rank, tp, pending_entry,
        )

    @torch.no_grad()
    def tee_add_residual_and_rmsnorm_v5_columnstream(
        self, mlp_output_slice: torch.Tensor, layer_idx: int,
        req_id: int = 0, rank: int = 0, tp: int = 1, pending_entry=None,
    ):
        return self._v5_columnstream(
            "tee_add_residual_and_rmsnorm_v5_columnstream",
            mlp_output_slice, layer_idx, req_id, rank, tp, pending_entry,
        )

    @torch.no_grad()
    def finalize_and_sample(
        self, final_input: torch.Tensor, logits_to_keep: int = 0,
        temperature: float = 0, top_k: int = 0, top_p: float = 1.0,
        req_id: int = 0,
    ) -> torch.Tensor:
        t0 = time.perf_counter()
        h_cpu = final_input.cpu()
        result = self.client.call(
            "finalize_and_sample", h_cpu, logits_to_keep, temperature, top_k, top_p,
            req_id=int(req_id),
        )
        dt = 1000 * (time.perf_counter() - t0)
        self._record("finalize_and_sample", -1, dt, tuple(final_input.shape))
        logger.info(f"finalize_and_sample(req={req_id}): {dt:.1f}ms")
        return result

    @torch.no_grad()
    def finalize(self, h_enc_final: torch.Tensor, logits_to_keep: int = 0, req_id: int = 0) -> torch.Tensor:
        t0 = time.perf_counter()
        h_cpu = h_enc_final.cpu()
        result = self.client.call("finalize", h_cpu, logits_to_keep, req_id=int(req_id))
        dt = 1000 * (time.perf_counter() - t0)
        self._record("finalize", -1, dt, tuple(h_enc_final.shape))
        logger.info(f"finalize(req={req_id}): {dt:.1f}ms")
        self._maybe_flush_profile("finalize")
        return result

    def get_encrypted_qk_gamma(self, req_id=0) -> dict:
        """Fetch QK-norm gamma for PP stage > 0 (after rank 0 init_request)."""
        return self.client.call("get_encrypted_qk_gamma", req_id=req_id)

    def clear_request_state(self, zero_beta: bool = True, req_id: int = 0) -> None:
        self.client.call("clear_request_state", zero_beta, req_id=int(req_id))

    def reset_kv_cache(self, req_id: int = 0) -> None:
        self.client.call("reset_kv_cache", req_id=int(req_id))

    def close(self):
        self.client.close()


def run_masked_decoder(layer, tee, positions, hidden_states, req_id):
    """Shared row-parallel vLLM path. The next TEE call consumes the MLP result."""
    from lotus_tp_boundary import tee_call_rank0_tensor_tuple, tee_call_multicast_tensor

    flat = hidden_states.ndim == 2
    h = hidden_states.unsqueeze(0) if flat else hidden_states
    device = h.device
    norm, skip = tee_call_rank0_tensor_tuple(
        tee.attention_pair, h, layer.layer_index, gpu_device=device, n_tensors=2,
        shape_hints=(tuple(h.shape),) * 2, dtype_hints=(h.dtype,) * 2, req_id=req_id,
    )
    norm = norm.to(h)
    attn = layer.self_attn(positions=positions, hidden_states=norm.squeeze(0) if flat else norm)
    masked_sum = skip.to(h) + (attn.unsqueeze(0) if flat else attn)
    mlp_input = tee_call_multicast_tensor(
        tee.tee_mlp_masked, masked_sum, layer.layer_index, gpu_device=device,
        shape_hint=tuple(masked_sum.shape), dtype_hint=masked_sum.dtype, req_id=req_id,
    ).to(h)
    return layer.mlp(mlp_input.squeeze(0) if flat else mlp_input), torch.empty(0, device=device)
