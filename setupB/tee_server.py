"""
TEE Server - runs on g8i (TDX) machine.

Loads the model (Qwen3 or LLaMA3), extracts TEE components, and serves
RPC calls from the GPU worker. All secrets (P₁, β, γ, W_embed, W_lm,
layer_0) stay on this machine, protected by TDX.

Auto-detects model architecture from config.json (model_type field).

Usage:
    python tee_server.py --model_path /path/to/Qwen3-0.7B --export_dir /exports/run01 --port 50051
    python tee_server.py --model_path /path/to/llama3-70b --export_dir /exports/run01 --port 50051
"""

import argparse
import secrets
import gc
import logging
import sys
import os
import threading
import time
from typing import Any, Dict, Optional

import torch

# Optional: IPEX acceleration for g8i (Intel AMX)
try:
    import intel_extension_for_pytorch as ipex
    HAS_IPEX = True
except Exception:
    HAS_IPEX = False

# Add parent dirs to path for LOTUS imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "Lotus_pub"))
sys.path.insert(0, SCRIPT_DIR)

from shm_transport import make_rpc_server
from trusted_export import export_worker_model
from lotus.masking import add_beta_arguments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [TEE] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def _detect_model_type(model_path: str) -> str:
    """Detect model architecture from config.json."""
    import json
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        model_type = cfg.get("model_type", "").lower()
        if "llama" in model_type:
            return "llama"
        if "qwen" in model_type:
            return "qwen3"
    # Fallback: check directory name
    name_lower = os.path.basename(model_path).lower()
    if "llama" in name_lower:
        return "llama"
    return "qwen3"


def _approx_tensor_bytes(v: Any) -> int:
    """Approximate memory footprint of a per-req state field for R3 monitoring.

    Walks 1 level into dicts and lists (encrypted_qk_gamma is dict-of-dict-of-tensor).
    Tensor.element_size() * numel() is the underlying storage byte count.
    """
    if v is None:
        return 0
    if isinstance(v, torch.Tensor):
        return v.element_size() * v.numel()
    if isinstance(v, dict):
        return sum(_approx_tensor_bytes(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return sum(_approx_tensor_bytes(x) for x in v)
    # DynamicCache / other Lotus_pub objects: best-effort via __dict__.
    if hasattr(v, "__dict__"):
        return sum(_approx_tensor_bytes(x) for x in v.__dict__.values())
    return 0


class _LockedOp:
    """Critical-section contextmanager: times the wait/hold around _tee_lock
    and brackets the op with _begin_op / _end_op.

    The handler op's body should be just the actual self.tee.* call between
    `__enter__` and `__exit__` — see e.g. rmsnorm_attn_v4.
    """
    __slots__ = ("h", "req_id", "_t_wait_start", "_t_hold_start")

    def __init__(self, handler: "TEEHandler", req_id: int):
        self.h = handler
        self.req_id = req_id

    def __enter__(self):
        self._t_wait_start = time.perf_counter_ns()
        self.h._tee_lock.acquire()
        self._t_hold_start = time.perf_counter_ns()
        wait_ns = self._t_hold_start - self._t_wait_start
        with self.h._lock_stats_lock:
            self.h._lock_stats["acquire_count"] += 1
            self.h._lock_stats["wait_ns_total"] += wait_ns
        self.h._begin_op(self.req_id)
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            # _end_op snapshots state back; only run if the op didn't blow up
            # before mutating state. On exception we still snapshot — Lotus_pub
            # may have partially mutated, and the snapshot is the right thing
            # to keep for next time (avoids state leak to other reqs).
            self.h._end_op(self.req_id)
        finally:
            hold_ns = time.perf_counter_ns() - self._t_hold_start
            with self.h._lock_stats_lock:
                self.h._lock_stats["hold_ns_total"] += hold_ns
            self.h._tee_lock.release()
        return False  # do not suppress exceptions


class TEEHandler:
    """
    RPC handler wrapping TEESecureInferenceV3.
    Maps string method names to actual TEE method calls.
    Auto-detects Qwen3 vs LLaMA3 architecture.
    """

    def __init__(self, model_path: str, tee_device: str = "cpu", perm_seed: Optional[int] = None,
                 export_dir=None, beta_dist="normal", beta_injection="after_layer0"):
        if perm_seed is None:
            perm_seed = secrets.randbits(63)
        logger.info(f"Loading model from {model_path} ...")
        t0 = time.perf_counter()

        self.model_type = _detect_model_type(model_path)
        logger.info(f"Detected model type: {self.model_type}")

        from transformers import AutoModelForCausalLM

        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            trust_remote_code=False,
        )

        logger.info(f"Model loaded in {time.perf_counter()-t0:.1f}s, extracting TEE components...")

        if self.model_type == "llama":
            from lotus.llama3.modeling_llama3 import SecureLlama3ForCausalLMV3
            runtime = SecureLlama3ForCausalLMV3.prepare_runtime_from_llama3(
                base_model, tee_device=tee_device, perm_seed=perm_seed,
                beta_dist=beta_dist, beta_injection=beta_injection,
            )
        else:
            from lotus.qwen3.modeling_qwen3 import SecureQwen3ForCausalLMV3
            runtime = SecureQwen3ForCausalLMV3.prepare_runtime_from_qwen3(
                base_model, tee_device=tee_device, perm_seed=perm_seed,
                beta_dist=beta_dist, beta_injection=beta_injection,
            )

        self.tee = runtime["tee"]
        self.config = runtime["config"]
        self.model_dtype = runtime["model_dtype"]
        self.deployment_id = None
        if export_dir is not None:
            self.deployment_id = export_worker_model(
                base_model, runtime["permuter"], model_path, export_dir
            )

        del base_model
        gc.collect()

        if HAS_IPEX:
            logger.info("Applying IPEX optimization to TEE Layer 0...")
            self.tee.layer_0 = ipex.optimize(self.tee.layer_0, dtype=torch.float32)

        logger.info(
            f"TEE ready ({self.model_type}): {self.config.num_hidden_layers} layers, "
            f"d={self.config.hidden_size}, device={tee_device}"
        )
        # PP>1: PP rank 0 and rank 1 use separate TCP connections but share one
        # TEE state object. Block a new init_request until the prior forward's
        # finalize completes so decode steps cannot overwrite beta mid-pass.
        self._forward_cv = threading.Condition(threading.RLock())
        self._forward_active = False

        # --- Phase 3.5a: per-request state mux -----------------------------
        # Map req_id (u64) -> snapshot dict of self.tee per-request fields.
        # req_id == 0 is reserved for the legacy singleton path (back-compat).
        # All ops serialize on _tee_lock because self.tee owns shared device
        # tensors (P1, gamma_*_P1, layer_0, etc.) and we swap per-request
        # tensors in-place via attribute reassignment. The lock guarantees
        # that no two requests' ops touch self.tee concurrently — the win
        # is at the pipeline / Slave side, not from parallel Master ops.
        #
        # WHY THE LOCK STAYS GLOBAL (and won't be split per-req without a
        # Lotus_pub refactor): self.tee is a single SecureXxxForCausalLMV3
        # instance and every v4 fused op both READS shared immutable fields
        # (W_embed, W_lm, layer_0 weights) and WRITES per-req mutable fields
        # (beta, _saved_h_P1, encrypted_qk_gamma) directly on `self.tee.*`.
        # Allowing two reqs to compute concurrently on the same self.tee
        # would race on the mutable attrs. True Master-side concurrency
        # needs either (a) cloning self.tee per concurrent req (high memory)
        # or (b) refactoring Lotus_pub to take per-req state as an explicit
        # argument (no shared mutable state). Both are Phase 2 work — see
        # PHASE1_REVIEW.md §R4. What we DO shrink here is the lock's
        # critical section: input device transfer (`.to`) and output
        # device→host copy (`.cpu`) move outside the lock so they overlap
        # with other reqs' lock-wait time.
        self._req_states: Dict[int, Dict[str, Any]] = {}
        self._req_last_touch_ns: Dict[int, int] = {}  # for TTL/LRU eviction (R3)
        self._req_states_lock = threading.Lock()
        self._tee_lock = threading.RLock()
        self._active_req: int = 0  # which req_id's snapshot is currently installed

        # Column-streaming v5 coordinator state. Each running (req_id, layer,
        # op) accumulates partial sum_sq scalars and caches tp h_perm slices
        # as ranks submit. The map is cleared when the tp-th arrival fires
        # finalize. Mutations are guarded by _tee_lock — the same lock that
        # serializes per-req _begin_op / _end_op — so the slice cache, the
        # sum_sq accumulator, and the v5 prep call all run inside one
        # critical section.
        # Key shape: (req_id, layer_idx, op_kind) where op_kind ∈ {"attn",
        # "mlp", "addres"}. Value shape: {"partial_sum_sq": Tensor[B,N],
        # "slices": List[Optional[Tensor]] of length tp, "arrivals": int,
        # "tp": int, "pending_returns": List[tuple]}. pending_returns is
        # populated by the transport layer with whatever per-arrival
        # bookkeeping it needs to deliver each rank's output post-barrier
        # (e.g. (conn_id, seq, down_slot) tuples for shm_transport).
        self._cs_coord: Dict[Any, Dict[str, Any]] = {}

        # R3 — bound the per-req state dict so abandoned requests (vLLM aborts,
        # Slave forward exceptions before finalize, SIGKILL) don't leak Master
        # KV-cache memory forever.
        #   LOTUS_MAX_ACTIVE_REQS: hard cap on _req_states size (default 64).
        #     When full, the LRU entry is evicted on the next swap.
        #   LOTUS_REQ_TTL_S: idle-time cap (default 600s). An entry whose
        #     last touch is older than TTL is evicted on the next swap.
        self._req_capacity_max = int(os.environ.get("LOTUS_MAX_ACTIVE_REQS", "64"))
        self._req_ttl_ns = int(float(os.environ.get("LOTUS_REQ_TTL_S", "600")) * 1e9)

        # Lock instrumentation: counts and time (ns) spent waiting/holding.
        # Exposed via get_lock_stats() for bench_concurrent_rpc to verify
        # the same-req fast path actually fires and to quantify lock pressure.
        self._lock_stats_lock = threading.Lock()
        self._lock_stats = {
            "acquire_count": 0,
            "wait_ns_total": 0,
            "hold_ns_total": 0,
            "same_req_fastpath": 0,  # _begin_op skipped (req_id==_active_req)
            "swap_count": 0,         # _begin_op actually swapped state
            "evicted_ttl": 0,        # R3: evicted because idle longer than TTL
            "evicted_capacity": 0,   # R3: evicted because over LOTUS_MAX_ACTIVE_REQS
        }

        if self.model_type == "llama":
            self._state_fields = (
                "beta", "Pi_s", "Pi_s_inv", "_saved_h_P1", "_saved_r_mlp",
                "_current_seq_len", "_layer0_past_key_values",
            )
        else:
            self._state_fields = (
                "beta", "a1", "a2", "Pi_s", "Pi_s_inv",
                "encrypted_qk_gamma",
                "_layer0_past_key_values",
                "_current_seq_len",
                "_saved_h_P1", "_saved_r_mlp",
                # Column-streaming v5: per-rank slice caches sit on self.tee
                # and must follow the same per-req mux as the v4 caches.
                "_saved_h_P1_slices", "_saved_r_mlp_slices",
            )
        # Stash the as-loaded "blank" state so we can hand it out for first-
        # touch of a new req_id without leaking the previous request's leftover.
        self._blank_state: Dict[str, Any] = {f: None for f in self._state_fields}

    def _begin_forward(self) -> None:
        # Phase 3.5a R7 fix (2026-06-23): the singleton forward-lifetime
        # guard blocked init_request(B) while init_request(A) hadn't called
        # finalize (the test_solo_vs_AB_interleaved 5-min hang). Per-req
        # state mux via _tee_lock + _req_states now provides the safety we
        # need at op granularity. PP rank 0 → rank N coordination is
        # already enforced by Slave-side pipeline ordering (rank N's
        # get_encrypted_qk_gamma RPC strictly follows rank 0's init_request
        # RPC on the wire), so the Master-side flag is redundant.
        # Kept as no-op so legacy callers compile; remove in cleanup pass.
        return

    def _end_forward(self, *, force: bool = False) -> None:
        return

    def abort_forward(self) -> None:
        """Release forward lock + reset session after client disconnect or crash."""
        self.reset_kv_cache()

    # ----- per-req state mux primitives ------------------------------------
    def _capture_state(self) -> Dict[str, Any]:
        return {name: getattr(self.tee, name, None) for name in self._state_fields}

    def _restore_state(self, state: Dict[str, Any]) -> None:
        for name in self._state_fields:
            setattr(self.tee, name, state.get(name))

    def _begin_op(self, req_id: int) -> None:
        """Install the snapshot belonging to req_id onto self.tee.

        Caller must hold self._tee_lock.
        """
        if req_id == self._active_req:
            with self._lock_stats_lock:
                self._lock_stats["same_req_fastpath"] += 1
            if req_id != 0:
                self._touch(req_id)
            return
        if self._active_req == 0:
            self._singleton = self._capture_state()
        else:
            with self._req_states_lock:
                self._req_states[self._active_req] = self._capture_state()
        self._evict_stale_locked(now_ns=time.perf_counter_ns())
        with self._req_states_lock:
            target = self._req_states.get(req_id, self._blank_state)
        self._restore_state(self._singleton if req_id == 0 else target)
        self._active_req = req_id
        if req_id:
            self._touch(req_id)
        with self._lock_stats_lock:
            self._lock_stats["swap_count"] += 1

    def _touch(self, req_id: int) -> None:
        """Record req_id's last-access time for LRU/TTL eviction (R3)."""
        if req_id == 0:
            return
        now = time.perf_counter_ns()
        with self._req_states_lock:
            self._req_last_touch_ns[req_id] = now

    def _evict_stale_locked(self, now_ns: int) -> None:
        """Evict TTL-expired entries + over-capacity LRU. Caller holds _tee_lock."""
        ttl = self._req_ttl_ns
        cap = self._req_capacity_max
        ttl_evicted = 0
        cap_evicted = 0
        with self._req_states_lock:
            # Pass 1: TTL.
            if ttl > 0:
                expired = [
                    rid for rid, t in self._req_last_touch_ns.items()
                    if (now_ns - t) > ttl and rid != self._active_req
                ]
                for rid in expired:
                    self._req_states.pop(rid, None)
                    self._req_last_touch_ns.pop(rid, None)
                    ttl_evicted += 1
            # Pass 2: over-capacity LRU. Active req is never evicted.
            while len(self._req_states) > cap:
                # Sort by last-touch ascending; skip active.
                victim = None
                oldest = None
                for rid, t in self._req_last_touch_ns.items():
                    if rid == self._active_req:
                        continue
                    if oldest is None or t < oldest:
                        oldest, victim = t, rid
                if victim is None:
                    break  # only active_req remains, can't evict
                self._req_states.pop(victim, None)
                self._req_last_touch_ns.pop(victim, None)
                cap_evicted += 1
        if ttl_evicted or cap_evicted:
            with self._lock_stats_lock:
                self._lock_stats["evicted_ttl"] += ttl_evicted
                self._lock_stats["evicted_capacity"] += cap_evicted
            if ttl_evicted:
                logger.warning(
                    "tee_server: evicted %d stale req states (TTL=%.0fs). "
                    "Slave likely aborted without clear_request_state.",
                    ttl_evicted, self._req_ttl_ns / 1e9,
                )

    def _end_op(self, req_id: int) -> None:
        """Snapshot self.tee's current state back into req_states[req_id].

        Caller must hold self._tee_lock.
        """
        if req_id == 0:
            return
        snapshot = self._capture_state()
        with self._req_states_lock:
            self._req_states[req_id] = snapshot
        self._touch(req_id)
        # R3 — enforce cap AFTER the new entry is in (sweep in _begin_op runs
        # BEFORE the new entry, so it can't see overflow caused by the current op).
        self._evict_stale_locked(now_ns=time.perf_counter_ns())

    def _drop_req(self, req_id: int) -> None:
        """Release the snapshot for req_id (called from clear_request_state)."""
        if req_id == 0:
            return
        with self._req_states_lock:
            self._req_states.pop(req_id, None)
            self._req_last_touch_ns.pop(req_id, None)
        if self._active_req == req_id:
            self._active_req = 0
            self._restore_state(self._singleton)

    def get_active_req_count(self) -> int:
        with self._req_states_lock:
            return len(self._req_states)

    def get_lock_stats(self) -> Dict[str, int]:
        """Snapshot of lock instrumentation. Bench / smoke can poll this to
        verify the same-req fast path fires and to quantify contention."""
        with self._lock_stats_lock:
            return dict(self._lock_stats)

    def reset_lock_stats(self) -> None:
        with self._lock_stats_lock:
            for k in self._lock_stats:
                self._lock_stats[k] = 0

    def get_state_memory_bytes(self) -> int:
        """Sum of tensor bytes across all per-req snapshots. Ops monitoring."""
        total = 0
        with self._req_states_lock:
            for snap in self._req_states.values():
                for v in snap.values():
                    total += _approx_tensor_bytes(v)
        return total

    def force_evict_stale(self) -> Dict[str, int]:
        """Manual TTL+capacity sweep (e.g. driven by an external monitor).

        Returns a small dict with the counts evicted on this call.
        """
        before = self.get_lock_stats()
        with self._tee_lock:
            self._evict_stale_locked(now_ns=time.perf_counter_ns())
        after = self.get_lock_stats()
        return {
            "evicted_ttl": after["evicted_ttl"] - before["evicted_ttl"],
            "evicted_capacity": after["evicted_capacity"] - before["evicted_capacity"],
            "active_after": self.get_active_req_count(),
        }

    # ----- shrink-critical-section helpers --------------------------------
    def _clone_for_unlocked_return(self, result):
        """Break aliasing with self.tee state buffers so the caller can safely
        do `.cpu()` (the expensive device→host transfer) after releasing the lock.

        For tee_device=cpu the clone is unnecessary (the next _begin_op only
        reassigns attributes — buffer identity is preserved), but it's also
        cheap (a CPU memcpy), so we just always clone for simplicity.
        For tee_device=cuda the clone is an intra-device memcpy, which is
        far cheaper than holding the lock through the device→host copy.
        """
        if isinstance(result, tuple):
            return tuple(t.detach().clone() if t is not None else None for t in result)
        if result is None:
            return None
        return result.detach().clone()

    def _locked_op(self, req_id: int):
        """Contextmanager that times lock wait + hold around an op.

        Replaces `with self._tee_lock: self._begin_op(req_id); ...; self._end_op(req_id)`.
        Caller body should NOT also call _begin_op / _end_op; the cm does it.
        """
        return _LockedOp(self, req_id)

    def get_metadata(self) -> dict:
        """Return model metadata for the GPU worker."""
        return {
            "model_type": self.model_type,
            "deployment_id": self.deployment_id,
            "model_dtype": str(self.model_dtype),
            "tee_device": str(self.tee.tee_device),
            "num_layers": self.config.num_hidden_layers,
            "hidden_size": self.config.hidden_size,
            "num_attention_heads": self.config.num_attention_heads,
            "num_key_value_heads": self.config.num_key_value_heads,
            "head_dim": getattr(self.config, "head_dim",
                                self.config.hidden_size // self.config.num_attention_heads),
            "rms_norm_eps": getattr(self.config, "rms_norm_eps", 1e-5),
        }

    def get_config_dict(self) -> dict:
        """Return model config as dict for GPU worker to reconstruct config."""
        return self.config.to_dict()

    def init_request(
        self,
        token_ids,
        attention_mask=None,
        position_ids=None,
        cache_position=None,
        sigma: float = 1.0,
        qk_scale_range: float = 2.0,
        req_id: int = 0,
        init_rng_seed: Optional[int] = None,
    ) -> tuple:
        # Merged:
        #   - remote 676b1f2 wraps init_request in _begin_forward / except _end_forward(force=True)
        #     so PP stage 1's get_encrypted_qk_gamma + decode RPCs can't race a new prefill.
        #   - Phase 3.5a moves device transfers + clone-on-exit + .cpu() outside _tee_lock.
        # Both layers compose: _forward_cv (request lifetime) wraps _locked_op (per-RPC state mux).
        self._begin_forward()
        diag = os.environ.get("LOTUS_DIAG", "").lower() in ("1", "true", "yes")
        try:
            t0 = time.perf_counter()
            tee_device = self.tee.tee_device
            token_ids = token_ids.to(tee_device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(tee_device)
            if position_ids is not None:
                position_ids = position_ids.to(tee_device)
            if cache_position is not None:
                cache_position = cache_position.to(tee_device)
            t_dev_in = time.perf_counter()

            t_lock_acq = time.perf_counter()
            with self._locked_op(req_id):
                t_in_lock = time.perf_counter()
                if self.model_type == "llama":
                    from transformers.cache_utils import DynamicCache
                    if getattr(self.tee, "_layer0_past_key_values", None) is None:
                        self.tee._layer0_past_key_values = DynamicCache()
                    h_enc = self.tee.init_request(
                        past_key_values=self.tee._layer0_past_key_values,
                        token_ids=token_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        cache_position=cache_position,
                        sigma=sigma,
                    )
                    h_enc_clone = self._clone_for_unlocked_return(h_enc)
                    eqg_clone = None
                else:
                    h_enc, encrypted_qk_gamma = self.tee.init_request(
                        token_ids=token_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        cache_position=cache_position,
                        sigma=sigma,
                        qk_scale_range=qk_scale_range,
                        init_rng_seed=init_rng_seed,
                    )
                    t_tee_done = time.perf_counter()
                    h_enc_clone = self._clone_for_unlocked_return(h_enc)
                    eqg_clone = {
                        k: {kk: vv.detach().clone() for kk, vv in v.items()}
                        for k, v in encrypted_qk_gamma.items()
                    }
                if self.model_type == "llama":
                    t_tee_done = time.perf_counter()
                t_clone_done = time.perf_counter()
            t_lock_released = time.perf_counter()

            h_enc_cpu = h_enc_clone.cpu()
            if eqg_clone is None:
                eqg_cpu = None
            else:
                eqg_cpu = {k: {kk: vv.cpu() for kk, vv in v.items()} for k, v in eqg_clone.items()}
            t_dev_out = time.perf_counter()

            dt = t_dev_out - t0
            logger.info(
                f"init_request ({self.model_type}, req={req_id}): "
                f"B={token_ids.shape[0]}, N={token_ids.shape[1]}, "
                f"{1000*dt:.1f}ms, active_reqs={self.get_active_req_count()}"
            )
            if diag:
                logger.info(
                    "init_request_diag (%s, req=%d, N=%d): "
                    "dev_in=%.0fus lock_wait=%.0fus tee_call=%.0fus "
                    "clone=%.0fus dev_out=%.0fus total=%.0fus",
                    self.model_type, req_id, token_ids.shape[1],
                    (t_dev_in - t0) * 1e6,
                    (t_in_lock - t_lock_acq) * 1e6,
                    (t_tee_done - t_in_lock) * 1e6,
                    (t_clone_done - t_tee_done) * 1e6,
                    (t_dev_out - t_lock_released) * 1e6,
                    dt * 1e6,
                )
            return (h_enc_cpu, eqg_cpu)
        except Exception:
            self._end_forward(force=True)
            raise

    def get_encrypted_qk_gamma(self, req_id=0) -> dict:
        with self._locked_op(req_id):
            return self._active_gamma()

    def _active_gamma(self) -> dict:
        """Return QK-norm gamma table for the active request (Qwen3 only).

        PP stage > 0 workers call this after PP rank 0 has run init_request.
        Phase 3.5a R7 fix: dropped the _forward_active check because that
        flag is now a no-op (see _begin_forward docstring). The PP rank 0
        → rank N ordering is enforced by Slave-side pipeline topology, so
        encrypted_qk_gamma being None here means the caller misordered the
        RPCs — still surface that as a hard error.
        """
        if self.model_type == "llama":
            return {}
        eqg = getattr(self.tee, "encrypted_qk_gamma", None)
        if eqg is None:
            raise RuntimeError(
                "get_encrypted_qk_gamma: encrypted_qk_gamma is None "
                "(init_request not called yet or already finalized)"
            )
        return {
            int(k): {
                kk: vv.detach().contiguous().cpu()
                for kk, vv in v.items()
            }
            for k, v in eqg.items()
        }

    def attention_pair(self, hidden_states, layer_idx, req_id=0, _keep_on_device=False):
        hidden_states = hidden_states.to(self.tee.tee_device)
        with self._locked_op(req_id):
            pair = self.tee.attention_pair(hidden_states, layer_idx)
            out = self._clone_for_unlocked_return(tuple(t.to(hidden_states.dtype) for t in pair))
        if _keep_on_device:
            # The shared-memory ring transports one tensor per response.
            return torch.cat(out, dim=0)
        return tuple(t.cpu() for t in out)

    def tee_mlp_masked(self, masked_sum, layer_idx, req_id=0, _keep_on_device=False):
        masked_sum = masked_sum.to(self.tee.tee_device)
        with self._locked_op(req_id):
            result = self.tee.tee_mlp_masked(masked_sum, layer_idx).to(masked_sum.dtype)
            out = self._clone_for_unlocked_return(result)
        return out if _keep_on_device else out.cpu()

    def rmsnorm_attn(self, h_enc: torch.Tensor, layer_idx: int, req_id: int = 0) -> tuple:
        h_enc = h_enc.to(self.tee.tee_device)
        with self._locked_op(req_id):
            h_norm_perm, residual = self.tee.rmsnorm_attn(h_enc, layer_idx)
            out = self._clone_for_unlocked_return((h_norm_perm, residual))
        return (out[0].cpu(), out[1].cpu())

    def rmsnorm_attn_v4(
        self, h_enc: torch.Tensor, layer_idx: int, req_id: int = 0,
        _keep_on_device: bool = False,
    ) -> torch.Tensor:
        # _keep_on_device=True: shm path skips the D→H trip back to CPU.
        # The dispatcher will peer-copy cuda:0 → slave's GPU directly via
        # IPC-mapped down_ring. Saves ~3-5 ms per RPC (the .cpu() forces
        # cuda:0 stream drain).
        h_enc = h_enc.to(self.tee.tee_device)
        with self._locked_op(req_id):
            result = self.tee.rmsnorm_attn_v4(h_enc, layer_idx)
            out = self._clone_for_unlocked_return(result)
        return out if _keep_on_device else out.cpu()

    def tee_mlp_input(self, h_enc_attn: torch.Tensor, layer_idx: int, req_id: int = 0, *, phase=None):
        h_enc_attn = h_enc_attn.to(self.tee.tee_device)
        with self._locked_op(req_id):
            result = self.tee.tee_mlp_input(h_enc_attn, layer_idx, phase=phase)
            out = self._clone_for_unlocked_return(result)
        return tuple(t.cpu() for t in out) if isinstance(out, tuple) else out.cpu()

    def tee_mlp_with_residual(self, attn_out: torch.Tensor, layer_idx: int, req_id: int = 0) -> tuple:
        attn_out = attn_out.to(self.tee.tee_device)
        with self._locked_op(req_id):
            h_norm_mlp, r_mlp = self.tee.tee_mlp_with_residual(attn_out, layer_idx)
            out = self._clone_for_unlocked_return((h_norm_mlp, r_mlp))
        return (out[0].cpu(), out[1].cpu())

    def tee_mlp_v4_fused(
        self, attn_out: torch.Tensor, layer_idx: int, req_id: int = 0,
        _keep_on_device: bool = False,
    ) -> torch.Tensor:
        attn_out = attn_out.to(self.tee.tee_device)
        with self._locked_op(req_id):
            result = self.tee.tee_mlp_v4_fused(attn_out, layer_idx)
            out = self._clone_for_unlocked_return(result)
        return out if _keep_on_device else out.cpu()

    def tee_add_residual_and_rmsnorm_v4(
        self, mlp_output: torch.Tensor, layer_idx: int, req_id: int = 0,
        _keep_on_device: bool = False,
    ) -> torch.Tensor:
        mlp_output = mlp_output.to(self.tee.tee_device)
        with self._locked_op(req_id):
            result = self.tee.tee_add_residual_and_rmsnorm_v4(mlp_output, layer_idx)
            out = self._clone_for_unlocked_return(result)
        return out if _keep_on_device else out.cpu()

    # ----- column-streaming v5 ops -----------------------------------------
    # Each call processes ONE rank's [B,N,d/tp] column slice. The handler
    # accumulates sum_sq across tp arrivals; the tp-th caller drives finalize
    # and returns a list of tp result slices. Earlier callers receive None,
    # which the transport layer interprets as "defer this seq's response
    # until the barrier completes" (see shm_transport.py _handle_columnstream,
    # to be added in task C).
    #
    # The op key (req_id, layer_idx, op_kind) lets concurrent (B>1) requests
    # and pipelined layers share the coord without races: distinct keys map
    # to independent accumulators.

    @staticmethod
    def _cs_key(req_id: int, layer_idx: int, op_kind: str):
        return (req_id, layer_idx, op_kind)

    def _cs_get_or_init(self, key, tp: int, B: int, N: int, device: str):
        st = self._cs_coord.get(key)
        if st is None:
            st = {
                "partial_sum_sq": torch.zeros(B, N, dtype=torch.float32, device=device),
                "slices": [None] * tp,
                "arrivals": 0,
                "tp": tp,
                "pending_returns": [],
            }
            self._cs_coord[key] = st
        return st

    def _cs_clear(self, key):
        self._cs_coord.pop(key, None)

    def _columnstream_op(
        self,
        prep_fn,
        finalize_fn,
        h_slice: torch.Tensor,
        layer_idx: int,
        req_id: int,
        rank: int,
        tp: int,
        op_kind: str,
        pending_entry: Optional[tuple] = None,
    ):
        """Shared driver for v5 prep+finalize across the three ops.

        Atomically updates the per-(req,layer,op) coord state under _tee_lock:
        - Computes the rank's h_perm slice via prep_fn
        - Adds its squared-sum into partial_sum_sq[B,N]
        - Appends pending_entry to pending_returns (caller's transport-layer
          bookkeeping — typically (conn_id, seq, down_slot) for shm fan-out)
        - On the tp-th arrival, computes rms_inv = rsqrt(sum_sq/d + eps),
          finalizes every rank's slice, and returns both the slices and the
          full pending_returns list (which includes this caller's own entry
          appended last) so the transport can iterate and peer-write each
          slice to the right sibling.

        Returns:
            (None, None) when arrivals < tp (transport defers the response)
            (List[Tensor], List[tuple]) on tp-th arrival; len both = tp,
                aligned by index = rank.
        """
        h_slice = h_slice.to(self.tee.tee_device)
        with self._locked_op(req_id):
            prep_slice = prep_fn(h_slice, layer_idx, rank, tp)
            B, N = prep_slice.shape[0], prep_slice.shape[1]
            key = self._cs_key(req_id, layer_idx, op_kind)
            st = self._cs_get_or_init(key, tp, B, N, self.tee.tee_device)
            if st["tp"] != tp:
                # tp mismatch on the same key → caller bug (different topology
                # across siblings for the same request). Fail loudly.
                raise RuntimeError(
                    f"columnstream tp mismatch: key={key} expected tp={st['tp']} "
                    f"got tp={tp} from rank={rank}"
                )
            if st["slices"][rank] is not None:
                raise RuntimeError(
                    f"columnstream duplicate submit: key={key} rank={rank} "
                    "already arrived; transport / req_id reuse bug"
                )
            st["partial_sum_sq"] = st["partial_sum_sq"] + prep_slice.float().pow(2).sum(-1)
            st["slices"][rank] = prep_slice
            # Per-rank pending_entry: store the rank so the transport knows
            # which output slice maps to which sibling at fan-out time. The
            # order is arrival-order, not rank-order; the transport must use
            # the embedded rank to index into the returned slice list.
            if pending_entry is not None:
                st["pending_returns"].append((rank, pending_entry))
            st["arrivals"] += 1
            if st["arrivals"] < tp:
                return (None, None)
            # tp-th arrival — finalize all slices.
            d = self.tee.d
            rms_inv = (st["partial_sum_sq"] / d + self.tee.rms_norm_eps).rsqrt()
            outs = []
            for r in range(tp):
                ref = st["slices"][r]
                outs.append(
                    finalize_fn(st["slices"][r], rms_inv, layer_idx, r, tp, ref)
                )
            pending_returns = st["pending_returns"]
            self._cs_clear(key)
            return (outs, pending_returns)

    def rmsnorm_attn_v5_columnstream(
        self, h_enc_slice: torch.Tensor, layer_idx: int, req_id: int = 0,
        rank: int = 0, tp: int = 1, _keep_on_device: bool = False,
        pending_entry: Optional[tuple] = None,
    ):
        outs, pending_returns = self._columnstream_op(
            self.tee.rmsnorm_attn_v5_columnstream_prep,
            self.tee.rmsnorm_attn_v5_columnstream_finalize,
            h_enc_slice, layer_idx, req_id, rank, tp, "attn",
            pending_entry=pending_entry,
        )
        if outs is None:
            return (None, None)
        if _keep_on_device:
            return (outs, pending_returns)
        return ([o.cpu() for o in outs], pending_returns)

    def tee_mlp_v5_columnstream(
        self, attn_out_slice: torch.Tensor, layer_idx: int, req_id: int = 0,
        rank: int = 0, tp: int = 1, _keep_on_device: bool = False,
        pending_entry: Optional[tuple] = None,
    ):
        outs, pending_returns = self._columnstream_op(
            self.tee.tee_mlp_v5_columnstream_prep,
            self.tee.tee_mlp_v5_columnstream_finalize,
            attn_out_slice, layer_idx, req_id, rank, tp, "mlp",
            pending_entry=pending_entry,
        )
        if outs is None:
            return (None, None)
        if _keep_on_device:
            return (outs, pending_returns)
        return ([o.cpu() for o in outs], pending_returns)

    def tee_add_residual_and_rmsnorm_v5_columnstream(
        self, mlp_output_slice: torch.Tensor, layer_idx: int, req_id: int = 0,
        rank: int = 0, tp: int = 1, _keep_on_device: bool = False,
        pending_entry: Optional[tuple] = None,
    ):
        outs, pending_returns = self._columnstream_op(
            self.tee.tee_add_residual_and_rmsnorm_v5_columnstream_prep,
            self.tee.tee_add_residual_and_rmsnorm_v5_columnstream_finalize,
            mlp_output_slice, layer_idx, req_id, rank, tp, "addres",
            pending_entry=pending_entry,
        )
        if outs is None:
            return (None, None)
        if _keep_on_device:
            return (outs, pending_returns)
        return ([o.cpu() for o in outs], pending_returns)

    def finalize_and_sample(
        self, final_input: torch.Tensor, logits_to_keep: int = 0,
        temperature: float = 0, top_k: int = 0, top_p: float = 1.0,
        req_id: int = 0,
    ) -> torch.Tensor:
        # Merged: try/finally _end_forward (remote, request lifetime) wraps
        # the _locked_op + clone-on-exit pattern (Phase 3.5a, per-RPC).
        try:
            final_input = final_input.to(self.tee.tee_device)
            with self._locked_op(req_id):
                if hasattr(self.tee, "finalize_and_sample"):
                    result = self.tee.finalize_and_sample(
                        final_input, logits_to_keep, temperature, top_k, top_p,
                    )
                else:
                    # LLaMA3 TEE: finalize returns logits, sample here
                    logits = self.tee.finalize(final_input, logits_to_keep=logits_to_keep)
                    last_logits = logits[:, -1, :]
                    if temperature <= 0:
                        result = last_logits.argmax(dim=-1)
                    else:
                        last_logits = last_logits / max(temperature, 1e-8)
                        if top_k > 0:
                            topk_vals, _ = last_logits.topk(min(top_k, last_logits.size(-1)))
                            last_logits[last_logits < topk_vals[:, -1:]] = float("-inf")
                        result = torch.multinomial(last_logits.softmax(dim=-1), num_samples=1).squeeze(-1)
                out = self._clone_for_unlocked_return(result)
            return out.cpu()
        finally:
            self._end_forward()

    def finalize(self, h_enc_final: torch.Tensor, logits_to_keep: int = 0, req_id: int = 0) -> torch.Tensor:
        try:
            h_enc_final = h_enc_final.to(self.tee.tee_device)
            with self._locked_op(req_id):
                logits = self.tee.finalize(h_enc_final, logits_to_keep=logits_to_keep)
                out = self._clone_for_unlocked_return(logits)
            return out.cpu()
        finally:
            self._end_forward()

    def clear_request_state(self, zero_beta: bool = True, req_id: int = 0) -> None:
        # Terminal op: must NOT use _locked_op (its __exit__ runs _end_op,
        # which would re-add the just-dropped req_id to _req_states with a
        # zeroed snapshot). Same shape as the original Phase 3.5a code.
        t_wait = time.perf_counter_ns()
        with self._tee_lock:
            t_hold = time.perf_counter_ns()
            with self._lock_stats_lock:
                self._lock_stats["acquire_count"] += 1
                self._lock_stats["wait_ns_total"] += t_hold - t_wait
            self._begin_op(req_id)
            self.tee.clear_request_state(zero_beta=zero_beta)
            self._drop_req(req_id)
            with self._lock_stats_lock:
                self._lock_stats["hold_ns_total"] += time.perf_counter_ns() - t_hold

    def reset_kv_cache(self, req_id: int = 0) -> None:
        # Merged: Phase 3.5a _begin_op/_drop_req + lock stats (per-RPC),
        # followed by remote's _end_forward(force=True) to release the
        # request-lifetime CV regardless of who triggered the reset (client
        # disconnect, session boundary, abort).
        t_wait = time.perf_counter_ns()
        with self._tee_lock:
            t_hold = time.perf_counter_ns()
            with self._lock_stats_lock:
                self._lock_stats["acquire_count"] += 1
                self._lock_stats["wait_ns_total"] += t_hold - t_wait
            self._begin_op(req_id)
            if hasattr(self.tee, "reset_kv_cache"):
                self.tee.reset_kv_cache()
            else:
                self.tee._layer0_past_key_values = None
                self.tee.clear_request_state()
            self._drop_req(req_id)
            with self._lock_stats_lock:
                self._lock_stats["hold_ns_total"] += time.perf_counter_ns() - t_hold
        self._end_forward(force=True)


def main():
    parser = argparse.ArgumentParser(description="LOTUS TEE Server")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model (Qwen3 or LLaMA3, auto-detected)")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--tee_device", type=str,
                        default=os.environ.get("LOTUS_TEE_DEVICE", "cpu"),
                        help="Device for TEE crypto ops (cpu | cuda:N). "
                             "Defaults to env LOTUS_TEE_DEVICE if set, else cpu.")
    parser.add_argument("--perm_seed", type=int, default=None,
                        help="Deterministic testing only. Default uses a private random seed.")
    parser.add_argument("--export_dir", required=True, help="New directory for transformed worker weights")
    add_beta_arguments(parser)
    args = parser.parse_args()

    handler = TEEHandler(
        model_path=args.model_path,
        tee_device=args.tee_device,
        perm_seed=args.perm_seed, export_dir=args.export_dir,
        beta_dist=args.beta_dist, beta_injection=args.beta_injection,
    )

    server = make_rpc_server(handler, host=args.host, port=args.port)
    server.serve()


if __name__ == "__main__":
    main()
