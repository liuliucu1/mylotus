"""TEE<->GPU communication decomposition for split LOTUS deployments.

The experiment fleet may not contain a confidential GPU and a plaintext GPU
in the same machine.  This module therefore decomposes the cross-device
communication cost into two independently measurable parts:

1. Handling overhead -- serialization, socket framing, deserialization and
   device copies -- measured on one machine through a loopback socket using
   the exact ``tensor_rpc`` serializer used by the deployed tee_server /
   gpu_worker pair.
2. Link transfer time -- modeled as ``wire_bytes / bandwidth`` plus one
   round-trip latency per RPC call, because the TEE host and the plaintext
   host live in different network environments.  The bandwidth value and its
   source must be stated explicitly in every report.

The transfer plan is derived statically from the LOTUS V4 data path
(``SecureQwen3ForCausalLMV3.forward`` + ``TEESecureInferenceV3`` ops) for
batch size 1 and ``logits_to_keep = 1``.
"""

from __future__ import annotations

import socket
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUPB_ROOT = REPO_ROOT / "setupB"
if str(SETUPB_ROOT) not in sys.path:
    sys.path.insert(0, str(SETUPB_ROOT))

from tensor_rpc import (  # noqa: E402
    HEADER_SIZE,
    RpcByteStats,
    deserialize,
    recv_msg,
    send_msg,
    serialize,
    set_rpc_stats,
)


DTYPE_BYTES = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int64": 8,
    "bool": 1,
}

DIRECTION_GPU_TO_TEE = "gpu_to_tee"
DIRECTION_TEE_TO_GPU = "tee_to_gpu"

SCOPE_PER_FORWARD = "per_forward"
SCOPE_REQUEST_ONCE = "request_once"


@dataclass(frozen=True)
class TransferSpec:
    name: str
    direction: str
    scope: str
    shape: Tuple[int, ...]
    dtype: str

    @property
    def payload_bytes(self) -> int:
        count = 1
        for dim in self.shape:
            count *= int(dim)
        return count * DTYPE_BYTES[self.dtype]

    @property
    def serializer_overhead_bytes(self) -> int:
        """Per-tensor metadata written by the tensor_rpc binary format.

        One tag byte, one dtype byte, one ndim byte, a u32 per dimension,
        and a u32 raw-length prefix.
        """
        return 7 + 4 * len(self.shape)


@dataclass
class TransferPlan:
    phase: str
    seq_len: int
    kv_len: int
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    dtype: str
    logits_to_keep: int
    specs: List[TransferSpec] = field(default_factory=list)

    @property
    def gpu_layers(self) -> int:
        return self.num_hidden_layers - 1

    @property
    def rpc_calls_per_forward(self) -> int:
        # init_request + per-layer attention_pair + per-layer
        # tee_mlp_masked + finalize.
        return 2 + 2 * self.gpu_layers

    def paper_payload(self, tp_size: int = 1) -> Dict[str, float]:
        """Fig. 15, batch one. The two traffic counts have different endpoints."""
        if tp_size < 1:
            raise ValueError("tp_size must be positive")
        unit = self.seq_len * self.hidden_size * DTYPE_BYTES[self.dtype]
        return {
            "boundary_bytes": 5 * self.gpu_layers * unit,
            "initial_state_roundtrip_bytes": 2 * unit,
            "standalone_mask_and_index_bytes": 0,
            "ring_reduce_sent_per_rank_bytes": 4 * self.gpu_layers * unit * (tp_size - 1) / tp_size,
        }

    def payload_bytes(self) -> int:
        return sum(spec.payload_bytes for spec in self.specs)

    def serialized_bytes(self) -> int:
        messages = plan_messages(self)
        return sum(message.serialized_bytes for message in messages)

    def wire_bytes(self) -> int:
        """Exact framed wire volume: serializer output + header per message."""
        messages = plan_messages(self)
        return (
            sum(message.serialized_bytes for message in messages)
            + len(messages) * HEADER_SIZE
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "seq_len": self.seq_len,
            "kv_len": self.kv_len,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "vocab_size": self.vocab_size,
            "dtype": self.dtype,
            "logits_to_keep": self.logits_to_keep,
            "gpu_layers": self.gpu_layers,
            "rpc_calls_per_forward": self.rpc_calls_per_forward,
            "payload_bytes": self.payload_bytes(),
            "serialized_bytes": self.serialized_bytes(),
            "wire_bytes": self.wire_bytes(),
            "transfers": [
                {
                    "name": spec.name,
                    "direction": spec.direction,
                    "scope": spec.scope,
                    "shape": list(spec.shape),
                    "dtype": spec.dtype,
                    "payload_bytes": spec.payload_bytes,
                }
                for spec in self.specs
            ],
        }


def build_transfer_plan(
    *,
    phase: str,
    seq_len: int,
    kv_len: int,
    hidden_size: int,
    num_hidden_layers: int,
    vocab_size: int,
    dtype: str = "float16",
    logits_to_keep: int = 1,
) -> TransferPlan:
    """Derive the batch-1 V4 transfer plan for one forward pass.

    ``phase`` is ``prefill`` (``seq_len == kv_len == context``) or
    ``decode`` (``seq_len == 1`` and ``kv_len == past + 1``).  The per-layer
    hidden exchanges model fused serving. The first input is the masked
    state from init_request, subsequent inputs and the final input are MLP
    outputs. Keep the historical message labels for existing consumers.
    The historical r_mlp key now measures the masked attention skip,
    and attn_out measures the masked attention sum. Only the normalized
    input is returned in the MLP reply.
    """
    if phase not in {"prefill", "decode"}:
        raise ValueError("phase must be prefill or decode")
    if dtype not in {"float16", "bfloat16"}:
        raise ValueError("hidden tensors use the model dtype fp16/bf16")
    if seq_len <= 0 or kv_len < seq_len:
        raise ValueError("require seq_len >= 1 and kv_len >= seq_len")
    if phase == "decode" and seq_len != 1:
        raise ValueError("decode phase models one token at a time")
    if phase == "prefill" and kv_len != seq_len:
        raise ValueError("prefill phase requires kv_len == seq_len")
    if num_hidden_layers < 2:
        raise ValueError("LOTUS needs at least two layers")

    n, d = seq_len, hidden_size
    gpu_layers = num_hidden_layers - 1
    specs: List[TransferSpec] = []

    # init_request inputs (every forward, including decode steps).
    specs.append(TransferSpec("token_ids", DIRECTION_GPU_TO_TEE, SCOPE_PER_FORWARD, (1, n), "int64"))
    specs.append(TransferSpec("position_ids", DIRECTION_GPU_TO_TEE, SCOPE_PER_FORWARD, (1, n), "int64"))
    specs.append(
        TransferSpec(
            "attention_mask", DIRECTION_GPU_TO_TEE, SCOPE_PER_FORWARD,
            (1, 1, n, kv_len), dtype,
        )
    )

    # Per-layer V4 exchanges.
    for layer_idx in range(1, num_hidden_layers):
        specs.append(
            TransferSpec(
                "layer%d_h_enc" % layer_idx, DIRECTION_GPU_TO_TEE,
                SCOPE_PER_FORWARD, (1, n, d), dtype,
            )
        )
        specs.append(
            TransferSpec(
                "layer%d_h_norm_perm" % layer_idx, DIRECTION_TEE_TO_GPU,
                SCOPE_PER_FORWARD, (1, n, d), dtype,
            )
        )
        specs.append(
            TransferSpec(
                "layer%d_attn_out" % layer_idx, DIRECTION_GPU_TO_TEE,
                SCOPE_PER_FORWARD, (1, n, d), dtype,
            )
        )
        specs.append(
            TransferSpec(
                "layer%d_h_norm_mlp" % layer_idx, DIRECTION_TEE_TO_GPU,
                SCOPE_PER_FORWARD, (1, n, d), dtype,
            )
        )
        specs.append(
            TransferSpec(
                "layer%d_r_mlp" % layer_idx, DIRECTION_TEE_TO_GPU,
                SCOPE_PER_FORWARD, (1, n, d), dtype,
            )
        )

    # finalize exchanges.
    specs.append(TransferSpec("finalize_h_enc", DIRECTION_GPU_TO_TEE, SCOPE_PER_FORWARD, (1, n, d), dtype))
    specs.append(
        TransferSpec(
            "finalize_logits", DIRECTION_TEE_TO_GPU, SCOPE_PER_FORWARD,
            (1, logits_to_keep, vocab_size), "float32",
        )
    )

    # init_request outputs.
    specs.append(TransferSpec("init_h_enc", DIRECTION_TEE_TO_GPU, SCOPE_PER_FORWARD, (1, n, d), dtype))
    if phase == "prefill":
        # encrypted_qk_gamma is cached inside the TEE during decode.
        for layer_idx in range(1, num_hidden_layers):
            specs.append(
                TransferSpec(
                    "layer%d_gamma_q" % layer_idx, DIRECTION_TEE_TO_GPU,
                    SCOPE_REQUEST_ONCE, (d,), dtype,
                )
            )
            specs.append(
                TransferSpec(
                    "layer%d_gamma_k" % layer_idx, DIRECTION_TEE_TO_GPU,
                    SCOPE_REQUEST_ONCE, (d,), dtype,
                )
            )

    return TransferPlan(
        phase=phase,
        seq_len=seq_len,
        kv_len=kv_len,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        vocab_size=vocab_size,
        dtype=dtype,
        logits_to_keep=logits_to_keep,
        specs=specs,
    )


def estimate_link_us(
    plan: TransferPlan,
    bandwidth_gbps: float,
    rtt_us: float = 0.0,
) -> Dict[str, float]:
    """Model pure link time; handling overhead is measured, not modeled."""
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")
    if rtt_us < 0:
        raise ValueError("rtt_us must be non-negative")
    transfer_us = plan.wire_bytes() * 8.0 / (bandwidth_gbps * 1e3)
    rtt_total_us = rtt_us * plan.rpc_calls_per_forward
    return {
        "link_transfer_us": transfer_us,
        "link_rtt_us": rtt_total_us,
        "link_total_us": transfer_us + rtt_total_us,
    }


@dataclass(frozen=True)
class MessageSpec:
    """One framed RPC message bundling the tensors of a single call leg."""

    call: str
    direction: str
    specs: Tuple[TransferSpec, ...]

    @property
    def payload_bytes(self) -> int:
        return sum(spec.payload_bytes for spec in self.specs)

    @property
    def serialized_bytes(self) -> int:
        """Tuple tag + element count + every tensor with its metadata."""
        return 5 + sum(
            spec.payload_bytes + spec.serializer_overhead_bytes
            for spec in self.specs
        )


def plan_messages(plan: TransferPlan) -> List[MessageSpec]:
    """Group transfer specs into framed messages exactly as the RPC layer sends them.

    Each RPC call contributes one request message and one response message,
    so the total is ``2 * rpc_calls_per_forward``.  Bundling matches the
    deployed tee_server/gpu_worker protocol, keeping header-byte accounting
    faithful to the wire.
    """
    by_name = {spec.name: spec for spec in plan.specs}
    messages: List[MessageSpec] = []

    messages.append(
        MessageSpec(
            "init_request",
            DIRECTION_GPU_TO_TEE,
            (by_name["token_ids"], by_name["position_ids"], by_name["attention_mask"]),
        )
    )
    init_response = [by_name["init_h_enc"]]
    init_response.extend(
        spec for spec in plan.specs if spec.scope == SCOPE_REQUEST_ONCE
    )
    messages.append(
        MessageSpec("init_request", DIRECTION_TEE_TO_GPU, tuple(init_response))
    )

    for layer_idx in range(1, plan.num_hidden_layers):
        prefix = "layer%d_" % layer_idx
        messages.append(
            MessageSpec(
                prefix + "rmsnorm_attn_v4",
                DIRECTION_GPU_TO_TEE,
                (by_name[prefix + "h_enc"],),
            )
        )
        messages.append(
            MessageSpec(
                prefix + "rmsnorm_attn_v4",
                DIRECTION_TEE_TO_GPU,
                (by_name[prefix + "h_norm_perm"], by_name[prefix + "r_mlp"]),
            )
        )
        messages.append(
            MessageSpec(
                prefix + "tee_mlp_with_residual",
                DIRECTION_GPU_TO_TEE,
                (by_name[prefix + "attn_out"],),
            )
        )
        messages.append(
            MessageSpec(
                prefix + "tee_mlp_with_residual",
                DIRECTION_TEE_TO_GPU,
                (by_name[prefix + "h_norm_mlp"],),
            )
        )

    messages.append(
        MessageSpec(
            "finalize", DIRECTION_GPU_TO_TEE, (by_name["finalize_h_enc"],)
        )
    )
    messages.append(
        MessageSpec(
            "finalize", DIRECTION_TEE_TO_GPU, (by_name["finalize_logits"],)
        )
    )

    expected = 2 * plan.rpc_calls_per_forward
    if len(messages) != expected:
        raise RuntimeError(
            "message grouping produced %d messages, expected %d"
            % (len(messages), expected)
        )
    return messages


def _make_tensor(shape: Sequence[int], dtype: str, torch_module: Any, device: str) -> Any:
    if dtype == "int64":
        return torch_module.zeros(tuple(shape), dtype=torch_module.int64, device=device)
    return torch_module.zeros(tuple(shape), dtype=getattr(torch_module, dtype), device=device)


def _receiver(sock: socket.socket, expected: int, payloads: "Queue[bytes]") -> None:
    for _ in range(expected):
        payloads.put(recv_msg(sock))


@dataclass
class LoopbackSample:
    name: str
    direction: str
    payload_bytes: int
    serialize_us: float
    socket_send_us: float
    deserialize_us: float
    host_to_device_us: Optional[float]
    repetition: int


def bench_loopback(
    plan: TransferPlan,
    *,
    repeats: int = 5,
    device: str = "cpu",
    torch_module: Any = None,
) -> Tuple[List[LoopbackSample], Dict[str, Any]]:
    """Measure handling overhead over a loopback TCP socketpair.

    Serialization cost includes any GPU->host copy performed by the RPC
    serializer.  ``socket_send_us`` covers framed loopback transport; the
    receiver thread drains messages without its own timing because loopback
    delivery is synchronous with the sender.  ``host_to_device_us`` is the
    receiver-side device copy and is only populated when ``device`` is a
    CUDA device.
    """
    if torch_module is None:
        import torch as torch_module  # type: ignore
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    tensors = {
        spec.name: _make_tensor(spec.shape, spec.dtype, torch_module, device)
        for spec in plan.specs
    }
    messages = plan_messages(plan)
    samples: List[LoopbackSample] = []
    stats = RpcByteStats()
    previous = set_rpc_stats(stats)
    try:
        for repetition in range(repeats):
            local_sock, remote_sock = socket.socketpair()
            payloads: "Queue[bytes]" = Queue()
            thread = threading.Thread(
                target=_receiver,
                args=(remote_sock, len(messages), payloads),
                daemon=True,
            )
            thread.start()
            for message in messages:
                payload = tuple(tensors[spec.name] for spec in message.specs)
                started = time.perf_counter()
                data = serialize(payload)
                serialized_at = time.perf_counter()
                send_msg(local_sock, data)
                sent_at = time.perf_counter()
                samples.append(
                    _partial_sample(
                        message,
                        serialize_us=(serialized_at - started) * 1e6,
                        socket_send_us=(sent_at - serialized_at) * 1e6,
                        repetition=repetition,
                    )
                )
            thread.join()
            local_sock.close()
            remote_sock.close()
            received = [payloads.get() for _ in range(len(messages))]
            for index, message in enumerate(messages):
                started = time.perf_counter()
                restored = deserialize(received[index])
                deserialized_at = time.perf_counter()
                host_to_device_us: Optional[float] = None
                if device != "cpu":
                    for tensor in restored:
                        tensor.to(device)
                    if torch_module.cuda.is_available():
                        torch_module.cuda.synchronize()
                    host_to_device_us = (time.perf_counter() - deserialized_at) * 1e6
                sample = samples[index + repetition * len(messages)]
                sample.deserialize_us = (deserialized_at - started) * 1e6
                sample.host_to_device_us = host_to_device_us
                for spec, tensor in zip(message.specs, restored):
                    if not torch_module.equal(
                        tensor.to("cpu"), tensors[spec.name].to("cpu")
                    ):
                        raise RuntimeError(
                            "loopback roundtrip corrupted message %r" % message.call
                        )
                del restored
    finally:
        set_rpc_stats(previous)
    wire_stats = stats.snapshot()
    expected_wire = plan.wire_bytes() * repeats
    if wire_stats["tx_bytes"] != expected_wire:
        raise RuntimeError(
            "wire byte accounting mismatch: %d != %d"
            % (wire_stats["tx_bytes"], expected_wire)
        )
    return samples, wire_stats


def _partial_sample(
    message: MessageSpec,
    *,
    serialize_us: float,
    socket_send_us: float,
    repetition: int,
) -> LoopbackSample:
    return LoopbackSample(
        name=message.call,
        direction=message.direction,
        payload_bytes=message.payload_bytes,
        serialize_us=serialize_us,
        socket_send_us=socket_send_us,
        deserialize_us=0.0,
        host_to_device_us=None,
        repetition=repetition,
    )


def summarize_loopback(samples: Sequence[LoopbackSample]) -> Dict[str, Dict[str, float]]:
    """Per-message medians over repetitions, keyed by ``call|direction``."""
    grouped: Dict[str, List[LoopbackSample]] = {}
    for sample in samples:
        grouped.setdefault("%s|%s" % (sample.name, sample.direction), []).append(sample)
    output: Dict[str, Dict[str, float]] = {}
    for key, members in grouped.items():
        h2d = [m.host_to_device_us for m in members if m.host_to_device_us is not None]
        output[key] = {
            "call": members[0].name,
            "direction": members[0].direction,
            "payload_bytes": members[0].payload_bytes,
            "serialize_median_us": statistics.median(m.serialize_us for m in members),
            "socket_send_median_us": statistics.median(m.socket_send_us for m in members),
            "deserialize_median_us": statistics.median(m.deserialize_us for m in members),
            "handling_median_us": statistics.median(
                m.serialize_us + m.socket_send_us + m.deserialize_us for m in members
            ),
            "host_to_device_median_us": statistics.median(h2d) if h2d else 0.0,
            "repetitions": len(members),
        }
    return output
