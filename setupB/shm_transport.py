"""
Same-host shared-memory + CUDA IPC transport for LOTUS TEE RPC.

Replaces the TCP+CPU-staging path in tensor_rpc.py for the 5xA40 testbed.
Selected at runtime via env: LOTUS_TRANSPORT=shm

Design (see distri/README.md "Optimization scope"):
  - Control plane: POSIX shm (mmap'd file in /dev/shm), 64-byte Cmd / 32-byte
    Result slots in a ring queue. Producer bumps head, consumer bumps tail,
    futex on the head address provides blocking wake (Option B).
  - Data plane: CUDA IPC. Each Slave pre-allocates a pair of ring-of-buffers
    on its own GPU (one upload, one download), exports IPC handles to the
    Master at handshake time. Master peer-copies upload-slot into cuda:0
    before running RMSNorm (Option A), then peer-writes the result back into
    the Slave's download slot.

Method dispatch is by integer enum (Method.*), not method name string.
Per-request state mux is OUT OF SCOPE for this commit; the handler is invoked
under a single shared state, matching today's tensor_rpc.py RPCServer behavior.

Linux-only. Raises OSError on other platforms with a helpful message.
"""

from __future__ import annotations

import ctypes
import dataclasses
import enum
import errno
import logging
import mmap
import os
import platform
import socket
import struct
import sys
import threading
import time
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


# ============================================================================
# CUDA_VISIBLE_DEVICES namespace helpers
# ============================================================================
# Each process sees its CUDA devices under its OWN CUDA_VISIBLE_DEVICES (CVD)
# masking. Master and slave run with different masks, so a "cuda:N" string in
# one process refers to a different physical GPU in the other. The handshake
# protocol therefore transmits PHYSICAL GPU ids (post-CVD-resolved); each side
# converts between physical and its-own-logical via these helpers.

def _parse_cvd() -> list:
    """Return list of physical GPU ids visible to this process, in CVD order.

    Empty list ⇒ env unset ⇒ all GPUs visible by their natural index.
    Non-int tokens (UUIDs etc.) are skipped — LOTUS scripts use int ids.
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not cvd:
        return []
    out = []
    for tok in cvd.split(","):
        tok = tok.strip()
        if tok.lstrip("-").isdigit():
            out.append(int(tok))
    return out


def logical_to_physical(logical: int) -> int:
    """Map this process's `cuda:logical` to the underlying physical GPU id.

    Returns the input unchanged if CVD is unset (1:1 mapping).
    """
    cvd = _parse_cvd()
    if not cvd:
        return logical
    if 0 <= logical < len(cvd):
        return cvd[logical]
    return logical


def physical_to_logical(phys: int) -> Optional[int]:
    """Map physical GPU id to this process's local cuda:logical, or None.

    Returns None if `phys` isn't in this process's CVD — i.e. we cannot
    address that GPU at all, so P2P from/to it is impossible.
    """
    cvd = _parse_cvd()
    if not cvd:
        return phys  # all GPUs visible
    if phys in cvd:
        return cvd.index(phys)
    return None


# ============================================================================
# Platform / futex
# ============================================================================
#
# On Linux: futex_wait / futex_wake go through the SYS_futex syscall (~1us
#   wake latency, CPU 0% while blocked — the Option B choice).
# On other OSes (macOS dev box, CI): they degrade to a polling fallback so
#   single-process unit tests on the ring queues still pass. The shm
#   transport is NOT intended for production on macOS; the polling path is
#   correctness-only, not performance.

_IS_LINUX = (platform.system() == "Linux")

# IMPORTANT: do NOT use FUTEX_PRIVATE_FLAG (0x80) — that flag literally tells
# the kernel "this futex is single-process", so wake-ups are keyed by
# (mm_struct, virt_addr) and never cross processes. The cmd/res rings live in
# shm shared between the Slave (producer) and Master (consumer), so wake must
# be cross-process. Drop the PRIVATE flag → kernel keys by (inode, offset),
# which matches the shm mapping in both processes.
#
# Symptom of the old code: handshake OK, then the first call hangs forever in
# res_ring.pop_blocking() (no timeout → futex_wait never wakes). cmd_ring's
# 500ms timeout had been silently rescuing the producer→consumer direction.
_FUTEX_WAIT = 0                      # FUTEX_WAIT (shared)
_FUTEX_WAKE = 1                      # FUTEX_WAKE (shared)


def _require_linux(feature: str) -> None:
    if not _IS_LINUX:
        raise OSError(
            f"{feature} requires Linux (current: {platform.system()}). "
            f"shm transport is intended for the 5xA40 deployment box; "
            f"use LOTUS_TRANSPORT=tcp for local development on macOS/Windows."
        )


def _futex_sysno() -> int:
    """Return SYS_futex for the current Linux arch."""
    m = platform.machine()
    if m == "x86_64":
        return 202
    if m == "aarch64":
        return 422
    raise NotImplementedError(f"SYS_futex unknown for arch {m!r}")


_LIBC: Optional[ctypes.CDLL] = None
_SYSNO: Optional[int] = None


def _libc_syscall() -> tuple[ctypes.CDLL, int]:
    global _LIBC, _SYSNO
    if _LIBC is None:
        if not _IS_LINUX:
            raise OSError("_libc_syscall is Linux-only")
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
        _LIBC.syscall.restype = ctypes.c_long
        _SYSNO = _futex_sysno()
    return _LIBC, _SYSNO  # type: ignore[return-value]


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


def futex_wait(addr: int, expected: int, timeout_ns: Optional[int] = None) -> int:
    """Block until *(u32*)addr != expected (or timeout).

    Linux: SYS_futex. Other OSes: polling fallback (poll every 1ms).

    Returns:
      0          on wake / value change
      -EAGAIN    if value already differed at entry (Linux only)
      -ETIMEDOUT on timeout
      -errno     on other errors
    """
    if not _IS_LINUX:
        # Polling fallback: check value, sleep, repeat. Resolution ~1ms.
        deadline = None
        if timeout_ns is not None:
            deadline = time.monotonic() + timeout_ns / 1e9
        while True:
            cur = ctypes.c_uint32.from_address(addr).value
            if cur != expected:
                return 0
            if deadline is not None and time.monotonic() >= deadline:
                return -errno.ETIMEDOUT
            time.sleep(0.001)

    libc, sysno = _libc_syscall()
    if timeout_ns is None:
        ts_ptr = None
    else:
        ts = _Timespec(timeout_ns // 1_000_000_000, timeout_ns % 1_000_000_000)
        ts_ptr = ctypes.byref(ts)
    rc = libc.syscall(
        sysno, ctypes.c_void_p(addr), _FUTEX_WAIT,
        ctypes.c_uint32(expected), ts_ptr, None, 0,
    )
    if rc < 0:
        return -ctypes.get_errno()
    return 0


def futex_wake(addr: int, n: int = 1) -> int:
    """Wake up to n waiters on (u32*)addr. Returns number woken (>=0) or -errno.

    On non-Linux platforms this is a no-op (waiters use polling instead).
    """
    if not _IS_LINUX:
        return 0
    libc, sysno = _libc_syscall()
    rc = libc.syscall(
        sysno, ctypes.c_void_p(addr), _FUTEX_WAKE,
        ctypes.c_int(n), None, None, 0,
    )
    if rc < 0:
        return -ctypes.get_errno()
    return int(rc)


# ============================================================================
# Method enum (must stay stable across processes / versions)
# ============================================================================

class Method(enum.IntEnum):
    # Stateless metadata
    GET_METADATA = 1
    GET_CONFIG_DICT = 2

    # Request lifecycle
    INIT_REQUEST = 10
    CLEAR_REQUEST_STATE = 11
    RESET_KV_CACHE = 12
    FINALIZE = 13

    # Per-layer ops (v4 fused path is what Qwen3/LLaMA3 use today)
    RMSNORM_ATTN_V4 = 20
    TEE_MLP_V4_FUSED = 21
    TEE_ADD_RESIDUAL_AND_RMSNORM_V4 = 22
    ATTENTION_PAIR = 23
    TEE_MLP_MASKED = 24

    # Legacy non-fused (kept for parity)
    RMSNORM_ATTN = 30
    TEE_MLP_INPUT = 31
    TEE_MLP_WITH_RESIDUAL = 32

    # Column-streaming variants (LOTUS_TP_MODE=columnstream, see
    # docs/COLUMN_STREAMING_DESIGN.md). Each TP rank submits its own
    # [B,N,d/tp] column slice; Master streams sum_sq accumulation and
    # fans normalized slices back per-rank.
    RMSNORM_ATTN_V5_COLUMNSTREAM = 40
    TEE_MLP_V5_COLUMNSTREAM = 41
    TEE_ADD_RESIDUAL_AND_RMSNORM_V5_COLUMNSTREAM = 42


_METHOD_TO_HANDLER_NAME = {
    Method.GET_METADATA: "get_metadata",
    Method.GET_CONFIG_DICT: "get_config_dict",
    Method.INIT_REQUEST: "init_request",
    Method.CLEAR_REQUEST_STATE: "clear_request_state",
    Method.RESET_KV_CACHE: "reset_kv_cache",
    Method.FINALIZE: "finalize",
    Method.ATTENTION_PAIR: "attention_pair",
    Method.TEE_MLP_MASKED: "tee_mlp_masked",
    Method.RMSNORM_ATTN_V4: "rmsnorm_attn_v4",
    Method.TEE_MLP_V4_FUSED: "tee_mlp_v4_fused",
    Method.TEE_ADD_RESIDUAL_AND_RMSNORM_V4: "tee_add_residual_and_rmsnorm_v4",
    Method.RMSNORM_ATTN: "rmsnorm_attn",
    Method.TEE_MLP_INPUT: "tee_mlp_input",
    Method.TEE_MLP_WITH_RESIDUAL: "tee_mlp_with_residual",
    Method.RMSNORM_ATTN_V5_COLUMNSTREAM: "rmsnorm_attn_v5_columnstream",
    Method.TEE_MLP_V5_COLUMNSTREAM: "tee_mlp_v5_columnstream",
    Method.TEE_ADD_RESIDUAL_AND_RMSNORM_V5_COLUMNSTREAM:
        "tee_add_residual_and_rmsnorm_v5_columnstream",
}

_COLUMNSTREAM_METHODS = frozenset((
    Method.RMSNORM_ATTN_V5_COLUMNSTREAM,
    Method.TEE_MLP_V5_COLUMNSTREAM,
    Method.TEE_ADD_RESIDUAL_AND_RMSNORM_V5_COLUMNSTREAM,
))

_CS_METHOD_NAME_TO_ENUM = {
    "rmsnorm_attn_v5_columnstream": Method.RMSNORM_ATTN_V5_COLUMNSTREAM,
    "tee_mlp_v5_columnstream": Method.TEE_MLP_V5_COLUMNSTREAM,
    "tee_add_residual_and_rmsnorm_v5_columnstream":
        Method.TEE_ADD_RESIDUAL_AND_RMSNORM_V5_COLUMNSTREAM,
}


_DTYPE_TO_ID = {
    torch.float32: 0, torch.float64: 1, torch.float16: 2,
    torch.bfloat16: 3, torch.int32: 4, torch.int64: 5,
    torch.int16: 6, torch.int8: 7, torch.uint8: 8, torch.bool: 9,
}
_ID_TO_DTYPE = {v: k for k, v in _DTYPE_TO_ID.items()}


# ============================================================================
# Slot layouts
# ============================================================================
#
# CmdSlot (Slave -> Master), 64 bytes:
#   <I:seq>        4   monotonic per-ring sequence (= push index)
#   <B:method>     1   Method enum
#   <B:dtype>      1
#   <H:layer>      2
#   <Q:req_id>     8   per-request identifier
#   <H:up_slot>    2   payload ring slot index for input tensor (0..PAYLOAD_RING-1)
#   <H:down_slot>  2   payload ring slot for response (= up_slot by convention)
#   <B:ndim>       1
#   <B:flags>      1   bit 0: has_aux_int (use aux_i64 field)
#   <i:aux_i32>    4   small scalar arg (e.g. layer_idx duplicate, sigma id, etc.)
#   <q:aux_i64>    8   small scalar arg (e.g. logits_to_keep)
#   <6I:shape>    24   up to 6 dims (B, N, d, ...)
#   pad           8   total 64

CMD_FMT = "<I B B H Q H H B B i q 6I 6x"
CMD_SIZE = struct.calcsize(CMD_FMT)
assert CMD_SIZE == 64, f"CmdSlot must be 64 bytes, got {CMD_SIZE}"

# flags bits (CmdSlot.flags, see SPEC_IPC_MULTICAST.md §2.1)
HAS_AUX_INT_BIT = 1 << 0
MULTICAST_BIT = 1 << 1
# COLUMNSTREAM_BIT marks a per-rank column-slice submit for the v5 streaming
# TEE protocol (docs/COLUMN_STREAMING_DESIGN.md). When set, aux_i32 encodes
# `rank | (tp<<8)` so the server-side coordinator can mux tp arrivals before
# finalizing RMSNorm and fanning slices back per-rank. Mutually exclusive with
# MULTICAST_BIT — a single cmd is either a multicast (rank-0 → all) or a
# columnstream ingress (rank-k → master).
COLUMNSTREAM_BIT = 1 << 2

# ResultSlot (Master -> Slave), 64 bytes:
#   <I:seq>        4   echoes Cmd.seq
#   <I:status>     4   0=ok, nonzero=error code; error text in shm_error region
#   <Q:req_id>     8
#   <H:down_slot>  2
#   <B:ndim>       1
#   <B:dtype>      1
#   <H:err_len>    2   length of error message in shm_error[seq%N]
#   <6I:shape>    24   output tensor shape (cleared if no tensor)
#   pad          18

RES_FMT = "<I I Q H B B H 6I 18x"
RES_SIZE = struct.calcsize(RES_FMT)
assert RES_SIZE == 64, f"ResSlot must be 64 bytes, got {RES_SIZE}"


# ============================================================================
# Shm-backed file (mmap of /dev/shm/lotus-*)
# ============================================================================

class ShmFile:
    """A mmap'd file under /dev/shm, sized at creation, shared MAP_SHARED."""

    def __init__(self, path: str, size: int, create: bool):
        self.path = path
        self._created = create
        if create:
            # truncate to size; zero out
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, size)
                self.size = size
            except Exception:
                os.close(fd)
                raise
        else:
            fd = os.open(path, os.O_RDWR)
            self.size = os.fstat(fd).st_size

        self.fd = fd
        self.mm = mmap.mmap(fd, self.size, mmap.MAP_SHARED,
                            mmap.PROT_READ | mmap.PROT_WRITE)

        # Anchor a ctypes object on the mmap so we can take its address.
        self._anchor = (ctypes.c_char * self.size).from_buffer(self.mm)
        self.base_addr = ctypes.addressof(self._anchor)

    def addr_at(self, offset: int) -> int:
        return self.base_addr + offset

    def write_at(self, offset: int, data: bytes) -> None:
        self.mm[offset:offset + len(data)] = data

    def read_at(self, offset: int, n: int) -> bytes:
        return bytes(self.mm[offset:offset + n])

    def close(self) -> None:
        # Drop anchor BEFORE closing mmap (ctypes holds a memoryview).
        self._anchor = None  # type: ignore[assignment]
        try:
            self.mm.close()
        finally:
            os.close(self.fd)

    def unlink(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        if self._created:
            self.unlink()


# ============================================================================
# Ring queues
# ============================================================================
#
# Layout per ring:
#   [0:4]   head (u32, written by producer; futex address)
#   [4:8]   tail (u32, written by consumer)
#   [8:12]  closed flag (u32) — 1 means producer disconnected
#   [12:64] padding (cacheline isolate; total 64 bytes header)
#   [64:64+SLOT_SIZE*N] slots

RING_HEADER_SIZE = 64
PAYLOAD_RING_SIZE = 8         # number of slots in the GPU payload ring
CMD_RING_SLOTS = 64           # outstanding cmds per Slave connection


# ============================================================================
# Multicast sideband (SPEC_IPC_MULTICAST.md §2.2 + §11.1)
# ============================================================================
#
# Per-conn sideband shm at /dev/shm/lotus-mcast-<conn_id>. Layout:
#   [0:4]   slot_count (u32, == CMD_RING_SLOTS)
#   [4:8]   max_dst (u32, >= max TP)
#   [8:12]  handle_record_size (u32)
#   [12:64] padding
#   [64 + slot * (HEADER_SIZE + max_dst * HANDLE_RECORD_SIZE) ...] per-slot block
#
# Per-slot block:
#   HEADER (16 bytes): <I:num_dst><I:my_conn_id><8s:reserved>
#   then num_dst * HANDLE_RECORD bytes (the rest is unused for this slot)
#
# HANDLE_RECORD layout (§11.1 revised — see deviation note below).
# Spec §11.1 quotes "192 B" but inserting sibling_conn_id pushes the natural
# layout to ~197B; we round up to a fixed 200B with explicit pad and reflect
# the size in the sideband header. (Spec deviation flagged in PR.)

MCAST_SIDEBAND_HEADER_SIZE = 64
MCAST_SLOT_HEADER_FMT = "<I I 8s"
MCAST_SLOT_HEADER_SIZE = struct.calcsize(MCAST_SLOT_HEADER_FMT)
assert MCAST_SLOT_HEADER_SIZE == 16

# device, sibling_conn_id, handle_len, handle[64], storage_size, storage_offset,
# view_size, rch_len, rch[64], rch_off, eh_len, eh[64], event_sync, pad(3)
# eh is 64B not 16B because cudaIpcEventHandle_t is 64 bytes — the 16B from
# spec §11.1 truncates real PyTorch CUDA event handles and causes
# cudaErrorInvalidValue on master's cudaIpcOpenMemHandle (smoke 2026-06-22).
HANDLE_RECORD_FMT = "<i I I 64s Q Q Q I 64s Q I 64s ? 3x"
HANDLE_RECORD_SIZE = struct.calcsize(HANDLE_RECORD_FMT)
assert HANDLE_RECORD_SIZE == 248, f"HandleRecord size = {HANDLE_RECORD_SIZE}"

DEFAULT_MAX_DST = 8


def _multicast_enabled() -> bool:
    """LOTUS_MULTICAST gates the T1.A4 v1.1 multicast path.

    Default flipped to "0" after the 2026-06-22 smoke gate identified
    a structural design gap: master cannot open IPC handles for arbitrary
    slave GPUs (its P2P matrix is per-conn lazy, and slave-side physical
    id reporting collapses under vLLM's shared CVD across workers). The
    code stays in tree as a Phase 4 revival point but is disabled by
    default. See distri/docs/SPEC_IPC_MULTICAST_V2.md + the T1.A4
    incident postmortem in EXECUTION_PLAN_A_SERIES.md for full context.
    Set LOTUS_MULTICAST=1 explicitly to re-enable.
    """
    return os.environ.get("LOTUS_MULTICAST", "0").lower() not in ("0", "false", "no")


def _mcast_slot_stride(max_dst: int) -> int:
    return MCAST_SLOT_HEADER_SIZE + max_dst * HANDLE_RECORD_SIZE


def mcast_sideband_size(
    slot_count: int = CMD_RING_SLOTS, max_dst: int = DEFAULT_MAX_DST,
) -> int:
    return MCAST_SIDEBAND_HEADER_SIZE + slot_count * _mcast_slot_stride(max_dst)


def pack_handle_record(
    device: int, sibling_conn_id: int, handle: bytes,
    storage_size: int, storage_offset: int, view_size: int,
    ref_counter_handle: bytes, ref_counter_offset: int,
    event_handle: bytes, event_sync_required: bool,
) -> bytes:
    """Pack one HandleRecord per SPEC §11.1.

    Truncates / zero-pads variable-length handles to their fixed slots.
    """
    h_buf = (handle + b"\x00" * 64)[:64]
    rch_buf = (ref_counter_handle + b"\x00" * 64)[:64]
    eh_buf = (event_handle + b"\x00" * 64)[:64]
    return struct.pack(
        HANDLE_RECORD_FMT,
        int(device), int(sibling_conn_id) & 0xFFFFFFFF, len(handle), h_buf,
        int(storage_size), int(storage_offset), int(view_size),
        len(ref_counter_handle), rch_buf, int(ref_counter_offset),
        len(event_handle), eh_buf, bool(event_sync_required),
    )


def unpack_handle_record(buf: bytes, offset: int = 0) -> dict:
    """Inverse of pack_handle_record. Returns dict with sibling_conn_id + IpcHandle fields."""
    (device, sibling_conn_id, hlen, h_buf, ssize, soff, vsize,
     rclen, rch_buf, rco, elen, eh_buf, esync) = struct.unpack_from(
        HANDLE_RECORD_FMT, buf, offset,
    )
    return {
        "device": device,
        "sibling_conn_id": sibling_conn_id,
        "handle": bytes(h_buf[:hlen]),
        "storage_size": ssize,
        "storage_offset": soff,
        "view_size": vsize,
        "ref_counter_handle": bytes(rch_buf[:rclen]),
        "ref_counter_offset": rco,
        "event_handle": bytes(eh_buf[:elen]),
        "event_sync_required": esync,
    }


class _RingHeader:
    """Helper: typed accessors into the 64-byte ring header."""

    def __init__(self, shm: ShmFile, base_offset: int):
        self._addr = shm.addr_at(base_offset)
        self._head = ctypes.c_uint32.from_address(self._addr)
        self._tail = ctypes.c_uint32.from_address(self._addr + 4)
        self._closed = ctypes.c_uint32.from_address(self._addr + 8)

    @property
    def head_addr(self) -> int:
        return self._addr

    def head(self) -> int:
        return self._head.value

    def tail(self) -> int:
        return self._tail.value

    def closed(self) -> int:
        return self._closed.value

    def set_head(self, v: int) -> None:
        self._head.value = v

    def set_tail(self, v: int) -> None:
        self._tail.value = v

    def set_closed(self, v: int) -> None:
        self._closed.value = v


class CmdRing:
    """SPSC ring of CmdSlot. Producer (Slave) writes head, consumer (Master)
    bumps tail. Push spins on full; pop blocks on empty via futex_wait(head)."""

    SLOT_SIZE = CMD_SIZE

    def __init__(self, shm: ShmFile, slot_count: int = CMD_RING_SLOTS):
        self.shm = shm
        self.slot_count = slot_count
        self.hdr = _RingHeader(shm, 0)
        self._slots_offset = RING_HEADER_SIZE

    @staticmethod
    def size_for(slot_count: int = CMD_RING_SLOTS) -> int:
        return RING_HEADER_SIZE + CMD_SIZE * slot_count

    def push(
        self, method: int, layer: int, req_id: int,
        up_slot: int, down_slot: int, dtype_id: int,
        shape: tuple, aux_i32: int = 0, aux_i64: int = 0, flags: int = 0,
    ) -> int:
        head = self.hdr.head()
        while head - self.hdr.tail() >= self.slot_count:
            # back-pressure: ring full, brief yield then re-check
            time.sleep(0)
        slot_idx = head % self.slot_count
        ndim = len(shape)
        if ndim > 6:
            raise ValueError(f"shape ndim={ndim} > 6")
        shape_padded = list(shape) + [0] * (6 - ndim)
        slot_off = self._slots_offset + slot_idx * CMD_SIZE
        packed = struct.pack(
            CMD_FMT, head, method, dtype_id, layer, req_id,
            up_slot, down_slot, ndim, flags, aux_i32, aux_i64,
            *shape_padded,
        )
        self.shm.write_at(slot_off, packed)
        # publish
        self.hdr.set_head(head + 1)
        futex_wake(self.hdr.head_addr, 1)
        return head

    def pop_blocking(self, timeout_ns: Optional[int] = None) -> Optional[dict]:
        """Block until cmd available. Returns None if ring closed."""
        while True:
            head = self.hdr.head()
            tail = self.hdr.tail()
            if head != tail:
                break
            if self.hdr.closed():
                return None
            rc = futex_wait(self.hdr.head_addr, head, timeout_ns)
            if rc == -errno.ETIMEDOUT:
                return None
            # rc may be -EAGAIN (value already changed) or 0 (wake) — both fine, loop
        slot_idx = tail % self.slot_count
        slot_off = self._slots_offset + slot_idx * CMD_SIZE
        raw = self.shm.read_at(slot_off, CMD_SIZE)
        (seq, method, dtype_id, layer, req_id, up_slot, down_slot,
         ndim, flags, aux_i32, aux_i64,
         *shape_raw) = struct.unpack(CMD_FMT, raw)
        shape = tuple(shape_raw[:ndim])
        self.hdr.set_tail(tail + 1)
        return {
            "seq": seq, "method": method, "dtype_id": dtype_id,
            "layer": layer, "req_id": req_id,
            "up_slot": up_slot, "down_slot": down_slot,
            "ndim": ndim, "flags": flags,
            "aux_i32": aux_i32, "aux_i64": aux_i64,
            "shape": shape,
        }

    def close(self) -> None:
        self.hdr.set_closed(1)
        futex_wake(self.hdr.head_addr, 1)


class ResRing:
    """SPSC ring of ResultSlot. Producer (Master) writes head, consumer (Slave)
    bumps tail. Symmetric to CmdRing."""

    SLOT_SIZE = RES_SIZE

    def __init__(self, shm: ShmFile, slot_count: int = CMD_RING_SLOTS):
        self.shm = shm
        self.slot_count = slot_count
        self.hdr = _RingHeader(shm, 0)
        self._slots_offset = RING_HEADER_SIZE

    @staticmethod
    def size_for(slot_count: int = CMD_RING_SLOTS) -> int:
        return RING_HEADER_SIZE + RES_SIZE * slot_count

    def push(
        self, seq: int, status: int, req_id: int, down_slot: int,
        dtype_id: int, shape: tuple, err_len: int = 0,
    ) -> int:
        head = self.hdr.head()
        while head - self.hdr.tail() >= self.slot_count:
            time.sleep(0)
        slot_idx = head % self.slot_count
        ndim = len(shape)
        if ndim > 6:
            raise ValueError(f"shape ndim={ndim} > 6")
        shape_padded = list(shape) + [0] * (6 - ndim)
        slot_off = self._slots_offset + slot_idx * RES_SIZE
        packed = struct.pack(
            RES_FMT, seq, status, req_id, down_slot, ndim, dtype_id, err_len,
            *shape_padded,
        )
        self.shm.write_at(slot_off, packed)
        self.hdr.set_head(head + 1)
        futex_wake(self.hdr.head_addr, 1)
        return head

    def pop_blocking(self, timeout_ns: Optional[int] = None) -> Optional[dict]:
        while True:
            head = self.hdr.head()
            tail = self.hdr.tail()
            if head != tail:
                break
            if self.hdr.closed():
                return None
            rc = futex_wait(self.hdr.head_addr, head, timeout_ns)
            if rc == -errno.ETIMEDOUT:
                return None
        slot_idx = tail % self.slot_count
        slot_off = self._slots_offset + slot_idx * RES_SIZE
        raw = self.shm.read_at(slot_off, RES_SIZE)
        (seq, status, req_id, down_slot, ndim, dtype_id, err_len,
         *shape_raw) = struct.unpack(RES_FMT, raw)
        shape = tuple(shape_raw[:ndim])
        self.hdr.set_tail(tail + 1)
        return {
            "seq": seq, "status": status, "req_id": req_id,
            "down_slot": down_slot, "dtype_id": dtype_id,
            "ndim": ndim, "err_len": err_len, "shape": shape,
        }

    def close(self) -> None:
        self.hdr.set_closed(1)
        futex_wake(self.hdr.head_addr, 1)


# ============================================================================
# CUDA IPC payload ring (data plane)
# ============================================================================
#
# Each Slave worker pre-allocates two payload rings on its own GPU:
#   - up_ring:   Slave writes input tensors here, Master peer-reads
#   - down_ring: Master peer-writes results here, Slave reads
#
# IPC handles for these rings are exchanged ONCE at handshake. Master
# rebuilds them as torch tensors via the standard PyTorch cuda-IPC API
# (UntypedStorage._new_shared_cuda / _share_cuda_).

DEFAULT_PAYLOAD_SLOT_BYTES = int(
    os.environ.get("LOTUS_PAYLOAD_SLOT_MB", "64")
) * 1024 * 1024


@dataclasses.dataclass
class IpcHandle:
    """Serializable bundle to rebuild a cuda tensor in a peer process."""
    device: int
    handle: bytes
    size: int
    offset: int
    view_size: int
    ref_counter_handle: bytes
    ref_counter_offset: int
    event_handle: bytes
    event_sync_required: bool

    def to_bytes(self) -> bytes:
        return struct.pack(
            "<i I", self.device, len(self.handle)
        ) + self.handle + struct.pack(
            "<Q Q Q", self.size, self.offset, self.view_size,
        ) + struct.pack("<I", len(self.ref_counter_handle)) + self.ref_counter_handle + struct.pack(
            "<Q", self.ref_counter_offset,
        ) + struct.pack("<I", len(self.event_handle)) + self.event_handle + struct.pack(
            "<?", self.event_sync_required,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> tuple["IpcHandle", int]:
        o = 0
        device, hlen = struct.unpack_from("<i I", buf, o); o += 8
        handle = buf[o:o + hlen]; o += hlen
        size, offset, view_size = struct.unpack_from("<Q Q Q", buf, o); o += 24
        (rclen,) = struct.unpack_from("<I", buf, o); o += 4
        rch = buf[o:o + rclen]; o += rclen
        (rco,) = struct.unpack_from("<Q", buf, o); o += 8
        (elen,) = struct.unpack_from("<I", buf, o); o += 4
        eh = buf[o:o + elen]; o += elen
        (esync,) = struct.unpack_from("<?", buf, o); o += 1
        return cls(device, handle, size, offset, view_size, rch, rco, eh, esync), o


def _tensor_to_ipc(t: torch.Tensor) -> IpcHandle:
    """Extract IPC metadata from a cuda tensor. Producer side."""
    if not t.is_cuda:
        raise ValueError("tensor must be on cuda")
    storage = t.untyped_storage()
    meta = storage._share_cuda_()
    # PyTorch's tuple order:
    #   (device, handle, storage_size_bytes, storage_offset_bytes,
    #    ref_counter_handle, ref_counter_offset, event_handle,
    #    event_sync_required)
    device, handle, size, offset, rch, rco, eh, esync = meta
    return IpcHandle(
        device=int(device), handle=bytes(handle), size=int(size),
        offset=int(offset), view_size=int(t.numel() * t.element_size()),
        ref_counter_handle=bytes(rch), ref_counter_offset=int(rco),
        event_handle=bytes(eh), event_sync_required=bool(esync),
    )


def _ipc_to_storage(h: IpcHandle) -> torch.UntypedStorage:
    """Rebuild storage in this process. Consumer side."""
    return torch.UntypedStorage._new_shared_cuda(
        h.device, h.handle, h.size, h.offset,
        h.ref_counter_handle, h.ref_counter_offset,
        h.event_handle, h.event_sync_required,
    )


class PayloadRing:
    """Pre-allocated ring of GPU byte buffers for tensor payload.

    Producer side (Slave): owns the cuda tensors, exports IPC handles.
    Consumer side (Master): rebuilds the tensors via IPC, peer-reads / writes.
    """

    def __init__(self, device: torch.device, slot_count: int = PAYLOAD_RING_SIZE,
                 slot_bytes: int = DEFAULT_PAYLOAD_SLOT_BYTES):
        self.device = device
        self.slot_count = slot_count
        self.slot_bytes = slot_bytes
        # Allocate one big buffer; split logically. Single allocation gives
        # one IPC handle that the consumer rebuilds once.
        self.buffer = torch.zeros(
            slot_count * slot_bytes, dtype=torch.uint8, device=device,
        )
        self._handle: Optional[IpcHandle] = None

    def export_handle(self) -> IpcHandle:
        if self._handle is None:
            self._handle = _tensor_to_ipc(self.buffer)
        return self._handle

    def slot_view(self, slot_idx: int, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
        nbytes = int(torch.empty(0, dtype=dtype).element_size())
        for s in shape:
            nbytes *= s
        if nbytes > self.slot_bytes:
            raise ValueError(
                f"payload {nbytes}B exceeds slot capacity {self.slot_bytes}B; "
                f"increase LOTUS_PAYLOAD_SLOT_MB."
            )
        start = slot_idx * self.slot_bytes
        # Build a view from the uint8 buffer reinterpreted as `dtype`, shaped.
        slot_u8 = self.buffer[start:start + nbytes]
        return slot_u8.view(dtype).view(*shape)


class PayloadRingRemote:
    """Consumer-side wrapper for a PayloadRing exported from another process."""

    def __init__(self, handle: IpcHandle, slot_count: int, slot_bytes: int):
        self.slot_count = slot_count
        self.slot_bytes = slot_bytes
        self._storage = _ipc_to_storage(handle)
        # PyTorch 2.x: torch.empty(0) defaults to CPU; .set_(cuda_storage)
        # now requires the placeholder tensor to live on the same device as
        # the storage. Construct the placeholder on the storage's device
        # (the Slave's GPU, peer-mapped into Master's address space).
        self.buffer = torch.empty(
            0, dtype=torch.uint8, device=self._storage.device,
        ).set_(  # type: ignore[call-arg]
            self._storage, 0,
            [handle.view_size],
        )

    def slot_view(self, slot_idx: int, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
        nbytes = int(torch.empty(0, dtype=dtype).element_size())
        for s in shape:
            nbytes *= s
        if nbytes > self.slot_bytes:
            raise ValueError(f"payload {nbytes}B exceeds slot capacity {self.slot_bytes}B")
        start = slot_idx * self.slot_bytes
        slot_u8 = self.buffer[start:start + nbytes]
        return slot_u8.view(dtype).view(*shape)


# ============================================================================
# Handshake — minimal UDS used ONCE per Slave connection to set up shm + IPC
# ============================================================================
#
# Wire format (length-prefixed records):
#   record := <I:len> <bytes:payload>
# Slave -> Master (HELLO):
#   slave_pid:I, slave_device:i, cmd_ring_path:str, res_ring_path:str,
#   payload_ring_count:I, payload_ring_bytes:Q,
#   up_handle:IpcHandle.to_bytes(), down_handle:IpcHandle.to_bytes(),
#   cs_event_handle_len:I, cs_event_handle:bytes  (column-stream IPC event,
#       64 bytes when the slave creates one; 0-length when the slave is
#       a legacy peer that doesn't speak v5 columnstream)
# Master -> Slave (HELLO_OK):
#   conn_id:I, master_device:i

DEFAULT_HANDSHAKE_SOCK = "/dev/shm/lotus-tee-handshake.sock"


def _send_record(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("<I", len(payload)) + payload)


def _recv_record(sock: socket.socket) -> bytes:
    hdr = _recv_n(sock, 4)
    (n,) = struct.unpack("<I", hdr)
    return _recv_n(sock, n)


def _recv_n(sock: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise ConnectionError(f"socket closed, {remaining} bytes remaining")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _unpack_str(buf: bytes, offset: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<I", buf, offset)
    s = buf[offset + 4:offset + 4 + n].decode("utf-8")
    return s, offset + 4 + n


# ============================================================================
# Server side
# ============================================================================

@dataclasses.dataclass
class _ServerConnState:
    """Per-connection server-side state (SPEC §11.1 _conn_table entry)."""
    conn_id: int
    cmd_ring: "CmdRing"
    res_ring: "ResRing"
    up_ring: "PayloadRingRemote"
    down_ring: "PayloadRingRemote"
    sideband: ShmFile
    max_dst: int
    # Column-streaming cross-process sync event (NVIDIA cudaIpcEventHandle_t).
    # Slave creates an interprocess CUDA event in its OWN process / on its own
    # GPU and ships the 64-byte IPC handle in the handshake. Master imports
    # the handle on the slave's GPU (after CVD remapping) and records it after
    # each per-rank IPC peer-write in `_handle_columnstream`'s fan-out loop.
    # The slave waits on the event before clone()/NCCL — this is the only
    # primitive that establishes cross-process happens-before for IPC bytes.
    # See docs/COLUMN_STREAMING_DESIGN.md "cross-process visibility".
    cs_sync_event: Optional["torch.cuda.Event"] = None
    cs_sync_event_handle: bytes = b""
    cs_event_device_logical: int = -1  # master's local cuda:N for the slave GPU


class ShmRpcServer:
    """Drop-in replacement for tensor_rpc.RPCServer over shm + cuda IPC.

    Threading model:
      - main thread: accept handshakes on UDS, spawn one connection thread
      - per-connection thread: futex_wait on its cmd_ring, dispatch, write res_ring
      - handler invocation: serialized by a per-server RLock (matches today's
        single-state TEEHandler behavior; per-request mux is a follow-up)
    """

    _STATELESS_METHODS = {"get_metadata", "get_config_dict"}

    def __init__(
        self, handler: Any,
        handshake_sock: str = DEFAULT_HANDSHAKE_SOCK,
        master_device: Optional[torch.device] = None,
    ):
        self.handler = handler
        self.handshake_sock = handshake_sock
        if master_device is None:
            master_device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )
        self.master_device = master_device
        self._state_lock = threading.RLock()
        self._next_conn = 0
        self._stop = threading.Event()
        # SPEC §11.1: master maintains conn_id → connection state so a
        # multicast dispatcher (rank 0's cmd_ring) can push mirror res records
        # into siblings' res_rings. Populated in _handle_connection.
        self._conn_table: dict = {}
        self._conn_table_lock = threading.Lock()

    def serve(self) -> None:
        _require_linux("ShmRpcServer.serve")
        # remove stale socket
        try:
            os.unlink(self.handshake_sock)
        except FileNotFoundError:
            pass
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(self.handshake_sock)
        sock.listen(128)
        logger.info(
            f"ShmRpcServer listening on {self.handshake_sock} "
            f"(master device={self.master_device})"
        )
        try:
            while not self._stop.is_set():
                client, _ = sock.accept()
                conn_id = self._next_conn
                self._next_conn += 1
                t = threading.Thread(
                    target=self._handle_connection,
                    args=(client, conn_id),
                    name=f"ShmConn-{conn_id}",
                    daemon=True,
                )
                t.start()
        finally:
            sock.close()
            try:
                os.unlink(self.handshake_sock)
            except FileNotFoundError:
                pass

    def stop(self) -> None:
        self._stop.set()

    # --- per-connection ---

    def _handle_connection(self, sock: socket.socket, conn_id: int) -> None:
        cmd_ring_shm = None
        res_ring_shm = None
        sideband_shm = None
        try:
            hello = _recv_record(sock)
            o = 0
            # Wire field is the slave's PHYSICAL GPU id (post-slave-CVD-resolved),
            # not its local logical index — see _parse_cvd at top of this file.
            slave_pid, slave_phys = struct.unpack_from("<I i", hello, o); o += 8
            cmd_ring_path, o = _unpack_str(hello, o)
            res_ring_path, o = _unpack_str(hello, o)
            payload_ring_count, payload_ring_bytes = struct.unpack_from(
                "<I Q", hello, o,
            ); o += 12
            up_handle, consumed = IpcHandle.from_bytes(hello[o:]); o += consumed
            down_handle, consumed = IpcHandle.from_bytes(hello[o:]); o += consumed
            # Column-streaming IPC event handle — appended by v5-capable slaves.
            # Length-prefixed so legacy peers (which don't append this field)
            # silently negotiate to "no event" and fall back to the slow
            # device-wide synchronize path. Currently both sides are
            # co-versioned, but the length prefix future-proofs the wire.
            cs_event_handle = b""
            if o + 4 <= len(hello):
                (cs_elen,) = struct.unpack_from("<I", hello, o); o += 4
                if cs_elen > 0:
                    cs_event_handle = hello[o:o + cs_elen]; o += cs_elen

            # Resolve slave physical → master's own logical index. If master's
            # CVD doesn't include this physical GPU, P2P is impossible and
            # `slave_view.to(master_device)` will fall back to host-bounce.
            slave_logical_in_master = physical_to_logical(slave_phys)

            logger.info(
                f"[conn {conn_id}] hello from pid={slave_pid} "
                f"slave=phys{slave_phys} "
                f"(master sees as cuda:{slave_logical_in_master}); "
                f"cmd_ring={cmd_ring_path} res_ring={res_ring_path} "
                f"payload {payload_ring_count}x{payload_ring_bytes // (1024*1024)}MB"
            )

            # R1 fix (2026-06-15) + namespace fix (2026-06-21): pre-init the
            # master process's CUDA context on the slave's GPU BEFORE we touch
            # IPC-imported storage (Without a ctx on the source device the
            # first `view.to(master_device)` peer copy can deadlock — see
            # probe_ipc_only.py.) The 06-21 fix is to use the master's *own*
            # logical index for the slave's physical GPU; the original code
            # passed the slave's local logical index, which under different
            # CVD masking pointed back at master's own GPU and made
            # set_device + can_device_access_peer degenerate to self-self.
            preinit = os.environ.get("LOTUS_SHM_PREINIT_SLAVE_CTX", "1").lower() \
                not in ("0", "false", "no")
            if (
                preinit
                and slave_logical_in_master is not None
                and torch.cuda.is_available()
            ):
                prev = torch.cuda.current_device()
                try:
                    torch.cuda.set_device(slave_logical_in_master)
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.set_device(prev)
                if (
                    self.master_device.type == "cuda"
                    and self.master_device.index is not None
                ):
                    dst, src = self.master_device.index, slave_logical_in_master
                    master_phys_log = logical_to_physical(dst)
                    try:
                        fwd = torch.cuda.can_device_access_peer(dst, src)
                        rev = torch.cuda.can_device_access_peer(src, dst)
                    except Exception:
                        fwd = rev = None
                    logger.info(
                        f"[conn {conn_id}] ctx ready on master cuda:{src} "
                        f"(=phys{slave_phys}); "
                        f"peer phys{master_phys_log}->phys{slave_phys}="
                        f"{fwd}, rev={rev}"
                    )
                    # Trigger PyTorch's lazy P2P enable: if both directions are
                    # peer-capable, a no-op .to() call will internally call
                    # cudaDeviceEnablePeerAccess so subsequent IPC tensor
                    # transfers go device-to-device instead of through a host
                    # bounce buffer.
                    if fwd:
                        try:
                            _probe = torch.zeros(
                                1, device=f"cuda:{src}", dtype=torch.uint8
                            )
                            _probe.to(self.master_device, copy=True)
                            del _probe
                        except Exception as e:
                            logger.warning(
                                f"[conn {conn_id}] P2P warmup .to() failed: {e}"
                            )
            elif slave_logical_in_master is None:
                logger.warning(
                    f"[conn {conn_id}] slave phys GPU {slave_phys} is NOT in "
                    f"master's CVD ({os.environ.get('CUDA_VISIBLE_DEVICES')!r}); "
                    f"every shm RPC will fall back to host-bounce buffer. "
                    f"Restart master with broader CUDA_VISIBLE_DEVICES to enable P2P."
                )

            # Open shm rings (created by Slave)
            cmd_ring_shm = ShmFile(cmd_ring_path, size=0, create=False)
            res_ring_shm = ShmFile(res_ring_path, size=0, create=False)
            cmd_ring = CmdRing(cmd_ring_shm, slot_count=CMD_RING_SLOTS)
            res_ring = ResRing(res_ring_shm, slot_count=CMD_RING_SLOTS)

            # Rebuild cuda IPC payload rings on master side
            # NB: these tensors live in the Slave's GPU memory, accessed via peer.
            up_ring = PayloadRingRemote(up_handle, payload_ring_count, payload_ring_bytes)
            down_ring = PayloadRingRemote(down_handle, payload_ring_count, payload_ring_bytes)

            # Reply with master's PHYSICAL GPU id (so slave logs it correctly
            # under its own CVD masking). -1 if master TEE is on CPU.
            if (
                self.master_device.type == "cuda"
                and self.master_device.index is not None
            ):
                master_phys = logical_to_physical(self.master_device.index)
            else:
                master_phys = -1

            # SPEC §3.1 + §11.1: create multicast sideband shm and announce it
            # to the slave. One sideband per connection; slot index = seq %
            # slot_count carries (num_dst, my_conn_id, HandleRecord[max_dst]).
            sideband_path = f"/dev/shm/lotus-mcast-{conn_id}"
            sideband_size = mcast_sideband_size(
                slot_count=CMD_RING_SLOTS, max_dst=DEFAULT_MAX_DST,
            )
            sideband_shm = ShmFile(sideband_path, size=sideband_size, create=True)
            # Initialise sideband header.
            sideband_shm.write_at(0, struct.pack(
                "<I I I", CMD_RING_SLOTS, DEFAULT_MAX_DST, HANDLE_RECORD_SIZE,
            ))

            sideband_path_b = sideband_path.encode("utf-8")
            _send_record(sock, (
                struct.pack("<I i", conn_id, master_phys)
                + struct.pack("<I", len(sideband_path_b))
                + sideband_path_b
                + struct.pack("<I", DEFAULT_MAX_DST)
            ))

            # Open the slave's column-streaming sync event on master side.
            # MUST be opened on the SLAVE's GPU (under master's CVD) because
            # the slave's event lives on slave_device — recording it from
            # master's compute device would record an unrelated stream.
            # We've already pre-init'd the ctx on slave_logical_in_master
            # above, so the device is hot.
            cs_sync_event = None
            cs_event_device_logical = -1
            if (
                cs_event_handle
                and slave_logical_in_master is not None
                and torch.cuda.is_available()
            ):
                try:
                    prev = torch.cuda.current_device()
                    try:
                        torch.cuda.set_device(slave_logical_in_master)
                        cs_sync_event = torch.cuda.Event.from_ipc_handle(
                            torch.device(f"cuda:{slave_logical_in_master}"),
                            cs_event_handle,
                        )
                        cs_event_device_logical = slave_logical_in_master
                        logger.info(
                            f"[conn {conn_id}] cs_sync_event imported on "
                            f"cuda:{slave_logical_in_master} (handle "
                            f"hex={cs_event_handle[:8].hex()}...)"
                        )
                    finally:
                        torch.cuda.set_device(prev)
                except Exception as e:
                    logger.warning(
                        f"[conn {conn_id}] failed to import cs_sync_event: "
                        f"{type(e).__name__}: {e} — column-streaming will "
                        f"fall back to slow device-sync path"
                    )
                    cs_sync_event = None
                    cs_event_device_logical = -1

            # SPEC §11.1: register this connection so multicast dispatch can
            # push mirror res records into sibling res_rings.
            conn_state = _ServerConnState(
                conn_id=conn_id, cmd_ring=cmd_ring, res_ring=res_ring,
                up_ring=up_ring, down_ring=down_ring,
                sideband=sideband_shm, max_dst=DEFAULT_MAX_DST,
                cs_sync_event=cs_sync_event,
                cs_sync_event_handle=cs_event_handle,
                cs_event_device_logical=cs_event_device_logical,
            )
            with self._conn_table_lock:
                self._conn_table[conn_id] = conn_state

            # Enter dispatch loop
            self._dispatch_loop(conn_id, cmd_ring, res_ring, up_ring, down_ring,
                                sideband_shm, DEFAULT_MAX_DST)

        except ConnectionError as e:
            logger.info(f"[conn {conn_id}] disconnected: {e}")
        except Exception as e:
            logger.exception(f"[conn {conn_id}] handshake failure: {e}")
        finally:
            sock.close()
            with self._conn_table_lock:
                self._conn_table.pop(conn_id, None)
            if cmd_ring_shm:
                cmd_ring_shm.close()
            if res_ring_shm:
                res_ring_shm.close()
            if sideband_shm:
                try:
                    sideband_shm.close()
                finally:
                    try:
                        sideband_shm.unlink()
                    except Exception:
                        pass
            logger.info(f"[conn {conn_id}] closed")

    def _dispatch_loop(
        self, conn_id: int,
        cmd_ring: CmdRing, res_ring: ResRing,
        up_ring: PayloadRingRemote, down_ring: PayloadRingRemote,
        sideband: Optional[ShmFile] = None, max_dst: int = DEFAULT_MAX_DST,
    ) -> None:
        while not self._stop.is_set():
            cmd = cmd_ring.pop_blocking(timeout_ns=500_000_000)  # 500ms tick
            if cmd is None:
                if cmd_ring.hdr.closed():
                    break
                continue
            try:
                self._handle_one(cmd, res_ring, up_ring, down_ring,
                                 sideband=sideband, max_dst=max_dst,
                                 own_conn_id=conn_id)
            except Exception as e:
                logger.exception(f"[conn {conn_id}] cmd seq={cmd['seq']} failed: {e}")
                msg = str(e).encode("utf-8")[:240]
                res_ring.push(
                    seq=cmd["seq"], status=1, req_id=cmd["req_id"],
                    down_slot=cmd["down_slot"], dtype_id=0, shape=(),
                    err_len=len(msg),
                )

    def _handle_one(
        self, cmd: dict, res_ring: ResRing,
        up_ring: PayloadRingRemote, down_ring: PayloadRingRemote,
        sideband: Optional[ShmFile] = None, max_dst: int = DEFAULT_MAX_DST,
        own_conn_id: int = -1,
    ) -> None:
        method_id = cmd["method"]
        try:
            method_enum = Method(method_id)
        except ValueError:
            raise RuntimeError(f"unknown method id {method_id}")
        handler_name = _METHOD_TO_HANDLER_NAME[method_enum]
        diag = os.environ.get("LOTUS_DIAG", "").lower() in ("1", "true", "yes")
        if diag:
            t0 = time.perf_counter_ns()

        # Column-streaming branch — every TP rank submits its own column slice
        # via its own conn; the server accumulates sum_sq under _tee_lock and
        # fans out per-rank slices on the tp-th arrival. Mutually exclusive
        # with the multicast bit (rank-0-only fan-out path).
        is_columnstream = bool(cmd["flags"] & COLUMNSTREAM_BIT)
        if is_columnstream:
            if cmd["flags"] & MULTICAST_BIT:
                raise RuntimeError(
                    "cmd has both MULTICAST_BIT and COLUMNSTREAM_BIT — invalid"
                )
            self._handle_columnstream(
                cmd, res_ring, up_ring, down_ring,
                method_enum, handler_name, own_conn_id,
            )
            return

        # SPEC §11.2 O4: LOTUS_MULTICAST=0 → reject multicast-flagged cmds with
        # status=2 so slave falls back to broadcast path. _dispatch_loop wraps
        # _handle_one in try/except + status=1; we want a distinct code here,
        # so push the res directly and return.
        is_multicast = bool(cmd["flags"] & MULTICAST_BIT)
        if is_multicast and not _multicast_enabled():
            res_ring.push(
                seq=cmd["seq"], status=2, req_id=cmd["req_id"],
                down_slot=cmd["down_slot"], dtype_id=0, shape=(),
                err_len=0,
            )
            return

        # ---- Option A: peer-copy input to cuda:0 before calling handler ----
        dtype = _ID_TO_DTYPE.get(cmd["dtype_id"])
        if cmd["ndim"] > 0 and dtype is not None:
            slave_view = up_ring.slot_view(cmd["up_slot"], cmd["shape"], dtype)
            local_tensor = slave_view.to(self.master_device, copy=True)
            if diag and local_tensor.is_cuda:
                torch.cuda.current_stream(local_tensor.device).synchronize()
        else:
            local_tensor = None
        if diag:
            t_copy_in = time.perf_counter_ns()

        # No outer state lock: handler's _tee_lock owns serialization now
        # (Phase 3.5a per-req mux). Concurrent dispatcher threads can call in
        # parallel; the handler interleaves ops via per-req snapshot/install.
        result = self._invoke(handler_name, method_enum, local_tensor, cmd)
        if diag:
            t_tee = time.perf_counter_ns()

        # ---- Write result to Slave's download ring slot via peer access ----
        if isinstance(result, torch.Tensor):
            out_tensor = result
            out_shape = tuple(out_tensor.shape)
            out_dtype_id = _DTYPE_TO_ID[out_tensor.dtype]
            dst_view = down_ring.slot_view(cmd["down_slot"], out_shape, out_tensor.dtype)
            dst_view.copy_(out_tensor, non_blocking=False)
            # CROSS-PROCESS VISIBILITY: see G1-bis commit (3b36b23) for the
            # reasoning. Optimized 2026-06-15 from torch.cuda.synchronize(dev)
            # to current_stream().synchronize() — device-wide sync was waiting
            # for ANY queued ops on the slave's GPU (e.g. lingering vLLM
            # compute), adding several ms per RPC × 1680 RPCs = the ~14s shm
            # wall regression. Stream sync only drains the copy_'s stream,
            # which is the only thing whose committed bytes we need visible.
            if dst_view.is_cuda:
                torch.cuda.current_stream(dst_view.device).synchronize()
        else:
            # Non-tensor results (e.g. dict metadata) — for the v4 fused path
            # everything is single-tensor, so we restrict this transport to
            # tensor-out methods. Non-tensor methods (init_request,
            # get_metadata, get_config_dict, ...) are
            # served over the TCP transport in this first cut.
            raise RuntimeError(
                f"shm transport: handler {handler_name} returned non-tensor "
                f"({type(result).__name__}); use TCP transport for this method "
                f"(see ShmRpcClient fallback)."
            )

        # ---- SPEC §3.2 + §11.1: multicast fan-out to sibling down_rings ----
        sibling_states: list = []
        if is_multicast and sideband is not None:
            try:
                sibling_states = self._multicast_fanout(
                    sideband=sideband, max_dst=max_dst, seq=cmd["seq"],
                    own_conn_id=own_conn_id, result=out_tensor,
                )
            except Exception as e:
                logger.exception(
                    f"[mcast seq={cmd['seq']}] fanout failed: {e}"
                )
                msg = str(e).encode("utf-8")[:240]
                # Fail-all (§3.4): push status=1 to own ring AND every sibling.
                res_ring.push(
                    seq=cmd["seq"], status=1, req_id=cmd["req_id"],
                    down_slot=cmd["down_slot"], dtype_id=0, shape=(),
                    err_len=len(msg),
                )
                self._multicast_push_sibling_errors(
                    sideband=sideband, max_dst=max_dst, seq=cmd["seq"],
                    own_conn_id=own_conn_id, req_id=cmd["req_id"], err_len=len(msg),
                )
                return

        res_ring.push(
            seq=cmd["seq"], status=0, req_id=cmd["req_id"],
            down_slot=cmd["down_slot"], dtype_id=out_dtype_id,
            shape=out_shape,
        )
        # SPEC §11.1: mirror status=0 res record into each sibling res_ring.
        for sib in sibling_states:
            try:
                sib.res_ring.push(
                    seq=cmd["seq"], status=0, req_id=cmd["req_id"],
                    down_slot=cmd["down_slot"], dtype_id=out_dtype_id,
                    shape=out_shape,
                )
            except Exception as e:
                logger.warning(
                    f"[mcast seq={cmd['seq']}] sibling conn={sib.conn_id} "
                    f"res push failed: {e}"
                )
        if diag and cmd["seq"] % 100 == 0:
            logger.info(
                "shm_dispatch_diag method=%s seq=%d "
                "copy_in=%.0fus tee=%.0fus copy_out=%.0fus total=%.0fus",
                handler_name, cmd["seq"],
                (t_copy_in - t0) / 1e3,
                (t_tee - t_copy_in) / 1e3,
                (time.perf_counter_ns() - t_tee) / 1e3,
                (time.perf_counter_ns() - t0) / 1e3,
            )

    def _read_sideband_slot(
        self, sideband: ShmFile, max_dst: int, seq: int,
    ) -> tuple:
        """Read (header, list[record_dict]) from sideband[seq % slot_count].

        SPEC §11.1 slot layout:
            [I:num_dst][I:my_conn_id][8s:reserved] + HandleRecord[num_dst]
        """
        slot_idx = seq % CMD_RING_SLOTS
        stride = _mcast_slot_stride(max_dst)
        base = MCAST_SIDEBAND_HEADER_SIZE + slot_idx * stride
        header_bytes = sideband.read_at(base, MCAST_SLOT_HEADER_SIZE)
        num_dst, my_conn_id, _reserved = struct.unpack(
            MCAST_SLOT_HEADER_FMT, header_bytes,
        )
        if num_dst > max_dst:
            raise RuntimeError(
                f"multicast slot num_dst={num_dst} exceeds max_dst={max_dst}"
            )
        records = []
        rec_base = base + MCAST_SLOT_HEADER_SIZE
        rec_bytes = sideband.read_at(rec_base, num_dst * HANDLE_RECORD_SIZE)
        for i in range(num_dst):
            records.append(unpack_handle_record(rec_bytes, i * HANDLE_RECORD_SIZE))
        return (num_dst, my_conn_id), records

    def _multicast_fanout(
        self, sideband: ShmFile, max_dst: int, seq: int,
        own_conn_id: int, result: torch.Tensor,
    ) -> list:
        """SPEC §3.2 + §11.1: peer-copy `result` to each sibling down_ring.

        Returns the list of sibling _ServerConnState (excluding own) that
        succeeded — caller pushes mirror res records to each.

        Raises on the first sibling peer-copy failure; caller is responsible
        for fail-all res push (§3.4).
        """
        (_num_dst, header_my_conn_id), records = self._read_sideband_slot(
            sideband, max_dst, seq,
        )
        sibling_states: list = []
        for rec in records:
            sib_conn_id = rec["sibling_conn_id"]
            if sib_conn_id == own_conn_id:
                # SPEC §11.1: master already wrote to own down_ring via the
                # legacy `dst_view.copy_(result)` path. Skip to avoid double-write.
                continue
            with self._conn_table_lock:
                sib = self._conn_table.get(sib_conn_id)
            if sib is None:
                raise RuntimeError(
                    f"multicast: sibling conn_id={sib_conn_id} not registered"
                )
            ipc_h = IpcHandle(
                device=rec["device"],
                handle=rec["handle"],
                size=rec["storage_size"],
                offset=rec["storage_offset"],
                view_size=rec["view_size"],
                ref_counter_handle=rec["ref_counter_handle"],
                ref_counter_offset=rec["ref_counter_offset"],
                event_handle=rec["event_handle"],
                event_sync_required=rec["event_sync_required"],
            )
            storage = _ipc_to_storage(ipc_h)
            placeholder = torch.empty(0, dtype=torch.uint8, device=storage.device)
            placeholder.set_(storage, 0, [ipc_h.view_size])  # type: ignore[call-arg]
            # Reinterpret as result's dtype/shape.
            elem = result.element_size()
            nbytes = result.numel() * elem
            if nbytes > ipc_h.view_size:
                raise RuntimeError(
                    f"multicast sibling conn={sib_conn_id} view_size="
                    f"{ipc_h.view_size}B < result {nbytes}B"
                )
            peer_view = placeholder[:nbytes].view(result.dtype).view(*result.shape)
            peer_view.copy_(result, non_blocking=False)
            if peer_view.is_cuda:
                torch.cuda.current_stream(peer_view.device).synchronize()
            sibling_states.append(sib)
        return sibling_states

    def _multicast_push_sibling_errors(
        self, sideband: ShmFile, max_dst: int, seq: int,
        own_conn_id: int, req_id: int, err_len: int,
    ) -> None:
        """SPEC §3.4 fail-all: push status=1 to every sibling res_ring."""
        try:
            (_num_dst, _hdr_conn_id), records = self._read_sideband_slot(
                sideband, max_dst, seq,
            )
        except Exception as e:
            logger.warning(
                f"[mcast seq={seq}] cannot read sideband for fail-all: {e}"
            )
            return
        for rec in records:
            sib_conn_id = rec["sibling_conn_id"]
            if sib_conn_id == own_conn_id:
                continue
            with self._conn_table_lock:
                sib = self._conn_table.get(sib_conn_id)
            if sib is None:
                continue
            try:
                sib.res_ring.push(
                    seq=seq, status=1, req_id=req_id,
                    down_slot=0, dtype_id=0, shape=(),
                    err_len=err_len,
                )
            except Exception:
                pass

    def _handle_columnstream(
        self,
        cmd: dict,
        res_ring: ResRing,
        up_ring: PayloadRingRemote,
        down_ring: PayloadRingRemote,
        method_enum: Method,
        handler_name: str,
        own_conn_id: int,
    ) -> None:
        """Column-streaming v5 dispatch: per-rank ingress → barrier → fan-out.

        Each TP rank's vLLM worker is its own ShmRpcClient with its own conn.
        The cmd's aux_i32 encodes `rank | (tp<<8)`. The handler maintains a
        per-(req_id, layer, op_kind) coord and returns:
          - (None, None) for the first tp-1 arrivals — we register the
            slave's (conn_id, seq, down_slot) in the coord's pending_returns
            and return WITHOUT pushing res. The slave blocks on its res_ring
            until the tp-th arrival's fan-out reaches it.
          - (List[Tensor] of length tp, List[(rank, (conn_id, seq, down_slot))])
            on the tp-th arrival. We iterate pending_returns and for each
            recorded rank, peer-write outs[rank] into that conn's down_ring
            and push a status=0 res record into its res_ring.

        On exception we push status=1 to OWN res_ring AND every already-
        registered sibling so no slave hangs forever.
        """
        if method_enum not in _COLUMNSTREAM_METHODS:
            raise RuntimeError(
                f"_handle_columnstream: method {method_enum.name} is not a "
                "registered column-stream op"
            )

        # Decode rank/tp from aux_i32. Layout: rank in low byte, tp in next.
        aux = int(cmd.get("aux_i32", 0))
        rank = aux & 0xFF
        tp = (aux >> 8) & 0xFF
        if tp <= 0 or tp > 256 or rank >= tp:
            raise RuntimeError(
                f"columnstream invalid aux_i32={aux:#x} "
                f"(rank={rank}, tp={tp})"
            )

        # Peer-copy input slice from this conn's up_ring to master device.
        dtype = _ID_TO_DTYPE.get(cmd["dtype_id"])
        if cmd["ndim"] == 0 or dtype is None:
            raise RuntimeError(
                "columnstream cmd requires a tensor payload (ndim>0, valid dtype)"
            )
        slave_view = up_ring.slot_view(cmd["up_slot"], cmd["shape"], dtype)
        local_slice = slave_view.to(self.master_device, copy=True)
        if local_slice.is_cuda:
            torch.cuda.current_stream(local_slice.device).synchronize()

        # Hand off to the per-op handler — atomic update of arrivals + coord
        # via _tee_lock means the tp-th arrival uniquely receives the full
        # pending_returns list. Catch and fail-all on error.
        func = getattr(self.handler, handler_name)
        pending_entry = (own_conn_id, int(cmd["seq"]), int(cmd["down_slot"]))
        try:
            outs, pending_returns = func(
                local_slice, int(cmd["layer"]),
                req_id=int(cmd["req_id"]), rank=rank, tp=tp,
                _keep_on_device=True, pending_entry=pending_entry,
            )
        except Exception as e:
            logger.exception(
                f"[columnstream conn={own_conn_id} seq={cmd['seq']}] "
                f"handler {handler_name} failed: {e}"
            )
            self._columnstream_fail_all(
                cmd, res_ring, own_conn_id, err_msg=str(e),
            )
            return

        if outs is None:
            # First tp-1 arrivals — already registered in handler coord.
            # Slave blocks on res_ring until tp-th arrival fans out.
            return

        # tp-th arrival — fan out per-rank slices.
        if len(outs) != tp:
            raise RuntimeError(
                f"columnstream tp-th return: outs len={len(outs)} != tp={tp}"
            )
        if len(pending_returns) != tp:
            raise RuntimeError(
                f"columnstream tp-th return: pending_returns len="
                f"{len(pending_returns)} != tp={tp}"
            )
        out_dtype = outs[0].dtype
        out_dtype_id = _DTYPE_TO_ID[out_dtype]

        for entry_rank, entry in pending_returns:
            entry_conn_id, entry_seq, entry_down_slot = entry
            slice_tensor = outs[entry_rank]
            out_shape = tuple(slice_tensor.shape)
            with self._conn_table_lock:
                entry_state = self._conn_table.get(entry_conn_id)
            if entry_state is None:
                logger.warning(
                    f"[columnstream req={cmd['req_id']} layer={cmd['layer']}] "
                    f"sibling conn={entry_conn_id} disappeared between submit "
                    f"and fan-out (seq={entry_seq}); dropping"
                )
                continue
            try:
                dst_view = entry_state.down_ring.slot_view(
                    entry_down_slot, out_shape, slice_tensor.dtype,
                )
                dst_view.copy_(slice_tensor, non_blocking=False)
                if dst_view.is_cuda:
                    # CROSS-PROCESS VISIBILITY via CUDA IPC event.
                    #
                    # Background: column-streaming fan-out writes into a
                    # SIBLING rank's down_ring on a different GPU than
                    # Master's own compute device. The slave then issues a
                    # NCCL all_gather that reads those IPC bytes on its own
                    # process's NCCL stream. Stream-level fences in Master's
                    # process don't establish happens-before in the slave's
                    # process; device-wide `torch.cuda.synchronize` in Master
                    # only drains MASTER's queue. The result before this fix:
                    # NCCL on slave could read pre-write bytes and the
                    # multi-rank collective deadlocked (the v5 hang reported
                    # 2026-06-22 — ALLGALTHER Timeout after 10 min).
                    #
                    # NVIDIA's standard primitive for cross-process
                    # happens-before is cudaIpcEventHandle_t. Slave owns the
                    # event (created with interprocess=True); we (master)
                    # imported its handle at conn setup and now record the
                    # event on the stream that ran the IPC copy — this places
                    # a marker AFTER the copy in slave's stream namespace.
                    # Slave's submit_columnstream then issues event.wait()
                    # on its own stream before clone()/NCCL, which the kernel
                    # honors as a cross-process happens-before edge.
                    if (
                        entry_state.cs_sync_event is not None
                        and entry_state.cs_event_device_logical >= 0
                    ):
                        # Cross-device fence pattern.
                        #
                        # Concrete state: PyTorch's IPC mapping makes
                        # `dst_view.device == master's compute cuda:0` even
                        # though the underlying allocation lives on slave's
                        # phys GPU. So `copy_` is queued on master cuda:0's
                        # stream. But `cs_sync_event` was opened via
                        # cudaIpcOpenEventHandle on master's cuda:N (the
                        # slave's physical GPU under master's CVD) — events
                        # MUST be opened on the producer's device. To bridge:
                        #   1. record E_master on dst_view.device's stream
                        #      (after the copy completes there).
                        #   2. wait E_master on cuda:N's stream (cross-device
                        #      wait — driver-supported via P2P).
                        #   3. record cs_sync_event on cuda:N's stream — now
                        #      it fires only after E_master fires, i.e. after
                        #      the IPC peer-write is done.
                        # Slave imports cs_sync_event on slave's local GPU and
                        # waits on it before NCCL — correct cross-process
                        # happens-before.
                        try:
                            ev_dev_logical = entry_state.cs_event_device_logical
                            # Step 1: local event on dst stream.
                            e_master = torch.cuda.Event(
                                enable_timing=False, blocking=False,
                                interprocess=False,
                            )
                            src_stream = torch.cuda.current_stream(dst_view.device)
                            e_master.record(stream=src_stream)
                            # Step 2 + 3: switch master device to the IPC
                            # event's device, wait on E_master from that
                            # device's stream, then record cs_sync_event.
                            _prev_dev = torch.cuda.current_device()
                            try:
                                torch.cuda.set_device(ev_dev_logical)
                                fence_dev = torch.device(f"cuda:{ev_dev_logical}")
                                fence_stream = torch.cuda.current_stream(fence_dev)
                                e_master.wait(stream=fence_stream)
                                entry_state.cs_sync_event.record(stream=fence_stream)
                            finally:
                                torch.cuda.set_device(_prev_dev)
                        except Exception as e:
                            logger.warning(
                                f"[columnstream conn={entry_conn_id} "
                                f"seq={entry_seq}] cs_sync_event fence "
                                f"failed: {type(e).__name__}: {e} "
                                f"(dst_view.device={dst_view.device}, "
                                f"ev_dev_logical={entry_state.cs_event_device_logical}) "
                                f"— falling back to device synchronize"
                            )
                            torch.cuda.synchronize(dst_view.device)
                    else:
                        # Legacy slow path (only hit if event handshake
                        # failed — preserves correctness for old peers).
                        torch.cuda.synchronize(dst_view.device)
                entry_state.res_ring.push(
                    seq=entry_seq, status=0, req_id=cmd["req_id"],
                    down_slot=entry_down_slot, dtype_id=out_dtype_id,
                    shape=out_shape,
                )
            except Exception as e:
                logger.exception(
                    f"[columnstream conn={entry_conn_id} seq={entry_seq}] "
                    f"fan-out copy/push failed: {e}"
                )
                try:
                    entry_state.res_ring.push(
                        seq=entry_seq, status=1, req_id=cmd["req_id"],
                        down_slot=entry_down_slot, dtype_id=0, shape=(),
                        err_len=0,
                    )
                except Exception:
                    pass

    def _columnstream_fail_all(
        self, cmd: dict, res_ring: ResRing,
        own_conn_id: int, err_msg: str,
    ) -> None:
        """Push status=1 to own res_ring; siblings already-registered must be
        cleaned up by the handler's TTL sweeper or a subsequent finalize on
        the same key.

        First-cut: own ring only. Future hardening (see plan §risk 1) adds
        per-(req,layer,op) timeout that clears the coord and pushes status=1
        to every recorded pending entry.
        """
        msg = err_msg.encode("utf-8")[:240]
        try:
            res_ring.push(
                seq=cmd["seq"], status=1, req_id=cmd["req_id"],
                down_slot=cmd["down_slot"], dtype_id=0, shape=(),
                err_len=len(msg),
            )
        except Exception:
            pass

    def _invoke(
        self, handler_name: str, method_enum: Method,
        tensor: Optional[torch.Tensor], cmd: dict,
    ) -> Any:
        func = getattr(self.handler, handler_name)
        req_id = int(cmd.get("req_id", 0))
        if method_enum in (
            Method.ATTENTION_PAIR, Method.TEE_MLP_MASKED,
            Method.RMSNORM_ATTN_V4,
            Method.TEE_MLP_V4_FUSED,
            Method.TEE_ADD_RESIDUAL_AND_RMSNORM_V4,
        ):
            # shm fast path: keep result on cuda:0 so _handle_one can do a
            # direct cuda:0 → slave-GPU peer copy via the IPC-mapped down_ring.
            # The handler's default `.cpu()` is a TCP-era artifact that forces
            # an unnecessary D→H→D round trip — measured at ~8 ms per RPC ×
            # 1680 RPCs = the ~14 s shm-vs-tcp wall gap.
            return func(tensor, cmd["layer"], req_id=req_id, _keep_on_device=True)
        if method_enum in (
            Method.RMSNORM_ATTN,
            Method.TEE_MLP_INPUT,
            Method.TEE_MLP_WITH_RESIDUAL,
        ):
            # Legacy non-fused methods return tuples — _handle_one only supports
            # single-tensor returns over shm. Slave should not route these here.
            return func(tensor, cmd["layer"], req_id=req_id)
        if method_enum == Method.FINALIZE:
            return func(tensor, logits_to_keep=cmd["aux_i64"], req_id=req_id)
        raise RuntimeError(
            f"method {handler_name} not supported by shm transport (use TCP)"
        )


# ============================================================================
# Client side
# ============================================================================

class ShmRpcClient:
    """Drop-in replacement for tensor_rpc.RPCClient over shm + cuda IPC.

    Shared memory carries fused layer calls, including attention_pair (packed
    along the batch axis) and tee_mlp_masked when the payload fits a slot.
    All other methods (init_request, finalize_and_sample, get_metadata, ...)
    transparently fall back to a parallel TCP RPCClient connection. This
    keeps the diff minimal: the hot-path RPCs (per-layer per-token) are the
    ones that benefit from shm; init/teardown latency is irrelevant.
    """

    _SHM_METHODS = {
        "attention_pair", "tee_mlp_masked",
        "rmsnorm_attn_v4", "tee_mlp_v4_fused", "tee_add_residual_and_rmsnorm_v4",
    }
    # The v5 column-streaming ops are accessed via `submit_columnstream`
    # directly, NOT via `client.call(...)`. They're intentionally absent from
    # _SHM_METHODS so any accidental `client.call("rmsnorm_attn_v5_...")` falls
    # through to TCP and surfaces a clear error rather than silently routing
    # through `_shm_call` (which lacks the rank/tp args).

    def __init__(
        self,
        handshake_sock: str = DEFAULT_HANDSHAKE_SOCK,
        tcp_host: str = "127.0.0.1", tcp_port: int = 50051,
        slave_device: Optional[torch.device] = None,
    ):
        self.handshake_sock = handshake_sock
        self.tcp_host = tcp_host
        self.tcp_port = tcp_port
        if slave_device is None:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "ShmRpcClient requires a cuda device on the slave side"
                )
            slave_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.slave_device = slave_device

        self._cmd_ring_shm: Optional[ShmFile] = None
        self._res_ring_shm: Optional[ShmFile] = None
        self.cmd_ring: Optional[CmdRing] = None
        self.res_ring: Optional[ResRing] = None
        self.up_ring: Optional[PayloadRing] = None
        self.down_ring: Optional[PayloadRing] = None
        self._tcp = None
        self._tcp_connected = False
        self._conn_id = -1
        self._next_slot = 0
        self._call_lock = threading.RLock()
        # SPEC §3.1 — populated in connect() from handshake reply.
        self._sideband_shm: Optional[ShmFile] = None
        self._sideband_path: Optional[str] = None
        self._max_dst: int = DEFAULT_MAX_DST
        # Column-streaming cross-process sync event. Created in connect()
        # with interprocess=True; the 64-byte IPC handle is shipped in the
        # HELLO so master can `Event.from_ipc_handle` it. Master records
        # this event after each per-rank IPC peer-write in the v5 fan-out,
        # and submit_columnstream waits on it before clone()/NCCL — that's
        # the only primitive that gives cross-process happens-before for
        # the bytes master peer-wrote into our down_ring. See the master
        # side `_handle_columnstream` for the full rationale.
        self.cs_sync_event: Optional["torch.cuda.Event"] = None

    def connect(self) -> None:
        """No-op stub kept for legacy callers (RemoteTEE.__init__ uses it).

        The actual SHM handshake is deferred to first SHM RPC via
        `_ensure_shm_ready()`. The reason: in vLLM 0.19.1 multiproc worker
        startup, ShmRpcClient is constructed at plugin registration time
        which fires BEFORE vLLM sets the per-worker device (cuda:local_rank).
        Doing the handshake at __init__ time pinned the down_ring to the
        wrong GPU (cuda:0 for ALL TP workers regardless of local_rank),
        which then made vLLM's TP NCCL collective see two ranks both
        contributing tensors on phys1 instead of phys1+phys2 — the column-
        stream all_gather deadlock.

        Calling _ensure_shm_ready from `_shm_call` / `submit_columnstream`
        runs the handshake just before the first actual RPC. By that time
        vLLM has finished worker init_device + NCCL init and
        `torch.cuda.current_device()` (or vLLM's TP rank) returns the
        worker's true assigned GPU. Re-resolving slave_device at that
        moment puts the down_ring on the model's device — submit_columnstream
        then returns tensors already on the right GPU and the per-RPC
        device-mismatch .to() copy in tee_call_columnstream_tensor becomes
        a no-op.
        """
        pass

    def _ensure_shm_ready(self) -> None:
        if self.cmd_ring is not None:
            return  # already handshaked
        _require_linux("ShmRpcClient._ensure_shm_ready")
        # Re-resolve slave_device now that vLLM has set the per-worker device.
        # Prefer vLLM TP rank if available; fall back to current_device().
        if torch.cuda.is_available():
            new_device = None
            try:
                from vllm.distributed import get_tensor_model_parallel_rank
                tp_rank = get_tensor_model_parallel_rank()
                new_device = torch.device(f"cuda:{int(tp_rank)}")
                logger.info(
                    f"ShmRpcClient lazy connect: slave_device resolved from "
                    f"vLLM TP rank {tp_rank} → {new_device}"
                )
            except Exception:
                cur = torch.cuda.current_device()
                new_device = torch.device(f"cuda:{cur}")
                logger.info(
                    f"ShmRpcClient lazy connect: slave_device resolved from "
                    f"current_device → {new_device}"
                )
            if new_device is not None and new_device != self.slave_device:
                logger.info(
                    f"ShmRpcClient slave_device override: was "
                    f"{self.slave_device} → now {new_device}"
                )
                self.slave_device = new_device
        self._do_shm_handshake()

    def _do_shm_handshake(self) -> None:
        _require_linux("ShmRpcClient._do_shm_handshake")
        pid = os.getpid()
        # Use pid+device in shm paths so multiple slave workers do not collide
        dev_idx = self.slave_device.index if self.slave_device.index is not None else 0
        cmd_path = f"/dev/shm/lotus-cmd-{pid}-{dev_idx}"
        res_path = f"/dev/shm/lotus-res-{pid}-{dev_idx}"

        self._cmd_ring_shm = ShmFile(cmd_path, CmdRing.size_for(), create=True)
        self._res_ring_shm = ShmFile(res_path, ResRing.size_for(), create=True)
        self.cmd_ring = CmdRing(self._cmd_ring_shm)
        self.res_ring = ResRing(self._res_ring_shm)

        # Allocate payload rings on slave's GPU and export IPC handles
        self.up_ring = PayloadRing(self.slave_device)
        self.down_ring = PayloadRing(self.slave_device)
        up_handle = self.up_ring.export_handle()
        down_handle = self.down_ring.export_handle()

        # Create column-streaming sync event with interprocess=True.
        # PyTorch 2.10's `ipc_handle()` works on a newly-constructed
        # interprocess event WITHOUT an initial record — verified via
        # /tmp/probe_event_noinit.py. We INTENTIONALLY do not call
        # `event.record()` here: an early record would mark the event
        # "completed" before any master-side work runs, opening a race
        # where slave's `event.wait()` returns immediately on the first
        # column-stream RPC (seeing the stale completion) instead of
        # waiting for master's actual peer-write. Leaving the event
        # "uninitialized" forces wait() to block until master's first
        # record() fires — the correct happens-before edge.
        cs_event_handle = b""
        try:
            prev = torch.cuda.current_device()
            try:
                if self.slave_device.index is not None:
                    torch.cuda.set_device(self.slave_device.index)
                self.cs_sync_event = torch.cuda.Event(
                    enable_timing=False, blocking=False, interprocess=True,
                )
                cs_event_handle = bytes(self.cs_sync_event.ipc_handle())
                logger.info(
                    f"ShmRpcClient cs_sync_event created on {self.slave_device} "
                    f"(handle hex={cs_event_handle[:8].hex()}...)"
                )
            finally:
                torch.cuda.set_device(prev)
        except Exception as e:
            logger.warning(
                f"ShmRpcClient could not create cs_sync_event: "
                f"{type(e).__name__}: {e} — v5 column-streaming will fall "
                f"back to slow device-sync path on master"
            )
            self.cs_sync_event = None
            cs_event_handle = b""

        # Handshake over UDS. The protocol carries the slave's PHYSICAL GPU id
        # (post-CVD-resolved), not the logical index, because master runs under
        # a different CVD masking — see _parse_cvd helper at top of this file.
        slave_phys = logical_to_physical(dev_idx)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(self.handshake_sock)
        try:
            payload = (
                struct.pack("<I i", pid, slave_phys)
                + _pack_str(cmd_path)
                + _pack_str(res_path)
                + struct.pack("<I Q", PAYLOAD_RING_SIZE, DEFAULT_PAYLOAD_SLOT_BYTES)
                + up_handle.to_bytes()
                + down_handle.to_bytes()
                + struct.pack("<I", len(cs_event_handle))
                + cs_event_handle
            )
            _send_record(sock, payload)
            reply = _recv_record(sock)
            # SPEC §3.1: handshake reply now carries sideband path + max_dst
            # appended after the original (conn_id, master_phys).
            conn_id, master_phys = struct.unpack_from("<I i", reply, 0)
            o = 8
            (sb_len,) = struct.unpack_from("<I", reply, o); o += 4
            sideband_path = reply[o:o + sb_len].decode("utf-8"); o += sb_len
            (max_dst,) = struct.unpack_from("<I", reply, o); o += 4
            self._conn_id = conn_id
            self._sideband_path = sideband_path
            self._max_dst = max_dst
            self._sideband_shm = ShmFile(sideband_path, size=0, create=False)
            logger.info(
                f"ShmRpcClient connected: conn_id={conn_id} "
                f"slave=phys{slave_phys}(local cuda:{dev_idx}) "
                f"master=phys{master_phys} "
                f"sideband={sideband_path} max_dst={max_dst}"
            )
        finally:
            sock.close()

    def _ensure_tcp(self):
        if self._tcp_connected:
            return
        from tensor_rpc import RPCClient
        self._tcp = RPCClient(self.tcp_host, self.tcp_port)
        self._tcp.connect()
        self._tcp_connected = True

    def call(self, method: str, *args, **kwargs) -> Any:
        if method not in self._SHM_METHODS:
            self._ensure_tcp()
            return self._tcp.call(method, *args, **kwargs)
        if not args or not isinstance(args[0], torch.Tensor):
            raise ValueError(
                f"shm call to {method} expects first arg to be a cuda tensor"
            )
        if method == "attention_pair":
            self._ensure_shm_ready()
            inp = args[0]
            if 2 * inp.numel() * inp.element_size() > self.down_ring.slot_bytes:
                # Long contexts can exceed a single response slot. Decide before
                # dispatch: consuming the pending MLP skip twice is invalid.
                self._ensure_tcp()
                return self._tcp.call(method, inp.cpu(), *args[1:], **kwargs)
            packed = self._shm_call(method, inp, args[1:], kwargs)
            return packed.chunk(2, dim=0)
        return self._shm_call(method, args[0], args[1:], kwargs)

    def _shm_call(
        self, method: str, tensor: torch.Tensor,
        rest: tuple, kwargs: dict,
    ) -> torch.Tensor:
        self._ensure_shm_ready()
        if not tensor.is_cuda:
            tensor = tensor.to(self.slave_device)
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        # methods so far: (h_enc, layer_idx) [+ req_id via kwargs]
        if len(rest) != 1 or not isinstance(rest[0], int):
            raise ValueError(
                f"shm call to {method}: expected (tensor, layer_idx); got {rest!r}"
            )
        layer_idx = rest[0]
        # req_id is u64; default 0 = legacy singleton mode (back-compat).
        req_id_u64 = int(kwargs.get("req_id", 0)) & 0xFFFFFFFFFFFFFFFF

        method_enum = Method[{
            "attention_pair": "ATTENTION_PAIR",
            "rmsnorm_attn_v4": "RMSNORM_ATTN_V4",
            "tee_mlp_v4_fused": "TEE_MLP_V4_FUSED",
            "tee_mlp_masked": "TEE_MLP_MASKED",
            "tee_add_residual_and_rmsnorm_v4": "TEE_ADD_RESIDUAL_AND_RMSNORM_V4",
        }[method]]

        with self._call_lock:
            assert self.up_ring is not None and self.cmd_ring is not None
            assert self.res_ring is not None and self.down_ring is not None
            slot = self._next_slot % PAYLOAD_RING_SIZE
            self._next_slot += 1
            # Copy tensor into up_ring slot (zero-copy: write into our own GPU buffer)
            slot_view = self.up_ring.slot_view(slot, tuple(tensor.shape), tensor.dtype)
            slot_view.copy_(tensor, non_blocking=False)
            # CROSS-PROCESS VISIBILITY (2026-06-15, G1-bis, optimized): same
            # rationale as the Master-side writeback sync. Stream sync (not
            # device sync) is sufficient because we only need the slot's copy
            # committed before Master peer-reads it — pending vLLM compute on
            # the Slave's other streams is irrelevant to this slot's bytes.
            if slot_view.is_cuda:
                torch.cuda.current_stream(slot_view.device).synchronize()

            dtype_id = _DTYPE_TO_ID[tensor.dtype]
            seq = self.cmd_ring.push(
                method=int(method_enum), layer=layer_idx, req_id=req_id_u64,
                up_slot=slot, down_slot=slot, dtype_id=dtype_id,
                shape=tuple(tensor.shape),
            )

            # Wait for response with matching seq (in-order single-thread client)
            res = self.res_ring.pop_blocking()
            if res is None:
                raise ConnectionError("res_ring closed")
            if res["seq"] != seq:
                raise RuntimeError(
                    f"seq mismatch: sent {seq}, got {res['seq']}"
                )
            if res["status"] != 0:
                raise RuntimeError(
                    f"TEE error (status={res['status']}, no message channel yet)"
                )
            out_dtype = _ID_TO_DTYPE[res["dtype_id"]]
            out = self.down_ring.slot_view(res["down_slot"], res["shape"], out_dtype)
            # Symmetric sync on response path — see G1-bis. Stream-level only.
            if out.is_cuda:
                torch.cuda.current_stream(out.device).synchronize()
            return out.clone()  # detach from ring buffer

    def write_sideband_slot(
        self, seq: int, dst_records: list,
    ) -> None:
        """Write multicast sideband slot for this seq (SPEC §2.2 + §11.1).

        `dst_records` is the list of HandleRecord byte payloads (length =
        num_dst), ordered by TP rank 0..N-1. The slot header is written with
        `my_conn_id = self._conn_id`. Must be called before pushing the
        multicast cmd (the cmd publish acts as a release fence — §2.2).
        """
        if self._sideband_shm is None:
            raise RuntimeError("sideband not initialised; call connect() first")
        num_dst = len(dst_records)
        if num_dst > self._max_dst:
            raise ValueError(
                f"multicast num_dst={num_dst} exceeds max_dst={self._max_dst}"
            )
        for r in dst_records:
            if len(r) != HANDLE_RECORD_SIZE:
                raise ValueError(
                    f"HandleRecord size {len(r)} != expected {HANDLE_RECORD_SIZE}"
                )
        slot_idx = seq % CMD_RING_SLOTS
        stride = _mcast_slot_stride(self._max_dst)
        base = MCAST_SIDEBAND_HEADER_SIZE + slot_idx * stride
        header = struct.pack(
            MCAST_SLOT_HEADER_FMT,
            num_dst, self._conn_id & 0xFFFFFFFF, b"\x00" * 8,
        )
        self._sideband_shm.write_at(base, header)
        payload = b"".join(dst_records)
        self._sideband_shm.write_at(base + MCAST_SLOT_HEADER_SIZE, payload)

    def submit_multicast(
        self, method: str, tensor: torch.Tensor, layer_idx: int, req_id: int,
        dst_records: list, shape_hint: tuple, dtype_hint: torch.dtype,
    ) -> torch.Tensor:
        """Submit a multicast fused-op cmd (SPEC §4.4).

        Caller (rank 0 in the TP group) provides `dst_records` ordered by
        tp_rank 0..N-1; the rank 0 record MUST point at this client's own
        down_ring (verified via sibling_conn_id == self._conn_id).

        Non-rank-0 callers DO NOT use this method — they merely wait on their
        own `res_ring` (see `wait_multicast_result`).
        """
        if not tensor.is_cuda:
            tensor = tensor.to(self.slave_device)
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        method_enum = Method[{
            "rmsnorm_attn_v4": "RMSNORM_ATTN_V4",
            "tee_mlp_v4_fused": "TEE_MLP_V4_FUSED",
            "tee_mlp_masked": "TEE_MLP_MASKED",
            "tee_add_residual_and_rmsnorm_v4": "TEE_ADD_RESIDUAL_AND_RMSNORM_V4",
        }[method]]
        with self._call_lock:
            assert self.up_ring is not None and self.cmd_ring is not None
            assert self.res_ring is not None and self.down_ring is not None
            slot = self._next_slot % PAYLOAD_RING_SIZE
            self._next_slot += 1
            slot_view = self.up_ring.slot_view(slot, tuple(tensor.shape), tensor.dtype)
            slot_view.copy_(tensor, non_blocking=False)
            if slot_view.is_cuda:
                torch.cuda.current_stream(slot_view.device).synchronize()
            dtype_id = _DTYPE_TO_ID[tensor.dtype]
            # SPEC §2.2: write sideband BEFORE publishing the cmd (cmd publish
            # is a release fence on x86-64 MAP_SHARED).
            #
            # We can't know the seq until cmd_ring.push() actually publishes;
            # but seq is deterministic = current head. Read it directly.
            future_seq = self.cmd_ring.hdr.head()
            self.write_sideband_slot(future_seq, dst_records)
            seq = self.cmd_ring.push(
                method=int(method_enum), layer=layer_idx, req_id=req_id,
                up_slot=slot, down_slot=slot, dtype_id=dtype_id,
                shape=tuple(tensor.shape), flags=MULTICAST_BIT,
            )
            assert seq == future_seq, (
                f"seq race: predicted {future_seq}, got {seq} — "
                "submit_multicast must be called single-threaded"
            )
            res = self.res_ring.pop_blocking()
            if res is None:
                raise ConnectionError("res_ring closed")
            if res["seq"] != seq:
                raise RuntimeError(
                    f"seq mismatch: sent {seq}, got {res['seq']}"
                )
            if res["status"] == 2:
                raise RuntimeError("multicast disabled at master (LOTUS_MULTICAST=0)")
            if res["status"] != 0:
                raise RuntimeError(
                    f"TEE multicast error (status={res['status']})"
                )
            out_dtype = _ID_TO_DTYPE[res["dtype_id"]]
            out = self.down_ring.slot_view(res["down_slot"], res["shape"], out_dtype)
            if out.is_cuda:
                torch.cuda.current_stream(out.device).synchronize()
            return out.clone()

    def submit_columnstream(
        self, method: str, tensor: torch.Tensor, layer_idx: int, req_id: int,
        rank: int, tp: int, *, shape_hint: tuple, dtype_hint: torch.dtype,
    ) -> torch.Tensor:
        """Submit ONE rank's column slice and wait for its normalized slice back.

        Every TP rank's vLLM worker has its own ShmRpcClient (its own conn_id,
        cmd_ring, res_ring, up_ring, down_ring). Every rank calls this with
        its own slice — the server accumulates sum_sq across tp arrivals and
        the tp-th submitter triggers the fan-out that pushes each rank's
        normalized slice to its own down_ring + res_ring.

        Returns this rank's [num_tokens, d/tp] (or [B, N, d/tp] depending on
        caller) slice on slave_device.
        """
        self._ensure_shm_ready()
        if method not in _CS_METHOD_NAME_TO_ENUM:
            raise ValueError(
                f"submit_columnstream: unknown method {method!r}; "
                f"expected one of {sorted(_CS_METHOD_NAME_TO_ENUM.keys())}"
            )
        if rank < 0 or tp <= 0 or rank >= tp or tp > 256:
            raise ValueError(
                f"submit_columnstream: invalid (rank={rank}, tp={tp})"
            )
        if not tensor.is_cuda:
            tensor = tensor.to(self.slave_device)
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        method_enum = _CS_METHOD_NAME_TO_ENUM[method]
        aux_i32 = (int(rank) & 0xFF) | ((int(tp) & 0xFF) << 8)

        with self._call_lock:
            assert self.up_ring is not None and self.cmd_ring is not None
            assert self.res_ring is not None and self.down_ring is not None
            slot = self._next_slot % PAYLOAD_RING_SIZE
            self._next_slot += 1
            slot_view = self.up_ring.slot_view(slot, tuple(tensor.shape), tensor.dtype)
            slot_view.copy_(tensor, non_blocking=False)
            if slot_view.is_cuda:
                torch.cuda.current_stream(slot_view.device).synchronize()

            dtype_id = _DTYPE_TO_ID[tensor.dtype]
            seq = self.cmd_ring.push(
                method=int(method_enum), layer=layer_idx, req_id=req_id,
                up_slot=slot, down_slot=slot, dtype_id=dtype_id,
                shape=tuple(tensor.shape),
                flags=COLUMNSTREAM_BIT,
                aux_i32=aux_i32,
            )
            # Block on res_ring. For non-last arrivals the server holds the
            # response until the tp-th submitter triggers fan-out — that's
            # the streaming barrier from the slave's perspective.
            res = self.res_ring.pop_blocking()
            if res is None:
                raise ConnectionError("res_ring closed (columnstream)")
            if res["seq"] != seq:
                raise RuntimeError(
                    f"columnstream seq mismatch: sent {seq}, got {res['seq']}"
                )
            if res["status"] != 0:
                raise RuntimeError(
                    f"columnstream RPC error (status={res['status']}, "
                    f"method={method}, rank={rank}, tp={tp})"
                )
            out_shape = res["shape"] if res["shape"] else shape_hint
            out_dtype = (
                _ID_TO_DTYPE[res["dtype_id"]]
                if res["dtype_id"] in _ID_TO_DTYPE else dtype_hint
            )
            # CROSS-PROCESS VISIBILITY (the v5 hang fix).
            #
            # Master peer-wrote our [B,N,d/tp] slice on ITS process's CUDA
            # stream and then recorded `self.cs_sync_event` on the stream
            # that ran the copy (event was opened on this slave's GPU under
            # master's CVD, so it lives in the same GPU's stream namespace
            # as the IPC bytes). Without the event wait below, downstream
            # ops here (clone, then NCCL all_gather on a separate NCCL
            # stream) could read pre-write bytes — the v5 column-stream
            # protocol forces ALL ranks to peer-read IPC simultaneously
            # before NCCL, so even one stale rank deadlocks the collective
            # (observed as ALLGATHER NumelIn=5120 Timeout, 2026-06-22).
            #
            # event.wait(stream=...) is a non-blocking enqueue on this
            # stream — kernel inserts a wait node that blocks subsequent
            # ops on this stream until master's recorded marker fires
            # (i.e. copy completed). v4 row mode is untouched and does NOT
            # use this event.
            if self.cs_sync_event is not None:
                try:
                    self.cs_sync_event.wait(
                        stream=torch.cuda.current_stream(self.slave_device)
                    )
                except Exception as e:
                    logger.warning(
                        f"submit_columnstream cs_sync_event.wait failed: "
                        f"{type(e).__name__}: {e} — falling back to "
                        f"stream synchronize"
                    )
                    torch.cuda.current_stream(self.slave_device).synchronize()
            out = self.down_ring.slot_view(res["down_slot"], out_shape, out_dtype)
            # CPU-side synchronize: ensures the cross-process wait actually
            # resolved before we hand the tensor off to caller code that may
            # launch NCCL on a different stream than slave_device's current
            # stream. The wait above only enqueues a stream-side wait node;
            # this synchronize forces the kernel to drain it on the CPU side
            # too, which is the conservative correctness option for the v5
            # bring-up. Cost: ≤100us per RPC, dwarfed by the IPC + NCCL ops.
            if out.is_cuda:
                torch.cuda.current_stream(out.device).synchronize()
            return out.clone()

    def wait_multicast_result(
        self, shape_hint: tuple, dtype_hint: torch.dtype,
    ) -> torch.Tensor:
        """Non-rank-0 wait path for a multicast cmd (SPEC §4.4).

        The master pushes a mirror res record into our res_ring after the
        peer-copy; we read it and view our own down_ring slot. shape_hint /
        dtype_hint are required because the res record carries them but we
        need to know how to view bytes (they should match the rank-0 view).
        """
        with self._call_lock:
            assert self.res_ring is not None and self.down_ring is not None
            res = self.res_ring.pop_blocking()
            if res is None:
                raise ConnectionError("res_ring closed")
            if res["status"] == 2:
                raise RuntimeError("multicast disabled at master (LOTUS_MULTICAST=0)")
            if res["status"] != 0:
                raise RuntimeError(
                    f"TEE multicast error (status={res['status']})"
                )
            out_dtype = _ID_TO_DTYPE[res["dtype_id"]] if res["dtype_id"] in _ID_TO_DTYPE else dtype_hint
            shape = res["shape"] if res["shape"] else shape_hint
            out = self.down_ring.slot_view(res["down_slot"], shape, out_dtype)
            if out.is_cuda:
                torch.cuda.current_stream(out.device).synchronize()
            return out.clone()

    def close(self) -> None:
        with self._call_lock:
            if self.cmd_ring is not None:
                self.cmd_ring.close()
            if self.res_ring is not None:
                self.res_ring.close()
            if self._cmd_ring_shm is not None:
                self._cmd_ring_shm.close()
                self._cmd_ring_shm.unlink()
                self._cmd_ring_shm = None
            if self._res_ring_shm is not None:
                self._res_ring_shm.close()
                self._res_ring_shm.unlink()
                self._res_ring_shm = None
            if self._sideband_shm is not None:
                try:
                    self._sideband_shm.close()
                except Exception:
                    pass
                self._sideband_shm = None
            if self._tcp is not None:
                self._tcp.close()
                self._tcp_connected = False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ============================================================================
# Factory
# ============================================================================

class _DualServer:
    """Run a shm server in the foreground and a TCP server in the background.

    Rationale: ShmRpcClient routes only the hot-path v4 fused ops through shm;
    everything else (init_request, get_metadata, finalize_*, clear_request_state)
    transparently falls back to TCP. So the Master must serve BOTH transports
    when LOTUS_TRANSPORT=shm — otherwise the very first RemoteTEE.__init__
    call (get_metadata) fails with ConnectionRefused.

    The TCP server runs in a daemon thread (it accepts its own connections);
    the shm server's accept loop blocks on `serve()` as the main thread.
    """
    def __init__(self, shm_server: "ShmRpcServer", tcp_server: Any):
        self.shm = shm_server
        self.tcp = tcp_server

    def serve(self) -> None:
        t = threading.Thread(
            target=self.tcp.serve, name="TcpFallbackServer", daemon=True,
        )
        t.start()
        logger.info("TCP fallback server started in background (for control-plane RPC).")
        self.shm.serve()


def make_rpc_server(
    handler: Any,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> Any:
    """Construct an RPC server based on LOTUS_TRANSPORT env (tcp | shm).

    Default is "tcp" (legacy tensor_rpc.RPCServer) to preserve current behavior.
    For shm: returns a dual server (shm + tcp) so control-plane RPCs that
    ShmRpcClient routes to TCP fallback can land somewhere.
    """
    transport = os.environ.get("LOTUS_TRANSPORT", "tcp").lower()
    if transport == "tcp":
        from tensor_rpc import RPCServer
        return RPCServer(handler, host=host or "0.0.0.0", port=port or 50051)
    if transport == "shm":
        handshake = os.environ.get("LOTUS_HANDSHAKE_SOCK", DEFAULT_HANDSHAKE_SOCK)
        from tensor_rpc import RPCServer
        shm_server = ShmRpcServer(handler, handshake_sock=handshake)
        tcp_server = RPCServer(handler, host=host or "0.0.0.0", port=port or 50051)
        return _DualServer(shm_server, tcp_server)
    raise ValueError(
        f"unknown LOTUS_TRANSPORT={transport!r} (expected 'tcp' or 'shm')"
    )


def make_rpc_client(
    host: Optional[str] = None,
    port: Optional[int] = None,
    slave_device: Optional[torch.device] = None,
) -> Any:
    transport = os.environ.get("LOTUS_TRANSPORT", "tcp").lower()
    if transport == "tcp":
        from tensor_rpc import RPCClient
        return RPCClient(host or "127.0.0.1", port or 50051)
    if transport == "shm":
        handshake = os.environ.get("LOTUS_HANDSHAKE_SOCK", DEFAULT_HANDSHAKE_SOCK)
        return ShmRpcClient(
            handshake_sock=handshake,
            tcp_host=host or "127.0.0.1",
            tcp_port=port or 50051,
            slave_device=slave_device,
        )
    raise ValueError(
        f"unknown LOTUS_TRANSPORT={transport!r} (expected 'tcp' or 'shm')"
    )
