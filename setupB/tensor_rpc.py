"""
Network tensor transfer layer for distributed LOTUS.

Uses raw TCP with length-prefix framing and a custom binary serializer
that transmits tensor data as raw bytes (avoiding pickle overhead).
Both sides are trusted (TEE trust boundary is TDX, not the protocol).
"""

import io
import itertools
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch
import numpy as np

logger = logging.getLogger(__name__)

HEADER_FMT = ">I"  # 4-byte big-endian unsigned int
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAX_MSG_SIZE = 1 << 30  # 1 GiB safety limit


@dataclass
class RpcByteStats:
    """Opt-in wire-byte accounting for communication benchmarks.

    Counters include the 4-byte framing header so reported wire bytes match
    what an on-path observer would see. State is thread-local because each
    RPC connection is served by its own thread.
    """

    tx_messages: int = 0
    rx_messages: int = 0
    tx_bytes: int = 0
    rx_bytes: int = 0

    def record_send(self, nbytes: int) -> None:
        self.tx_messages += 1
        self.tx_bytes += int(nbytes)

    def record_recv(self, nbytes: int) -> None:
        self.rx_messages += 1
        self.rx_bytes += int(nbytes)

    def snapshot(self) -> dict:
        return {
            "tx_messages": self.tx_messages,
            "rx_messages": self.rx_messages,
            "tx_bytes": self.tx_bytes,
            "rx_bytes": self.rx_bytes,
        }


_stats_local = threading.local()


def set_rpc_stats(stats: Optional[RpcByteStats]) -> Optional[RpcByteStats]:
    """Install (or clear, with None) the thread-local byte counter."""
    previous = getattr(_stats_local, "stats", None)
    _stats_local.stats = stats
    return previous


def get_rpc_stats() -> Optional[RpcByteStats]:
    return getattr(_stats_local, "stats", None)

# ===== Fast binary serializer for tensor-heavy RPC =====
#
# Type tags (1 byte each):
_TAG_NONE = 0
_TAG_BOOL = 1
_TAG_INT = 2
_TAG_FLOAT = 3
_TAG_STR = 4
_TAG_TENSOR = 5
_TAG_TUPLE = 6
_TAG_LIST = 7
_TAG_DICT = 8
# Tag 9 (legacy pickle) is deliberately unsupported.

# Tensor dtype mapping (1 byte)
_DTYPE_TO_ID = {
    torch.float32: 0, torch.float64: 1, torch.float16: 2,
    torch.bfloat16: 3, torch.int32: 4, torch.int64: 5,
    torch.int16: 6, torch.int8: 7, torch.uint8: 8, torch.bool: 9,
}
_ID_TO_DTYPE = {v: k for k, v in _DTYPE_TO_ID.items()}


def _write_obj(buf: io.BytesIO, obj: Any) -> None:
    """Write one object to buffer in binary format."""
    if obj is None:
        buf.write(b'\x00')
    elif isinstance(obj, bool):
        buf.write(b'\x01')
        buf.write(b'\x01' if obj else b'\x00')
    elif isinstance(obj, int):
        buf.write(b'\x02')
        # u64 req_id values may exceed signed int64; pack as two's-complement q.
        u = int(obj) & 0xFFFFFFFFFFFFFFFF
        signed = u if u < (1 << 63) else u - (1 << 64)
        buf.write(struct.pack(">q", signed))
    elif isinstance(obj, float):
        buf.write(b'\x03')
        buf.write(struct.pack(">d", obj))
    elif isinstance(obj, str):
        buf.write(b'\x04')
        encoded = obj.encode("utf-8")
        buf.write(struct.pack(">I", len(encoded)))
        buf.write(encoded)
    elif isinstance(obj, torch.Tensor):
        t = obj.detach().contiguous().cpu()
        dtype_id = _DTYPE_TO_ID.get(t.dtype)
        if dtype_id is None:
            raise TypeError(f"unsupported tensor dtype: {t.dtype}")
        buf.write(b'\x05')
        shape = t.shape
        buf.write(struct.pack(">B", dtype_id))
        buf.write(struct.pack(">B", len(shape)))
        for s in shape:
            buf.write(struct.pack(">I", s))
        # bfloat16 has no numpy equivalent — use raw storage bytes
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.int16).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        buf.write(struct.pack(">I", len(raw)))
        buf.write(raw)
    elif isinstance(obj, tuple):
        buf.write(b'\x06')
        buf.write(struct.pack(">I", len(obj)))
        for item in obj:
            _write_obj(buf, item)
    elif isinstance(obj, list):
        buf.write(b'\x07')
        buf.write(struct.pack(">I", len(obj)))
        for item in obj:
            _write_obj(buf, item)
    elif isinstance(obj, dict):
        buf.write(b'\x08')
        buf.write(struct.pack(">I", len(obj)))
        for k, v in obj.items():
            _write_obj(buf, k)
            _write_obj(buf, v)
    else:
        raise TypeError(f"unsupported RPC type: {type(obj).__name__}")


def _read_obj(buf: io.BytesIO) -> Any:
    """Read one object from buffer."""
    tag = buf.read(1)[0]
    if tag == _TAG_NONE:
        return None
    elif tag == _TAG_BOOL:
        return buf.read(1)[0] != 0
    elif tag == _TAG_INT:
        signed = struct.unpack(">q", buf.read(8))[0]
        return signed if signed >= 0 else signed + (1 << 64)
    elif tag == _TAG_FLOAT:
        return struct.unpack(">d", buf.read(8))[0]
    elif tag == _TAG_STR:
        slen = struct.unpack(">I", buf.read(4))[0]
        return buf.read(slen).decode("utf-8")
    elif tag == _TAG_TENSOR:
        dtype_id = buf.read(1)[0]
        ndim = buf.read(1)[0]
        shape = tuple(struct.unpack(">I", buf.read(4))[0] for _ in range(ndim))
        raw_len = struct.unpack(">I", buf.read(4))[0]
        raw = buf.read(raw_len)
        dtype = _ID_TO_DTYPE[dtype_id]
        if dtype == torch.bfloat16:
            # bfloat16 has no numpy equivalent — reconstruct from raw storage
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
            return t.reshape(shape).clone()
        np_dtype = torch.empty(0, dtype=dtype).numpy().dtype
        arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
        return torch.from_numpy(arr.copy())
    elif tag == _TAG_TUPLE:
        n = struct.unpack(">I", buf.read(4))[0]
        return tuple(_read_obj(buf) for _ in range(n))
    elif tag == _TAG_LIST:
        n = struct.unpack(">I", buf.read(4))[0]
        return [_read_obj(buf) for _ in range(n)]
    elif tag == _TAG_DICT:
        n = struct.unpack(">I", buf.read(4))[0]
        return {_read_obj(buf): _read_obj(buf) for _ in range(n)}
    else:
        raise ValueError(f"Unknown tag: {tag}")


def serialize(obj: Any) -> bytes:
    """Serialize arbitrary Python object to bytes using fast binary format."""
    buf = io.BytesIO()
    _write_obj(buf, obj)
    return buf.getvalue()


def deserialize(data: bytes) -> Any:
    """Deserialize bytes back to Python object."""
    buf = io.BytesIO(data)
    return _read_obj(buf)


def send_msg(sock: socket.socket, data: bytes) -> None:
    """Send a length-prefixed message over a socket."""
    length = len(data)
    header = struct.pack(HEADER_FMT, length)
    sock.sendall(header + data)
    stats = get_rpc_stats()
    if stats is not None:
        stats.record_send(HEADER_SIZE + length)


def recv_msg(sock: socket.socket) -> bytes:
    """Receive a length-prefixed message from a socket."""
    header = _recv_exact(sock, HEADER_SIZE)
    if not header:
        raise ConnectionError("Connection closed while reading header")
    (length,) = struct.unpack(HEADER_FMT, header)
    if length > MAX_MSG_SIZE:
        raise ValueError(f"Message too large: {length} bytes")
    payload = _recv_exact(sock, length)
    stats = get_rpc_stats()
    if stats is not None:
        stats.record_recv(HEADER_SIZE + length)
    return payload


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Receive exactly n bytes from socket."""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(min(remaining, 1 << 20))  # 1 MiB chunks
        if not chunk:
            raise ConnectionError(f"Connection closed, {remaining} bytes remaining")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class RPCClient:
    """Client that sends RPC calls to a TEE server."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.sock = None
        # Phase 3.5a R8 fix (2026-06-23): one TCP socket cannot interleave
        # writes from multiple threads — the framed (send_msg, recv_msg)
        # sequence MUST be atomic per call or concurrent callers will see
        # garbled bytes / out-of-order responses. The smoke test's
        # test_two_concurrent shares one RemoteTEE across two threads and
        # expects "RemoteTEE locks per call internally if needed"
        # (test_b_gt_1_smoke.py docstring); that contract is enforced here.
        # The per-req state mux on the Master side is unaffected — this is
        # purely a transport-level critical section.
        self._call_lock = threading.Lock()

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.host, self.port))
        logger.info(f"Connected to TEE server at {self.host}:{self.port}")

    def call(self, method: str, *args, **kwargs) -> Any:
        """Send an RPC call and return the result."""
        if self.sock is None:
            with self._call_lock:
                if self.sock is None:
                    self.connect()

        with self._call_lock:
            t0 = time.perf_counter()
            request = (method, args, kwargs)
            send_msg(self.sock, serialize(request))
            t_send = time.perf_counter()

            response_data = recv_msg(self.sock)
            t_recv = time.perf_counter()

        result = deserialize(response_data)
        t_deser = time.perf_counter()

        if isinstance(result, dict) and result.get("__error__"):
            raise RuntimeError(f"TEE server error: {result['__error__']}")

        logger.debug(
            f"RPC {method}: send={1000*(t_send-t0):.1f}ms "
            f"network={1000*(t_recv-t_send):.1f}ms "
            f"deser={1000*(t_deser-t_recv):.1f}ms "
            f"total={1000*(t_deser-t0):.1f}ms "
            f"payload={len(response_data)/1024:.1f}KB"
        )
        return result

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None

    def __del__(self):
        self.close()


class RPCServer:
    """Server that dispatches RPC calls to a handler object."""

    _STATELESS_METHODS = {"get_metadata", "get_config_dict"}

    def __init__(
        self, handler: Any, host: str = "0.0.0.0", port: int = 50051,
        backlog: int = 128,
    ):
        self.handler = handler
        self.host = host
        self.port = port
        self.backlog = backlog
        self._state_lock = threading.RLock()
        self._conn_ids = itertools.count(1)

    def serve(self):
        """Listen and serve RPC calls from multiple vLLM worker processes.

        Public metadata calls can run concurrently. Calls that mutate or
        depend on TEE request state are serialized by _state_lock because the
        current TEE implementation stores beta/Pi_s/residual/KV state globally.
        """
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind((self.host, self.port))
        server_sock.listen(self.backlog)
        logger.info(
            f"TEE RPC server listening on {self.host}:{self.port} "
            f"(backlog={self.backlog})"
        )

        while True:
            client_sock, addr = server_sock.accept()
            client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn_id = next(self._conn_ids)
            logger.info(f"Client #{conn_id} connected from {addr}")
            thread = threading.Thread(
                target=self._handle_client_lifecycle,
                args=(client_sock, addr, conn_id),
                daemon=True,
            )
            thread.start()

    def _handle_client_lifecycle(
        self, sock: socket.socket, addr: tuple[str, int], conn_id: int,
    ) -> None:
        try:
            self._handle_client(sock, conn_id)
        except ConnectionError:
            logger.info(f"Client #{conn_id} {addr} disconnected")
        except Exception as e:
            logger.error(f"Error handling client #{conn_id} {addr}: {e}")
        finally:
            sock.close()
            abort = getattr(self.handler, "abort_forward", None)
            if abort is not None:
                try:
                    abort()
                except Exception as e:
                    logger.warning(f"abort_forward after client #{conn_id} disconnect: {e}")

    def _handle_client(self, sock: socket.socket, conn_id: int):
        """Handle one client connection, processing RPC calls sequentially."""
        while True:
            request_data = recv_msg(sock)
            method, args, kwargs = deserialize(request_data)

            t0 = time.perf_counter()
            try:
                if not isinstance(method, str) or method.startswith("_"):
                    raise ValueError("invalid RPC method")
                func = getattr(self.handler, method)
                if method in self._STATELESS_METHODS:
                    result = func(*args, **kwargs)
                else:
                    with self._state_lock:
                        result = func(*args, **kwargs)
            except Exception as e:
                logger.error(f"Error in RPC {method} from client #{conn_id}: {e}")
                result = {"__error__": str(e)}

            t_compute = time.perf_counter()
            response = serialize(result)
            send_msg(sock, response)
            t_done = time.perf_counter()

            logger.debug(
                f"RPC {method} client=#{conn_id}: compute={1000*(t_compute-t0):.1f}ms "
                f"serialize+send={1000*(t_done-t_compute):.1f}ms "
                f"response={len(response)/1024:.1f}KB"
            )
