"""CUDA timing and allocator-memory collectors with injectable backends."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional


def _load_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for CUDA collection") from exc
    return torch


def _stream_identifier(stream: Any) -> int:
    value = getattr(stream, "cuda_stream", None)
    if value is None:
        return id(stream)
    try:
        return int(value)
    except (TypeError, ValueError):
        return id(stream)


@dataclass
class TimingSample:
    operator: str
    layer_id: int
    call_index: int
    device_index: int
    stream_id: int
    cuda_time_us: float
    metadata: Dict[str, Any]


@dataclass
class _PendingTiming:
    operator: str
    layer_id: int
    call_index: int
    device_index: int
    stream_id: int
    start_event: Any
    end_event: Any
    metadata: Dict[str, Any]


class _TimingToken:
    def __init__(self, pending: _PendingTiming):
        self.pending = pending
        self.closed = False


class CudaEventCollector:
    """Record CUDA Events per leaf and synchronize only when flushed."""

    def __init__(self, device: Optional[int] = None, torch_module: Any = None):
        self._torch = torch_module if torch_module is not None else _load_torch()
        self.device = (
            int(device)
            if device is not None
            else int(self._torch.cuda.current_device())
        )
        self._pending: List[_PendingTiming] = []
        self._next_call_index = 0

    def begin(
        self,
        operator: str,
        layer_id: int,
        call_index: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> _TimingToken:
        stream = self._torch.cuda.current_stream(self.device)
        start = self._torch.cuda.Event(enable_timing=True)
        end = self._torch.cuda.Event(enable_timing=True)
        if call_index is None:
            call_index = self._next_call_index
            self._next_call_index += 1
        start.record(stream)
        return _TimingToken(
            _PendingTiming(
                operator=operator,
                layer_id=int(layer_id),
                call_index=int(call_index),
                device_index=self.device,
                stream_id=_stream_identifier(stream),
                start_event=start,
                end_event=end,
                metadata=dict(metadata or {}),
            )
        )

    def end(self, token: _TimingToken) -> None:
        if token.closed:
            raise RuntimeError("timing token was already ended")
        stream = self._torch.cuda.current_stream(self.device)
        if _stream_identifier(stream) != token.pending.stream_id:
            raise RuntimeError("operator ended on a different CUDA stream")
        token.pending.end_event.record(stream)
        token.closed = True
        self._pending.append(token.pending)

    @contextmanager
    def measure(
        self,
        operator: str,
        layer_id: int,
        call_index: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Iterator[None]:
        token = self.begin(operator, layer_id, call_index, metadata)
        try:
            yield
        except Exception:
            token.closed = True
            raise
        else:
            self.end(token)

    def flush(self) -> List[TimingSample]:
        if not self._pending:
            return []
        self._torch.cuda.synchronize(self.device)
        samples = [
            TimingSample(
                operator=item.operator,
                layer_id=item.layer_id,
                call_index=item.call_index,
                device_index=item.device_index,
                stream_id=item.stream_id,
                cuda_time_us=float(
                    item.start_event.elapsed_time(item.end_event)
                )
                * 1000.0,
                metadata=dict(item.metadata),
            )
            for item in self._pending
        ]
        self._pending = []
        return samples

    @property
    def pending_count(self) -> int:
        return len(self._pending)


@dataclass
class MemorySample:
    operator: str
    layer_id: int
    call_index: int
    device_index: int
    allocated_before_bytes: int
    allocated_after_bytes: int
    reserved_before_bytes: int
    reserved_after_bytes: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    temporary_peak_bytes: int
    net_allocated_bytes: int
    resident_delta_bytes: int
    metadata: Dict[str, Any]


@dataclass
class _MemoryStart:
    operator: str
    layer_id: int
    call_index: int
    allocated_before_bytes: int
    reserved_before_bytes: int
    metadata: Dict[str, Any]
    closed: bool = False


class CudaMemoryCollector:
    """Synchronizing allocator sampler for the independent memory pass."""

    def __init__(
        self,
        device: Optional[int] = None,
        torch_module: Any = None,
        model_baseline_allocated_bytes: Optional[int] = None,
    ):
        self._torch = torch_module if torch_module is not None else _load_torch()
        self.device = (
            int(device)
            if device is not None
            else int(self._torch.cuda.current_device())
        )
        if model_baseline_allocated_bytes is None:
            self._torch.cuda.synchronize(self.device)
            model_baseline_allocated_bytes = int(
                self._torch.cuda.memory_allocated(self.device)
            )
        self.model_baseline_allocated_bytes = int(
            model_baseline_allocated_bytes
        )
        self.samples: List[MemorySample] = []
        self._next_call_index = 0

    def begin(
        self,
        operator: str,
        layer_id: int,
        call_index: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> _MemoryStart:
        self._torch.cuda.synchronize(self.device)
        allocated = int(self._torch.cuda.memory_allocated(self.device))
        reserved = int(self._torch.cuda.memory_reserved(self.device))
        self._torch.cuda.reset_peak_memory_stats(self.device)
        if call_index is None:
            call_index = self._next_call_index
            self._next_call_index += 1
        return _MemoryStart(
            operator=operator,
            layer_id=int(layer_id),
            call_index=int(call_index),
            allocated_before_bytes=allocated,
            reserved_before_bytes=reserved,
            metadata=dict(metadata or {}),
        )

    def end(self, token: _MemoryStart) -> MemorySample:
        if token.closed:
            raise RuntimeError("memory token was already ended")
        self._torch.cuda.synchronize(self.device)
        allocated_after = int(self._torch.cuda.memory_allocated(self.device))
        reserved_after = int(self._torch.cuda.memory_reserved(self.device))
        peak_allocated = int(self._torch.cuda.max_memory_allocated(self.device))
        peak_reserved = int(self._torch.cuda.max_memory_reserved(self.device))
        token.closed = True
        sample = MemorySample(
            operator=token.operator,
            layer_id=token.layer_id,
            call_index=token.call_index,
            device_index=self.device,
            allocated_before_bytes=token.allocated_before_bytes,
            allocated_after_bytes=allocated_after,
            reserved_before_bytes=token.reserved_before_bytes,
            reserved_after_bytes=reserved_after,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
            temporary_peak_bytes=(
                peak_allocated - token.allocated_before_bytes
            ),
            net_allocated_bytes=(
                allocated_after - token.allocated_before_bytes
            ),
            resident_delta_bytes=(
                allocated_after - self.model_baseline_allocated_bytes
            ),
            metadata=dict(token.metadata),
        )
        self.samples.append(sample)
        return sample

    @contextmanager
    def measure(
        self,
        operator: str,
        layer_id: int,
        call_index: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Iterator[None]:
        token = self.begin(operator, layer_id, call_index, metadata)
        try:
            yield
        except Exception:
            token.closed = True
            raise
        else:
            self.end(token)
