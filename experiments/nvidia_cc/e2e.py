"""Contracts and streaming helpers for serving-level TTFT/TPOT runs."""

import json
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .records import utc_now_iso


@dataclass
class E2ERecord:
    run_id: str
    hardware: str
    cc_state: str
    mode: str
    backend: str
    model: str
    model_revision: str
    dtype: str
    context_length: int
    input_hash: str
    request_index: int
    generated_tokens: int
    ttft_us: float
    tpot_us: List[float]
    total_time_us: float
    nvml_peak_per_gpu_bytes: Dict[str, int]
    nvml_peak_sum_bytes: int
    nvml_peak_max_rank_bytes: int
    timestamp_utc: str = field(default_factory=utc_now_iso)
    record_type: str = "end_to_end"
    metric_scope: str = "end_to_end"
    schema_version: str = "1.0.0"

    def validate(self) -> None:
        if self.record_type != "end_to_end" or self.metric_scope != "end_to_end":
            raise ValueError("invalid end-to-end record type")
        if self.context_length <= 0 or self.generated_tokens <= 0:
            raise ValueError("token counts must be positive")
        if self.ttft_us < 0 or self.total_time_us < self.ttft_us:
            raise ValueError("invalid request timing")
        if len(self.tpot_us) != max(0, self.generated_tokens - 1):
            raise ValueError("TPOT sample count does not match generated tokens")
        if any(value < 0 for value in self.tpot_us):
            raise ValueError("TPOT samples must be non-negative")
        peaks = list(self.nvml_peak_per_gpu_bytes.values())
        if self.nvml_peak_sum_bytes != sum(peaks):
            raise ValueError("NVML sum derivation mismatch")
        if self.nvml_peak_max_rank_bytes != (max(peaks) if peaks else 0):
            raise ValueError("NVML max-rank derivation mismatch")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)


def parse_sse_data(lines: Iterable[bytes]) -> Iterable[Dict[str, Any]]:
    """Yield JSON payloads from an OpenAI-compatible SSE byte stream."""
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="strict").strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        yield json.loads(payload)


def streamed_token_times(
    events: Iterable[Dict[str, Any]],
    start_ns: int,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> List[int]:
    """Record arrival time for each non-empty streamed completion delta."""
    arrivals: List[int] = []
    for event in events:
        choices = event.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        text = choice.get("text")
        if text is None:
            text = (choice.get("delta") or {}).get("content")
        token_ids = choice.get("token_ids")
        logprob_tokens = (choice.get("logprobs") or {}).get("tokens")
        emitted = (
            len(token_ids) if token_ids else
            len(logprob_tokens) if logprob_tokens else
            (1 if text else 0)
        )
        if emitted == 0:
            continue
        now = clock_ns()
        arrivals.extend([now] * emitted)
    if not arrivals:
        raise RuntimeError("stream completed without a generated token")
    if arrivals[0] < start_ns:
        raise RuntimeError("non-monotonic streaming clock")
    return arrivals


def timing_from_arrivals(
    start_ns: int,
    end_ns: int,
    arrivals: Sequence[int],
) -> Dict[str, Any]:
    if not arrivals:
        raise ValueError("at least one arrival is required")
    return {
        "generated_tokens": len(arrivals),
        "ttft_us": (arrivals[0] - start_ns) / 1000.0,
        "tpot_us": [
            (arrivals[index] - arrivals[index - 1]) / 1000.0
            for index in range(1, len(arrivals))
        ],
        "total_time_us": (end_ns - start_ns) / 1000.0,
    }


def query_nvml_memory() -> Dict[str, int]:
    result = subprocess.run(
        [
            "nvidia-smi", "--query-gpu=uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        return {}
    values: Dict[str, int] = {}
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            continue
        try:
            values[fields[0]] = int(float(fields[1])) * 1024 * 1024
        except ValueError:
            continue
    return values


class NvmlPeakSampler:
    """Poll whole-device memory while one request is in flight."""

    def __init__(
        self,
        interval_seconds: float = 0.01,
        query: Callable[[], Dict[str, int]] = query_nvml_memory,
    ):
        self.interval_seconds = interval_seconds
        self.query = query
        self.peaks: Dict[str, int] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _sample(self) -> None:
        while not self._stop.is_set():
            for uuid, memory in self.query().items():
                self.peaks[uuid] = max(self.peaks.get(uuid, 0), memory)
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> "NvmlPeakSampler":
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4))
        for uuid, memory in self.query().items():
            self.peaks[uuid] = max(self.peaks.get(uuid, 0), memory)
        return False


def summarize_tpot(records: Sequence[E2ERecord]) -> Dict[str, Optional[float]]:
    values = [value for record in records for value in record.tpot_us]
    if not values:
        return {"median_us": None, "p95_us": None}
    ordered = sorted(values)
    p95_index = max(
        0,
        min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999999) - 1),
    )
    return {
        "median_us": float(statistics.median(ordered)),
        "p95_us": float(ordered[p95_index]),
    }
