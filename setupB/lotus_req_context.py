"""Resolve request ownership in vLLM's actual packed-token order."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import hashlib

_current = ContextVar("lotus_request", default=0)
_scheduled = ContextVar("lotus_scheduled", default=None)


_warmup = ContextVar("lotus_warmup", default=False)


def in_warmup():
    return _warmup.get()


def request_key(name):
    # Keep the sign bit clear across the TCP int64 and SHM uint64 encodings.
    digest = hashlib.blake2b(str(name).encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "big") & ((1 << 63) - 1)) or 1


@contextmanager
def set_current_req_id(req_id):
    token = _current.set(req_id)
    try:
        yield
    finally:
        _current.reset(token)


def get_current_req_id():
    return _current.get()


def try_extract_vllm_req_id():
    context = _scheduled.get()
    if context is None:
        return get_current_req_id()
    runner, counts = context
    if not counts:
        return 0
    # execute_model updates input_batch before calling the model. Scheduler
    # dict order can differ from the order after compaction/reordering.
    order = runner.input_batch.req_ids
    packed = tuple((request_key(name), int(counts[name])) for name in order
                   if name in counts and counts[name] > 0)
    if sum(n for _, n in packed) != sum(counts.values()):
        raise RuntimeError("vLLM request metadata does not cover the scheduled tokens")
    return packed


def slices(req_id, n_tokens):
    if not isinstance(req_id, tuple):
        return [(req_id, slice(0, n_tokens))]
    if sum(n for _, n in req_id) != n_tokens:
        raise ValueError("unexpected padding or incomplete vLLM batch")
    parts = []
    offset = 0
    for key, count in req_id:
        parts.append((key, slice(offset, offset + count)))
        offset += count
    return parts


def install_vllm_req_id_hook():
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    original = GPUModelRunner.execute_model
    if getattr(original, "_lotus_context", False):
        return

    @wraps(original)
    def execute(self, scheduler_output, *args, **kwargs):
        token = _scheduled.set((self, scheduler_output.num_scheduled_tokens))
        try:
            return original(self, scheduler_output, *args, **kwargs)
        finally:
            _scheduled.reset(token)

    execute._lotus_context = True
    original_dummy = GPUModelRunner._dummy_run

    @wraps(original_dummy)
    def dummy(self, *args, **kwargs):
        token = _warmup.set(True)
        try:
            return original_dummy(self, *args, **kwargs)
        finally:
            _warmup.reset(token)

    GPUModelRunner._dummy_run = dummy
    GPUModelRunner.execute_model = execute
