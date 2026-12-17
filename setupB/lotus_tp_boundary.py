"""One TEE caller per TP group. PP stages use their own local group leader."""
import torch
import torch.distributed as dist

from lotus_req_context import get_current_req_id, slices
from tensor_rpc import serialize, deserialize


def local_heads(heads, kv_heads, tp):
    """vLLM partitions Q heads and either shards or replicates GQA KV heads."""
    if min(heads, kv_heads, tp) < 1 or heads % kv_heads or heads % tp or max(kv_heads, tp) % min(kv_heads, tp):
        raise ValueError("incompatible head counts for tensor parallelism")
    return heads // tp, max(1, kv_heads // tp)


def _group():
    if not dist.is_initialized():
        return None
    from vllm.distributed import get_tp_group
    return get_tp_group().device_group


def _leader(group):
    return group is None or dist.get_rank(group) == 0


def _call(fn, device, shapes=None, dtypes=None):
    group = _group()
    if group is None or dist.get_world_size(group) == 1:
        return fn()
    source = dist.get_global_rank(group, 0)
    leader = _leader(group)
    # Broadcast status even on failure. Peers must not wait for missing data.
    tensors = []

    def encode(x):
        if isinstance(x, torch.Tensor):
            tensors.append(x)
            return ("tensor", tuple(x.shape), str(x.dtype).split(".")[-1])
        if isinstance(x, dict):
            return ("dict", {k: encode(v) for k, v in x.items()})
        if isinstance(x, tuple):
            return ("tuple", tuple(encode(v) for v in x))
        if x is None:
            return ("none",)
        raise TypeError("unexpected TEE response")

    if leader:
        try:
            result = fn()
            if shapes is None:
                meta = serialize(encode(result))
            else:
                tensors = list(result) if isinstance(result, tuple) else [result]
                if [tuple(t.shape) for t in tensors] != list(shapes):
                    raise ValueError("TEE response shape mismatch")
                meta = b""
            status = len(meta)
        except Exception as exc:
            meta = str(exc).encode() or b"TEE call failed"
            status = -len(meta)
    header = torch.tensor([status if leader else 0], device=device, dtype=torch.int64)
    dist.broadcast(header, source, group=group)
    status = int(header.item())
    if status:
        payload = (torch.frombuffer(bytearray(meta), dtype=torch.uint8).to(device) if leader
                   else torch.empty(abs(status), device=device, dtype=torch.uint8))
        dist.broadcast(payload, source, group=group)
        data = payload.cpu().numpy().tobytes()
        if status < 0:
            raise RuntimeError(data.decode())
        tree = deserialize(data)

    it = iter(tensors)

    def transfer(shape, dtype):
        value = (next(it).to(device=device, dtype=dtype).contiguous() if leader
                 else torch.empty(shape, dtype=dtype, device=device))
        dist.broadcast(value, source, group=group)
        return value

    def decode(item):
        if item[0] == "tensor":
            return transfer(item[1], getattr(torch, item[2]))
        if item[0] == "dict":
            return {k: decode(v) for k, v in item[1].items()}
        if item[0] == "tuple":
            return tuple(decode(v) for v in item[1])
        return None

    if shapes is None:
        return decode(tree)
    values = tuple(transfer(s, d) for s, d in zip(shapes, dtypes))
    return values[0] if len(values) == 1 else values


def tee_init_request_rank0(fn, *, token_ids, position_ids, cache_position,
                           gpu_device, has_qk_gamma, req_id):
    def init():
        hidden, gammas = [], []
        for key, span in slices(req_id, token_ids.shape[1]):
            pos = cache_position[span]
            if pos[0].item() == 0:
                fn.__self__.reset_kv_cache(req_id=key)
            elif len(pos) > 1:
                raise ValueError("chunked prefill is disabled for the review runner")
            h, gamma = fn(token_ids=token_ids[:, span], position_ids=position_ids[:, span],
                          cache_position=pos, req_id=key)
            hidden.append(h)
            if has_qk_gamma:
                gammas.append(gamma)
        return torch.cat(hidden, dim=1), tuple(gammas)
    return _call(init, gpu_device)


def _layer(fn, x, idx, req_id):
    parts = [fn(x[:, span], idx, req_id=key) for key, span in slices(req_id, x.shape[1])]
    if isinstance(parts[0], tuple):
        return tuple(torch.cat(group, dim=1) for group in zip(*parts))
    return torch.cat(parts, dim=1)


def tee_call_rank0_tensor_tuple(fn, x, idx, *, gpu_device, n_tensors, shape_hints,
                                dtype_hints, req_id):
    if len(shape_hints) != n_tensors or len(dtype_hints) != n_tensors:
        raise ValueError("incorrect number of hints")
    return _call(lambda: _layer(fn, x, idx, req_id), gpu_device, shape_hints, dtype_hints)


def tee_call_multicast_tensor(fn, x, idx, *, gpu_device, shape_hint, dtype_hint, req_id):
    return _call(lambda: _layer(fn, x, idx, req_id), gpu_device, (shape_hint,), (dtype_hint,))


def tee_call_columnstream_tensor(fn, x, idx, *, input_is_sliced, **kwargs):
    # Compatibility path for the optional column-sharded projection.
    if input_is_sliced:
        group = _group()
        chunks = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
        dist.all_gather(chunks, x.contiguous(), group=group)
        x = torch.cat(chunks, dim=-1)
    return tee_call_multicast_tensor(fn, x, idx, **kwargs)


def tee_finalize_rank0(fn, x, *, gpu_device, req_id):
    return _call(lambda: torch.cat([fn(x[:, span], req_id=key)
                                    for key, span in slices(req_id, x.shape[1])], dim=1), gpu_device)


def _keys(req_id):
    return [key for key, _ in req_id] if isinstance(req_id, tuple) else [req_id]


def tee_clear_rank0(fn, *, req_id):
    if _leader(_group()):
        for key in _keys(req_id):
            fn(req_id=key)


def tee_fetch_encrypted_qk_gamma_rank0(fn, gpu_device):
    return _call(lambda: tuple(fn(req_id=k) for k in _keys(get_current_req_id())), gpu_device)
