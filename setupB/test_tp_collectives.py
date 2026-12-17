"""Exercise real two-process CPU collectives with packed requests."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _rank(rank, url):
    import lotus_tp_boundary as tp
    dist.init_process_group("gloo", init_method=url, world_size=2, rank=rank,
                            timeout=timedelta(seconds=30))
    tp._group = lambda: dist.group.WORLD
    try:
        calls = []

        def pair(x, idx, req_id):
            assert rank == 0
            calls.append(req_id)
            return x + req_id, x - idx

        batch = ((13, 2), (21, 1))
        x = torch.ones(1, 3, 8)
        norm, skip = tp.tee_call_rank0_tensor_tuple(
            pair, x, 2, gpu_device="cpu", shape_hints=(x.shape,) * 2,
            dtype_hints=(x.dtype,) * 2, n_tensors=2, req_id=batch)
        assert calls == ([13, 21] if rank == 0 else [])
        assert norm[0, :, 0].tolist() == [14., 14., 22.]
        torch.testing.assert_close(skip, -x)
        mlp = tp.tee_call_multicast_tensor(
            lambda h, idx, req_id: h * idx, norm + skip, 2, gpu_device="cpu",
            shape_hint=x.shape, dtype_hint=x.dtype, req_id=batch)
        torch.testing.assert_close(mlp, 2 * (norm + skip))
        logits = tp.tee_finalize_rank0(lambda h, req_id: h[:, :, :4], mlp,
                                       gpu_device="cpu", req_id=batch)
        torch.testing.assert_close(logits, mlp[:, :, :4])
        response = tp._call(lambda: (x, ({1: {"gamma_q": x[0]}},)), "cpu")
        torch.testing.assert_close(response[1][0][1]["gamma_q"], x[0])
        with pytest.raises(RuntimeError, match="bad shape"):
            tp._call(lambda: (_ for _ in ()).throw(ValueError("bad shape")), "cpu")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_ranks(tmp_path):
    mp.spawn(_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
