"""
ColumnSliceLinear — RowParallel with reduce-scatter instead of all-reduce.

Used by LOTUS column-streaming TEE protocol (LOTUS_TP_MODE=columnstream).
The row-parallel baseline uses vLLM's stock RowParallelLinear which all-reduces
the partial sum so every rank holds the full [num_tokens, output_size]; rank-0
then ships the whole tensor to Master for RMSNorm.

Column-streaming keeps each rank holding ONLY its own column slice
[num_tokens, output_size/tp] and streams that slice independently to Master.
The slave-slave collective changes from all-reduce (≈ 2 ring traversals) to
reduce-scatter (≈ 1 ring traversal) — see docs/COLUMN_STREAMING_DESIGN.md §6.

Math invariant (RowParallel produces partial sum per rank; full output is
sum across ranks):
    full[t, j]            = Σ_k partial_k[t, j]           ∀j ∈ [0, d_out)
    rank_r's slice[t, j′] = full[t, r·chunk + j′]         ∀j′ ∈ [0, chunk)
                          = Σ_k partial_k[t, r·chunk + j′]
This is exactly what reduce_scatter on the column-group axis produces.

LOTUS o_proj / down_proj both pass bias=False; this class enforces that.
"""

from __future__ import annotations

import logging
import os
import torch
import torch.distributed

from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.model_executor.layers.linear import RowParallelLinear

logger = logging.getLogger(__name__)
_DIAG_CS_LINEAR = os.environ.get("LOTUS_DIAG_CS_LINEAR", "1") not in ("0", "false", "no")


class ColumnSliceLinear(RowParallelLinear):
    """RowParallel + reduce-scatter producing per-rank column slice output.

    Constructor accepts the same positional / keyword arguments as
    `RowParallelLinear`; `reduce_results` is forced to False and `bias` is
    forced to False (LOTUS o_proj / down_proj are bias-less). At TP=1 the
    reduce-scatter is a no-op and the layer degenerates to a local matmul.
    """

    def __init__(self, *args, **kwargs):
        kwargs["reduce_results"] = False
        kwargs["bias"] = False
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if _DIAG_CS_LINEAR:
            logger.info(
                f"[DIAG-CS-Linear] forward pid={os.getpid()} in_shape={tuple(x.shape)} "
                "before super.forward"
            )
        out_partial, _ = super().forward(x)
        if _DIAG_CS_LINEAR:
            logger.info(
                f"[DIAG-CS-Linear] forward pid={os.getpid()} after super.forward "
                f"out_partial_shape={tuple(out_partial.shape)}"
            )

        tp_size = get_tensor_model_parallel_world_size()
        if tp_size == 1:
            return out_partial, None

        num_tokens, output_size = out_partial.shape
        if output_size % tp_size != 0:
            raise RuntimeError(
                f"ColumnSliceLinear: output_size={output_size} not divisible by tp_size={tp_size}; "
                "column-streaming requires even per-rank slicing."
            )
        chunk = output_size // tp_size

        # Reshape [num_tokens, tp, chunk] then transpose to [tp, num_tokens, chunk] so
        # reduce_scatter on axis 0 hands rank-r the r-th column group, summed across ranks.
        reshaped = (
            out_partial.view(num_tokens, tp_size, chunk)
            .transpose(0, 1)
            .contiguous()
        )

        out_slice = torch.empty(
            num_tokens, chunk,
            dtype=out_partial.dtype, device=out_partial.device,
        )
        if _DIAG_CS_LINEAR:
            logger.info(
                f"[DIAG-CS-Linear] forward pid={os.getpid()} before reduce_scatter "
                f"reshaped={tuple(reshaped.shape)} out={tuple(out_slice.shape)} tp={tp_size}"
            )
        torch.distributed.reduce_scatter_tensor(
            out_slice,
            reshaped,
            op=torch.distributed.ReduceOp.SUM,
            group=get_tp_group().device_group,
        )
        # Match the AG path in tee_call_columnstream_tensor: force NCCL
        # stream sync before returning so the next layer's AG doesn't get
        # interleaved with this RS on the queue.
        if out_slice.is_cuda:
            torch.cuda.synchronize(out_slice.device)
        if _DIAG_CS_LINEAR:
            logger.info(
                f"[DIAG-CS-Linear] forward pid={os.getpid()} after reduce_scatter + sync"
            )
        return out_slice, None
