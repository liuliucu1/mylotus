# LOTUS review code

The review implementation covers the masked Transformer block in Figure 15,
trusted provisioning, the fused worker, and evaluation scripts. Run commands
from this directory. The unit tests run without model downloads. The security
integration test requires a pretrained checkpoint and two text splits.

## Offline checks

The CPU checks use Python 3.11, PyTorch 2.9.0 and Transformers 4.57.6.

```bash
python -m pip install "torch==2.9.0" "transformers==4.57.6" safetensors numpy pytest
export PYTHONPATH="$PWD/Lotus_pub:$PWD/setupB:$PWD:$PWD/experiments/nvidia_cc/tests"
python -m pytest -q Lotus_pub/tests experiments/nvidia_cc/tests experiments/security \
  setupB/test_shm_transport.py setupB/test_residual_rpc.py setupB/test_review.py
python -m pytest -q setupB/test_tp_collectives.py
```

The second test launches two local Gloo processes. For a short security run,
supply a local Qwen3 checkpoint and separate text files. All three variants
execute the full network. The output path must be new.

```bash
python experiments/security/run_security.py --smoke --offline \
  --model /models/Qwen3-1.7B --train-file /data/wt2/train.txt \
  --test-file /data/wt2/test.txt --output ./outputs/smoke.json
```

## Paper to code

| Paper item | Implementation | What to check |
| --- | --- | --- |
| Figure 15 | [Residual flow](Lotus_pub/lotus/residual.py) and [model interfaces](Lotus_pub/readme.md) | GPU adds the attention output to the masked skip. TEE adds the MLP output. |
| Offline transformation | [Export](setupB/trusted_export.py) | Worker shards omit embeddings, Layer 0, normalization scales, LM head and raw keys. |
| Communication lemma | [Transfer plan](experiments/nvidia_cc/comm_bench.py) | Compare analytical payload with the actual framed messages separately. |
| Output fidelity | [Evaluation entry point](Lotus_pub/eval/lossless/run_lossless_eval.py) | Compare logits and token agreement at the stated precision. |
| Six inversion families and ablation | [Security experiments](experiments/security/README.md) | Read the reconstruction assumptions before interpreting scores. |
| KV similarity | [Sequence sweep](experiments/kv_similarity/kv_seqlen_sweep.py) | Inspect data, model, seed and context length. |
| Distributed serving | [Worker instructions](setupB/README.md) | Use the trusted export and matching server, then check TP routing. |
| Accelerator measurements | [NVIDIA CC experiments](experiments/nvidia_cc/) | Hardware-specific preflight and timing runs are separate from CPU checks. |

## Communication accounting

For one forward pass, let B be the number of offloaded blocks (total depth
minus one), N the token count, d the hidden width and p the activation element
size in bytes. The fused path sends three activation tensors to the worker
and receives two per block. The paper counts 5BNdp bytes. The initial masked
state is returned and sent back once, adding 2Ndp bytes outside that count.
The per-rank ring all-reduce term is 4BNdp(G-1)/G for G TP ranks. Do not add
the per-rank figure to a global link total without specifying the topology.
The TEE retains the mask and the token index tables, so there is no separate
transmission of either. RPC framing, QK scales, logits and TP broadcasts
are outside the lemma. The communication benchmark accepts `--tp-size`
and records these analytical counts in `paper_payload`.

## Scope

The offline checks establish small-model behavior and the process boundary.
They do not establish hardware isolation, numerical equality at every precision,
or a reproduction of production throughput. The reference security experiments
do not contain the historical training checkpoints or baseline results.
