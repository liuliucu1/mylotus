# LOTUS distributed experiment

The TEE server owns the original checkpoint. A worker consumes a separate, transformed
checkpoint. The paths below are examples. Run the commands from the repository root.
Use a private test network. This research transport does not implement attestation,
authentication, or link encryption. The demo frontend processes token IDs and logits.
It is suitable for checking computation placement, not for serving confidential prompts.

## Trusted process

Use a local Hugging Face checkpoint with a tokenizer. The exporter supports the
bias-free Qwen3 and Llama3 configurations used in this evaluation.

```bash
bash setupB/setup_tee_server.sh
python setupB/tee_server.py --model_path /trusted/model --export_dir /exports/run01 \
  --tee_device cpu --host 127.0.0.1 --port 50051
```

Layer 0 always runs in the trusted process. To use a uniform mask on the
embedding output, pass `--beta-dist U --beta-injection before_layer0` to
`tee_server.py` or `run_tee_server.sh`. The defaults are `N` (Gaussian) and
`after_layer0`. Both options are independent and require no worker changes.

Choose a fresh export directory for each server start. The server samples a seed
locally unless the experimenter supplies the deterministic test option
`--perm_seed`. It processes the weights before opening the listener. It exports
only seven transformed projection weights per offloaded layer, public configuration,
and tokenizer assets. The worker checks a deployment ID to catch mismatched runs.
That check does not authenticate the server or the files. Keep the original model
and any test seed in the trusted process. For a GPU TEE, run this process and its
loader inside the trusted environment. Selecting a CUDA device alone does not
establish a TEE.

## Worker

Mount only the export read-only. For two hosts, bind the trusted server to its
private interface and substitute that address for the loopback address below.
Start the worker after provisioning completes.

```bash
bash setupB/setup_gpu_worker.sh
python setupB/gpu_worker.py --model_path /exports/run01 --tee_host 127.0.0.1 \
  --tee_port 50051 --gpu_device cuda:0 --http_host 127.0.0.1
```

The Hugging Face worker uses Qwen3. The version arguments are compatibility
aliases. The worker no longer hosts the plaintext reference models. Run plaintext
comparisons in a trusted evaluation environment. For the standalone comparison
script, supply both `--model_path /trusted/model` and `--worker_model /exports/run01`.

## Tensor parallelism with vLLM

Use a separate Linux CUDA environment for the vLLM worker. The plugin targets
the [vLLM 0.19.1 V1 runner](https://docs.vllm.ai/en/v0.19.1/api/vllm/v1/worker/gpu_model_runner/).
Set the number of TP ranks to match the devices and model.

```bash
bash setupB/setup_vllm_lotus.sh
python setupB/run_vllm_lotus.py --model_path /exports/run01 --tee_host 127.0.0.1 \
  --tee_port 50051 --tp_size 2 --pp_size 1 --dtype float16 --max_model_len 4096 \
  --prompt "The capital of France is" --max_tokens 16
```

The default row-parallel path uses vLLM's loaders to shard global transformed
weights. It never needs a permutation module on the worker. Each TP group uses
its local rank zero for TEE calls. The scheduler hook resolves request IDs in
packed input order. The TEE keeps Layer 0 caches and masked skips per request.
The review runner disables prefix caching and chunked prefill. The two-rank
CPU test exercises collectives, not CUDA kernels, vLLM scheduling or throughput.
The optional column-streaming path is outside the Figure 15 evaluation.

For Docker Compose, use a fresh project name for each deployment so that the
named export volume is empty. Only the TEE container mounts the original model.
