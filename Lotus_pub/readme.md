# LOTUS model interfaces

Run from the repository root. Supply a local Hugging Face model and tokenizer.

```bash
python Lotus_pub/scripts/run_qwen3_secure.py --model_path /models/qwen3 \
  --version v4 --tee_device cpu --gpu_device cuda:0 --prompt "Hello"
python Lotus_pub/scripts/run_llama3_secure.py --model_path /models/llama3 \
  --version v3 --tee_device cpu --gpu_device cuda:0 --prompt "Hello"
```

## Additive mask

The first Transformer block (Layer 0) always runs in the TEE. The two flags
below can be combined in either model script and in the security evaluator.
The same options are available on the TEE server, the lossless evaluator
and the direct operator benchmark.

| Option | Default | Alternative |
| --- | --- | --- |
| `--beta-dist` | `N` or `normal`, a zero-mean Gaussian | `U` or `uniform`, a symmetric uniform distribution |
| `--beta-injection` | `after_layer0`, on the first block's output | `before_layer0`, on the embedding output |

With `before_layer0`, the TEE carries the mask on both Layer 0 residuals
and removes it before each RMSNorm. At the worker boundary both modes
produce the same form of masked state, with one copy of the mask. A fresh
mask is sampled per forward pass and reused across its protected blocks.

In the model scripts and security evaluator, `--beta-scale` (alias `--sigma`)
defaults to 1. It sets the Gaussian standard deviation or the uniform
half-width, so a scale of 2 means a Gaussian with variance 4 or a uniform
distribution on [-2, 2]. For equal variance use a uniform half-width of
sqrt(3) times the Gaussian standard deviation. The Python model factories
accept `beta_dist` and `beta_injection`. The forward argument `sigma` sets
the scale.

```bash
python Lotus_pub/scripts/run_qwen3_secure.py --model_path /models/qwen3 \
  --beta-dist U --beta-injection before_layer0 --beta-scale 1.0
```

## Block execution

The existing `SecureQwen3ForCausalLMV3`, `SecureLlama3ForCausalLMV3`,
`use_v4` and `--version v3/v4` interfaces all select the same block
boundaries. Version names remain available to scripts and do not constitute
different experimental conditions.

1. Layer 0 executes in the TEE. At later blocks the TEE removes the mask,
   restores token order, and returns a normalized attention input and
   the original masked skip in canonical row order.
2. The GPU adds the attention output to that skip and returns the sum.
3. The TEE removes the mask. It applies one token order to the normalized
   MLP input and its pre-normalization skip. It remasks and retains the skip.
4. The GPU computes the MLP. The TEE adds its output to the retained skip.

Local forward hooks see complete masked block outputs. The default
`tee_mlp_input` retains the legacy two-tensor result. Instrumented calls
use the optional `phase` keyword for the two sides of the MLP. The fused
worker completes the addition in the next attention call or in finalization.

The local scripts run in a single trusted evaluation process. See the
[distributed guide](../setupB/README.md) for provisioning and TP serving.
The standalone plugin under `lotus_vllm`, if present, is a separate experiment.
