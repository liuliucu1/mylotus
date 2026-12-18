# LOTUS

This repository contains the implementation of LOTUS, a framework that splits large language model inference between a trusted execution environment (TEE) and GPU workers. LOTUS supports Qwen3 and Llama 3.

## Architecture

The TEE holds the original model and the secret permutation keys. Before inference, it permutes the attention and feed-forward projection weights and sends the transformed weights to the GPU workers.

The TEE embeds the input tokens and runs the first Transformer block. It can add a uniform or Gaussian mask either before this block or immediately after it. The TEE and GPU workers then share the work in each remaining block.

1. **Attention.** The TEE restores token order and prepares the normalized attention input. The GPU computes self-attention, adds the result to the masked residual, and returns the sum to the TEE.
2. **Feed-forward network.** The TEE removes the mask and normalizes the sum. It applies the same token permutation to the normalized input and the residual, then masks and retains the residual. The GPU computes the feed-forward output, which the TEE adds to the retained residual.

After the last block, the TEE removes the mask and restores the original token and feature order. It then applies the final normalization and language model head to produce logits.
