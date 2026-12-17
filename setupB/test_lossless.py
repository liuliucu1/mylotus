"""
Test: verify KV cache layer index alignment between vanilla and LOTUS.
"""
import argparse, os, sys, torch
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "Lotus_pub"))
sys.path.insert(0, SCRIPT_DIR)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from lotus.qwen3.modeling_qwen3 import SecureQwen3ForCausalLMV3

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    device = args.device
    input_ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(device)

    # ============ VANILLA ============
    print("=" * 70)
    print("VANILLA: KV cache inspection")
    print("=" * 70)
    model_v = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float32, device_map=device, trust_remote_code=True,
    )
    model_v.eval()

    kv_v = DynamicCache()
    with torch.no_grad():
        out = model_v(input_ids, past_key_values=kv_v, use_cache=True)

    n_layers_v = len(kv_v.key_cache)
    print(f"Vanilla KV cache: {n_layers_v} layers")
    for i in range(min(3, n_layers_v)):
        k = kv_v.key_cache[i]
        print(f"  cache[{i}]: K shape={k.shape}, K hash={k.sum().item():.6f}")

    # Check DynamicCache.update behavior
    print()
    print("DynamicCache.update behavior test:")
    test_cache = DynamicCache()
    dummy_k = torch.randn(1, 1, 5, 4)
    dummy_v = torch.randn(1, 1, 5, 4)

    # Simulate LOTUS: layer_idx starts at 1 (skipping 0)
    print(f"  Before any update: len={len(test_cache.key_cache)}")

    # What happens when we call update with layer_idx=1 on empty cache?
    k_out, v_out = test_cache.update(dummy_k * 1, dummy_v * 1, layer_idx=1)
    print(f"  After update(layer_idx=1): len={len(test_cache.key_cache)}")
    for i in range(len(test_cache.key_cache)):
        if test_cache.key_cache[i] is not None:
            print(f"    cache[{i}]: shape={test_cache.key_cache[i].shape}, hash={test_cache.key_cache[i].sum().item():.4f}")
        else:
            print(f"    cache[{i}]: None")

    k_out2, v_out2 = test_cache.update(dummy_k * 2, dummy_v * 2, layer_idx=2)
    print(f"  After update(layer_idx=2): len={len(test_cache.key_cache)}")
    for i in range(len(test_cache.key_cache)):
        if test_cache.key_cache[i] is not None:
            print(f"    cache[{i}]: shape={test_cache.key_cache[i].shape}, hash={test_cache.key_cache[i].sum().item():.4f}")
        else:
            print(f"    cache[{i}]: None")

    # Now simulate decode: update layer_idx=1 again
    dummy_k_dec = torch.randn(1, 1, 1, 4)
    dummy_v_dec = torch.randn(1, 1, 1, 4)
    k_out3, v_out3 = test_cache.update(dummy_k_dec, dummy_v_dec, layer_idx=1)
    print(f"  After decode update(layer_idx=1): cache[1] shape={test_cache.key_cache[1].shape}")
    print(f"    cache[1] hash={test_cache.key_cache[1].sum().item():.4f}")

    # ============ LOTUS ============
    print()
    print("=" * 70)
    print("LOTUS: KV cache inspection")
    print("=" * 70)
    model_l = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float32, device_map=device, trust_remote_code=True,
    )
    secure = SecureQwen3ForCausalLMV3.from_qwen3(
        model_l, tee_device=device, perm_seed=42, use_v4=True,
    )

    kv_l = DynamicCache()
    secure.tee.reset_kv_cache()
    with torch.no_grad():
        logits_l = secure.forward(
            input_ids, past_key_values=kv_l,
            logits_to_keep=1, sigma=0.0, qk_scale_range=1.0,
        )

    n_layers_l = len(kv_l.key_cache)
    print(f"LOTUS KV cache: {n_layers_l} layers")
    for i in range(min(5, n_layers_l)):
        k = kv_l.key_cache[i]
        if k is not None:
            print(f"  cache[{i}]: K shape={k.shape}, K hash={k.sum().item():.6f}")
        else:
            print(f"  cache[{i}]: None or empty")

    print()
    print("=" * 70)
    print("COMPARISON")
    print("=" * 70)
    print(f"Vanilla cache layers: {n_layers_v} (layer indices 0..{n_layers_v-1})")
    print(f"LOTUS cache layers:   {n_layers_l} (LOTUS uses layer indices 1..27)")
    print()

    # The key question: does cache[1] in LOTUS correspond to cache[1] in vanilla?
    # Or is there an offset?
    if n_layers_v > 1 and n_layers_l > 1:
        # In vanilla, cache[1] = Layer 1's KV
        # In LOTUS, cache[1] should = Layer 1's KV (permuted)
        # But if LOTUS starts appending from layer_idx=1, does DynamicCache
        # pad cache[0] with empty tensor?
        print("Cache[0] check:")
        print(f"  Vanilla cache[0]: shape={kv_v.key_cache[0].shape}")
        if n_layers_l > 0 and kv_l.key_cache[0] is not None:
            print(f"  LOTUS   cache[0]: shape={kv_l.key_cache[0].shape}")
            # Is cache[0] real data or padding?
            is_zero = kv_l.key_cache[0].abs().sum().item() == 0
            print(f"  LOTUS cache[0] is all zeros: {is_zero}")
        print()

        # Compare cache[1]
        print("Cache[1] check (should be Layer 1 in both):")
        kv = kv_v.key_cache[1]
        kl = kv_l.key_cache[1]
        print(f"  Vanilla: shape={kv.shape}, hash={kv.sum().item():.6f}")
        print(f"  LOTUS:   shape={kl.shape}, hash={kl.sum().item():.6f}")
        print(f"  (They won't match exactly due to P1 permutation on LOTUS side)")

    # ============ DECODE STEP ============
    print()
    print("=" * 70)
    print("DECODE: First token step")
    print("=" * 70)

    # Vanilla decode
    token_v = out.logits[0, -1].argmax().item()
    with torch.no_grad():
        inp_v = torch.tensor([[token_v]], device=device)
        out2_v = model_v(inp_v, past_key_values=kv_v, use_cache=True)
        logits_v2 = out2_v.logits[0, -1]
        token_v2 = logits_v2.argmax().item()
        print(f"Vanilla decode step 0: input={token_v}({tokenizer.decode([token_v]).strip()}), "
              f"output={token_v2}({tokenizer.decode([token_v2]).strip()}), "
              f"kv_len={kv_v.get_seq_length()}")
        print(f"  top5: {logits_v2.topk(5).indices.tolist()} vals={[round(v,2) for v in logits_v2.topk(5).values.tolist()]}")

    # LOTUS decode
    token_l = logits_l[0, -1].argmax().item()
    with torch.no_grad():
        inp_l = torch.tensor([[token_l]], device=device)
        logits_l2 = secure.forward(
            inp_l, past_key_values=kv_l,
            logits_to_keep=1, sigma=0.0, qk_scale_range=1.0,
        )
        logits_l2s = logits_l2[0, -1]
        token_l2 = logits_l2s.argmax().item()
        print(f"LOTUS  decode step 0: input={token_l}({tokenizer.decode([token_l]).strip()}), "
              f"output={token_l2}({tokenizer.decode([token_l2]).strip()}), "
              f"kv_len={kv_l.get_seq_length()}")
        print(f"  top5: {logits_l2s.topk(5).indices.tolist()} vals={[round(v,2) for v in logits_l2s.topk(5).values.tolist()]}")

    if token_v == token_l:
        print(f"\nPrefill token match: {token_v}")
        if token_v2 == token_l2:
            print(f"Decode step 0 token MATCH: {token_v2}")
        else:
            print(f"Decode step 0 DIVERGE: vanilla={token_v2}({tokenizer.decode([token_v2]).strip()}) "
                  f"vs lotus={token_l2}({tokenizer.decode([token_l2]).strip()})")
            diff = (logits_v2.float() - logits_l2s.float()).abs()
            print(f"Decode logits diff: max={diff.max().item():.2e}")


if __name__ == "__main__":
    main()
