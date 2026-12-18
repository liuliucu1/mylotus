"""Small, offline regression tests for the public LOTUS experiment interfaces."""
import copy

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from lotus.llama3.modeling_llama3 import SecureLlama3ForCausalLMV3
from lotus.qwen3 import Qwen3Config, Qwen3ForCausalLM, SecureQwen3ForCausalLMV3


def build_models(arch, flag, dtype=torch.float32, **options):
    torch.manual_seed(63)
    config = dict(vocab_size=97, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=8, max_position_embeddings=128, attn_implementation="eager")
    if arch == "qwen":
        base = Qwen3ForCausalLM(Qwen3Config(**config))
        factory = SecureQwen3ForCausalLMV3.from_qwen3
    else:
        base = LlamaForCausalLM(LlamaConfig(**config))
        factory = SecureLlama3ForCausalLMV3.from_llama3
    base.eval().to(dtype)
    secure = factory(copy.deepcopy(base), tee_device="cpu", layer_devices=["cpu"],
                     perm_seed=42, use_v4=flag, **options).eval()
    return base, secure


@pytest.mark.parametrize("arch", ["qwen", "llama"])
@pytest.mark.parametrize("flag", [False, True])
@torch.no_grad()
def test_public_forward_and_hooks(arch, flag):
    base, secure = build_models(arch, flag)
    ids = torch.tensor([[1, 8, 6, 3, 9, 4, 1], [7, 1, 2, 2, 4, 3, 2]])
    ref, seen = {}, {}
    tee = secure.tee

    def reference(layer, inputs, out):
        ref[layer.self_attn.layer_idx] = (out[0] if isinstance(out, tuple) else out).clone()

    def observe(layer, inputs, out):
        idx = layer.layer_idx
        # This is the contract used by layer-level experiment hooks.
        assert tee._saved_r_mlp is None
        target = ref[idx][:, tee.Pi_s[idx - 1], :][:, :, tee.P1] + tee.beta
        torch.testing.assert_close(out, target, atol=2e-5, rtol=2e-5)
        seen[idx] = out.shape

    for layer in base.model.layers[1:]:
        layer.register_forward_hook(reference)
    for layer in secure.layers:
        layer.register_forward_hook(observe)
    plain_cache, cache = DynamicCache(), DynamicCache()
    for tokens in (ids, ids[:, :1], ids[:, 1:2]):
        seen.clear()
        expected = base(tokens, past_key_values=plain_cache, use_cache=True).logits
        out = secure(tokens, past_key_values=cache, sigma=1.0)
        assert set(seen) == {1, 2, 3}
        torch.testing.assert_close(out, expected.float(), atol=3e-5, rtol=3e-5)
        assert tee._saved_r_mlp is None


@pytest.mark.parametrize("arch", ["qwen", "llama"])
@torch.no_grad()
def test_fused_boundaries(arch):
    _, model = build_models(arch, True)
    tee = model.tee
    shape = (2, 7, 32)
    tee.beta = torch.randn(shape)
    tee.Pi_s = [torch.randperm(7) for _ in range(3)]
    tee.Pi_s_inv = [p.argsort() for p in tee.Pi_s]
    h = torch.randn(shape)
    incoming = h + tee.beta
    for i in range(1, 4):
        norm, skip = tee.attention_pair(incoming, i)
        torch.testing.assert_close(skip, h + tee.beta)
        torch.testing.assert_close(norm, tee._rmsnorm_fused(h, tee.gamma_attn_P1[i], tee.rms_norm_eps))
        attn = torch.randn_like(h)
        h = h + attn
        mlp_input = tee.tee_mlp_masked(skip + attn, i)
        order = tee.Pi_s[i - 1]
        torch.testing.assert_close(mlp_input, tee._rmsnorm_fused(h, tee.gamma_mlp_P1[i], tee.rms_norm_eps)[:, order])
        torch.testing.assert_close(tee._saved_r_mlp, h[:, order] + tee.beta)
        mlp = torch.randn_like(h)
        incoming = mlp[:, order]
        h = h + mlp
    result = tee.finalize(incoming, logits_to_keep=1)
    decoded = tee._rmsnorm_fused(h[:, -1:, tee.P1_inv], tee.gamma_final, tee.rms_norm_eps)
    torch.testing.assert_close(result, torch.nn.functional.linear(decoded, tee.W_lm))
    assert tee._saved_r_mlp is None


@pytest.mark.parametrize("arch", ["qwen", "llama"])
@torch.no_grad()
def test_mlp_rpc_default_and_split_return_values(arch):
    _, model = build_models(arch, True)
    tee = model.tee
    masked = torch.randn(2, 7, 32)
    tee.beta = torch.randn_like(masked)
    tee.Pi_s = [torch.randperm(7)]
    norm, skip = tee.tee_mlp_input(masked, 1)
    assert tee._saved_r_mlp is None
    torch.testing.assert_close(tee.tee_mlp_input(masked, 1, phase="prepare"), norm)
    mlp = torch.randn_like(skip)
    torch.testing.assert_close(tee.tee_mlp_input(mlp, 1, phase="finish"), skip + mlp)
    with pytest.raises(RuntimeError, match="missing MLP residual"):
        tee.tee_mlp_input(mlp, 1, phase="finish")


@pytest.mark.parametrize("arch", ["qwen", "llama"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_version_aliases_match_at_model_precision(arch, dtype):
    ids = torch.tensor([[2, 4, 7, 3]])
    results = []
    for flag in (False, True):
        _, model = build_models(arch, flag, dtype)
        torch.manual_seed(71)
        results.append(model(ids, logits_to_keep=1))
    torch.testing.assert_close(*results, atol=0, rtol=0)


@pytest.mark.parametrize("arch", ["qwen", "llama"])
@pytest.mark.parametrize("dist", ["N", "U"])
@pytest.mark.parametrize("when", ["before_layer0", "after_layer0"])
@torch.no_grad()
def test_beta_boundary(arch, dist, when, monkeypatch):
    base, secure = build_models(arch, True, beta_dist=dist, beta_injection=when)
    tee = secure.tee
    assert [layer.layer_idx for layer in secure.layers] == [1, 2, 3]
    assert next(tee.layer_0.parameters()).device.type == "cpu"
    assert tee.beta_dist == {"N": "normal", "U": "uniform"}[dist]
    ref = {}

    def record(layer, inputs, outputs):
        ref["plain"] = outputs[0] if isinstance(outputs, tuple) else outputs

    run_first = tee._run_layer0

    def check_trusted_output(*args, **kwargs):
        result = run_first(*args, **kwargs)
        expected = ref["plain"]
        if when == "before_layer0":
            expected = expected + tee.beta[..., tee.P1_inv]
        torch.testing.assert_close(result, expected, atol=3e-6, rtol=3e-6)
        return result

    def check_worker_input(layer, inputs):
        # Both modes expose exactly one beta in the same feature order.
        expected = ref["plain"][..., tee.P1] + tee.beta
        torch.testing.assert_close(inputs[0], expected, atol=3e-6, rtol=3e-6)
        if dist == "U":
            assert tee.beta.abs().max() <= 0.75
        ref["calls"] = ref.get("calls", 0) + 1

    monkeypatch.setattr(tee, "_run_layer0", check_trusted_output)
    plain_cache, cache = DynamicCache(), DynamicCache()
    with base.model.layers[0].register_forward_hook(record), \
            secure.layers[0].register_forward_pre_hook(check_worker_input):
        for tokens in (torch.tensor([[1, 2, 3, 4]]), torch.tensor([[5]])):
            expected = base(tokens, past_key_values=plain_cache, use_cache=True).logits
            actual = secure(tokens, past_key_values=cache, sigma=0.75)
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    assert ref["calls"] == 2


def test_beta_defaults_and_seeded_sampling():
    from lotus.residual import ResidualFlow
    for options in ({}, {"beta_dist": "U"}):
        flow = ResidualFlow(**options)
        flow.tee_device, flow.d = "cpu", 32
        assert flow.beta_injection == "after_layer0"
        sample = flow._sample_beta(2, 16, 0.75, torch.Generator().manual_seed(17))
        rng = torch.Generator().manual_seed(17)
        if options:
            expected = torch.empty(2, 16, 32).uniform_(-0.75, 0.75, generator=rng)
        else:
            expected = torch.randn(2, 16, 32, generator=rng) * 0.75
        assert torch.equal(sample, expected)
        with pytest.raises(ValueError):
            flow._sample_beta(2, 16, -1)
    with pytest.raises(ValueError):
        ResidualFlow(beta_dist="bad")
    with pytest.raises(ValueError):
        ResidualFlow(beta_injection="gpu")


@torch.no_grad()
def test_lossless_comparison_keeps_plaintext_layers():
    from eval.lossless.run_lossless_eval import build_secure_model

    base, _ = build_models("qwen", True)
    secure = build_secure_model(base, "qwen3", tee_device="cpu", keep_plaintext=True,
                                beta_dist="U", beta_injection="before_layer0").eval()
    assert secure.tee.beta_dist == "uniform"
    assert secure.tee.beta_injection == "before_layer0"
    tokens = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(secure(tokens), base(tokens).logits, atol=3e-5, rtol=3e-5)


@torch.no_grad()
def test_table_6b_non_square_projections():
    from lotus.qwen3 import WeightPrePermuter
    config = Qwen3Config(vocab_size=97, hidden_size=24, intermediate_size=56,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, max_position_embeddings=128, attn_implementation="eager")
    layer = Qwen3ForCausalLM(config).eval().model.layers[1]
    plain = copy.deepcopy(layer)
    p = WeightPrePermuter(config, seed=42)
    p.permute_attention_weights(layer)
    p.permute_mlp_weights(layer)
    for name, pin, pout in [
        ("self_attn.q_proj", p.P1, p.Ph), ("self_attn.k_proj", p.P1, p.Ph_kv),
        ("self_attn.v_proj", p.P1, p.Pc_kv), ("self_attn.o_proj", p.Pc, p.P1),
        ("mlp.gate_proj", p.P1, p.Pf), ("mlp.up_proj", p.P1, p.Pf),
        ("mlp.down_proj", p.Pf, p.P1),
    ]:
        x = torch.randn(3, len(pin))
        orig = plain.get_submodule(name)
        transformed = layer.get_submodule(name)
        assert orig.weight.T.shape == (len(pin), len(pout))
        torch.testing.assert_close(transformed(x[:, pin]), orig(x)[:, pout])
