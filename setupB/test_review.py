"""Offline checks for the review deployment. No model downloads or CUDA."""
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

import remote_tee
import lotus_tp_boundary as tp
import lotus_req_context as context
from gpu_worker import build_distributed_model
from tee_server import TEEHandler
from tensor_rpc import serialize, deserialize
from trusted_export import PROJECTIONS, load_worker_layer


def tiny(arch):
    torch.manual_seed(8)
    config, model = ((LlamaConfig, LlamaForCausalLM) if arch == "llama" else
                     (Qwen3Config, Qwen3ForCausalLM))
    return model(config(vocab_size=100, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                        head_dim=8, max_position_embeddings=128)).eval()


@pytest.mark.parametrize("arch", ["qwen3", "llama"])
@pytest.mark.parametrize("options", [{}, {"beta_dist": "U", "beta_injection": "before_layer0"}])
@torch.no_grad()
def test_export_and_requests(arch, tmp_path, monkeypatch, options):
    base = tiny(arch)
    source, out = tmp_path / arch, tmp_path / "export"
    base.save_pretrained(source)
    server = TEEHandler(str(source), export_dir=out, **options)
    assert not hasattr(server, "get_permutations")
    assert not hasattr(server, "permuter")
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["lotus_deployment_id"] == server.get_metadata()["deployment_id"]
    assert "perm_seed" not in cfg
    mapping = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(mapping) == {f"model.layers.{i}.{k}.weight" for i in (1, 2) for k in PROJECTIONS}

    def call(name, *args, **kwargs):
        args, kwargs = deserialize(serialize((args, kwargs)))
        return deserialize(serialize(getattr(server, name)(*args, **kwargs)))

    client = SimpleNamespace(connect=lambda: None, call=call)
    monkeypatch.setattr(remote_tee, "make_rpc_client", lambda *a, **kw: client)
    proxy = remote_tee.RemoteTEE("localhost", 0)
    assert proxy.deployment_id
    if arch == "qwen3":
        from trusted_export import check_deployment
        with pytest.raises(ValueError, match="different TEE export"):
            check_deployment(SimpleNamespace(lotus_deployment_id="another-run"), proxy)
        with pytest.raises(ValueError, match="untransformed"):
            build_distributed_model(str(source), proxy, "cpu")
        worker = build_distributed_model(str(out), proxy, "cpu")
        ids = torch.tensor([[2, 6, 7, 9]])
        torch.testing.assert_close(worker(ids), base(ids).logits, atol=4e-5, rtol=4e-5)
        layers = worker.layers
    else:
        from lotus.llama3.modeling_llama3 import SecureLlama3DecoderLayerV3
        layers = [SecureLlama3DecoderLayerV3(base.config, i) for i in (1, 2)]
        for layer in layers:
            load_worker_layer(out, layer.layer_idx, layer)
    assert not torch.equal(layers[0].self_attn.q_proj.weight, base.model.layers[1].self_attn.q_proj.weight)
    # Pack a pair of unrelated prompts and reverse their order for decode.
    first = ((11, 3), (22, 2))
    x, tables = tp.tee_init_request_rank0(
        proxy.init_request, token_ids=torch.tensor([[1, 2, 3, 4, 5]]),
        position_ids=torch.tensor([[0, 1, 2, 0, 1]]), cache_position=torch.tensor([0, 1, 2, 0, 1]),
        gpu_device="cpu", has_qk_gamma=arch == "qwen3", req_id=first)
    if arch == "qwen3":
        with context.set_current_req_id(first):
            fetched = tp.tee_fetch_encrypted_qk_gamma_rank0(proxy.get_encrypted_qk_gamma, "cpu")
            torch.testing.assert_close(fetched, tables)
    for layer in layers:
        norm, skip = tp.tee_call_rank0_tensor_tuple(
            proxy.attention_pair, x, layer.layer_idx, gpu_device="cpu", n_tensors=2,
            shape_hints=(x.shape, x.shape), dtype_hints=(x.dtype, x.dtype), req_id=first)
        mlp = tp.tee_call_multicast_tensor(proxy.tee_mlp_masked, skip + norm, layer.layer_idx,
                                           gpu_device="cpu", shape_hint=x.shape, dtype_hint=x.dtype,
                                           req_id=first)
        x = layer.mlp(mlp)
    result = tp.tee_finalize_rank0(proxy.finalize, x, gpu_device="cpu", req_id=first)
    assert result.shape == (1, 5, 100)
    second = ((22, 1), (11, 1))
    tp.tee_init_request_rank0(proxy.init_request, token_ids=torch.tensor([[7, 8]]),
                              position_ids=torch.tensor([[2, 3]]), cache_position=torch.tensor([2, 3]),
                              gpu_device="cpu", has_qk_gamma=arch=="qwen3", req_id=second)
    for key, length in [(11, 4), (22, 3)]:
        with server._locked_op(key):
            assert server.tee._layer0_past_key_values.get_seq_length() == length
    tp.tee_clear_rank0(proxy.clear_request_state, req_id=second)
    assert server.get_active_req_count() == 0


def test_packed_context():
    runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=["b", "a"]))
    token = context._scheduled.set((runner, {"a": 3, "b": 1}))
    try:
        ids = context.try_extract_vllm_req_id()
        assert ids == ((context.request_key("b"), 1), (context.request_key("a"), 3))
        with pytest.raises(ValueError):
            context.slices(ids, 5)
    finally:
        context._scheduled.reset(token)
    assert context.get_current_req_id() == 0


def test_rpc_no_pickle():
    with pytest.raises(ValueError):
        deserialize(b"\x09")
    with pytest.raises(TypeError):
        serialize(object())


def test_tp_heads():
    assert tp.local_heads(64, 8, 4) == (16, 2)
    assert tp.local_heads(32, 4, 8) == (4, 1)
    with pytest.raises(ValueError):
        tp.local_heads(32, 6, 4)


@torch.no_grad()
def test_worker_socket_protocol(tmp_path, monkeypatch):
    """Exercise the framed RPC server and deny access to key material."""
    import socket
    import threading
    from tensor_rpc import RPCServer, RPCClient

    base = tiny("qwen3")
    source, out = tmp_path / "model", tmp_path / "worker"
    base.save_pretrained(source)
    server = RPCServer(TEEHandler(str(source), export_dir=out))
    a, b = socket.socketpair()
    a.settimeout(15)
    b.settimeout(15)
    thread = threading.Thread(target=server._handle_client_lifecycle, args=(a, ("local", 0), 1),
                              daemon=True)
    thread.start()
    client = RPCClient("localhost", 0)
    client.sock = b
    monkeypatch.setattr(client, "connect", lambda: None)
    monkeypatch.setattr(remote_tee, "make_rpc_client", lambda *a, **kw: client)
    try:
        proxy = remote_tee.RemoteTEE("localhost", 0)
        for method in ("get_permutations", "_capture_state"):
            with pytest.raises(RuntimeError):
                proxy.client.call(method)
        model = build_distributed_model(str(out), proxy, "cpu")
        ids = torch.tensor([[1, 2, 3, 5]])
        torch.testing.assert_close(model(ids), base(ids).logits, atol=4e-5, rtol=4e-5)
    finally:
        client.close()
        thread.join(5)
    assert not thread.is_alive()
