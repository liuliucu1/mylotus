"""Offline tests of the worker, TEE proxy, and handler without a CUDA server."""
import copy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

import remote_tee
from gpu_worker import DistributedSecureModel
from lotus.qwen3 import Qwen3Config, Qwen3ForCausalLM, SecureQwen3ForCausalLMV3
from shm_transport import ShmRpcClient
from tee_server import TEEHandler


@pytest.mark.parametrize("use_v4", [False, True])
@torch.no_grad()
def test_worker_loopback(monkeypatch, use_v4):
    torch.manual_seed(6)
    config = Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, attn_implementation="eager")
    base = Qwen3ForCausalLM(config).eval()
    secure = SecureQwen3ForCausalLMV3.from_qwen3(
        copy.deepcopy(base), tee_device="cpu", layer_devices=["cpu"],
        perm_seed=42, use_v4=use_v4,
    ).eval()
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", Mock(return_value=copy.deepcopy(base)))
    handler = TEEHandler("test-qwen", perm_seed=42)
    calls = []

    def call(method, *args, **kwargs):
        calls.append(method)
        return getattr(handler, method)(*args, **kwargs)

    client = SimpleNamespace(connect=lambda: None, call=call)
    monkeypatch.setattr(remote_tee, "make_rpc_client", Mock(return_value=client))
    proxy = remote_tee.RemoteTEE("localhost", 0)
    worker = DistributedSecureModel(proxy, secure.layers, secure.rotary_emb, config, use_v4)
    ids = torch.tensor([[1, 8, 6, 3, 9, 4, 1]])
    cache = DynamicCache()
    expected = base(ids).logits
    actual = worker(ids, past_key_values=cache)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    token = ids[:, :1]
    sampled = worker.forward_and_sample(token, past_key_values=cache, do_sample=False)
    expected = base(torch.cat((ids, token), 1)).logits[:, -1].argmax(-1)
    torch.testing.assert_close(sampled.reshape(-1), expected)
    assert calls.count("attention_pair") == calls.count("tee_mlp_masked") == 6
    assert handler.tee._saved_r_mlp is None


def test_shm_pair_and_overflow():
    client = ShmRpcClient.__new__(ShmRpcClient)
    h = torch.randn(2, 3, 4)
    client.down_ring = SimpleNamespace(slot_bytes=2 * h.numel() * h.element_size())
    client._ensure_shm_ready = Mock()
    client._ensure_tcp = Mock()
    client._tcp = Mock()
    client._shm_call = Mock(return_value=torch.cat((h, h + 1)))
    norm, skip = client.call("attention_pair", h, 2, req_id=5)
    torch.testing.assert_close(norm, h)
    torch.testing.assert_close(skip, h + 1)
    client.down_ring.slot_bytes -= 1
    client.call("attention_pair", h, 2, req_id=5)
    client._shm_call.assert_called_once()
    client._tcp.call.assert_called_once_with("attention_pair", h, 2, req_id=5)


@pytest.mark.parametrize("shape", [(7, 32), (2, 7, 32)])
def test_vllm_decoder_boundary(monkeypatch, shape):
    # Stand in for the TP collective, retaining request routing and tensor shapes.
    def invoke(fn, tensor, layer_idx, **kw):
        assert layer_idx == 3 and kw["req_id"] == 15
        assert tensor.ndim == 3
        return fn(tensor, layer_idx, req_id=kw["req_id"])

    monkeypatch.setitem(sys.modules, "lotus_tp_boundary", SimpleNamespace(
        tee_call_rank0_tensor_tuple=invoke, tee_call_multicast_tensor=invoke))
    layer = SimpleNamespace(layer_index=3, self_attn=lambda positions, hidden_states: 2 * hidden_states,
                            mlp=lambda x: x * 5)
    tee = SimpleNamespace(attention_pair=lambda h, *a, **kw: (h + 1, h + 2),
                          tee_mlp_masked=lambda x, *a, **kw: x + 3)
    h = torch.randn(shape)
    result, sentinel = remote_tee.run_masked_decoder(layer, tee, None, h, 15)
    torch.testing.assert_close(result, ((h + 2) + 2 * (h + 1) + 3) * 5)
    assert sentinel.numel() == 0
