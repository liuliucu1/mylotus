"""Offline provisioning inside the trusted process, before RPC starts."""
from pathlib import Path
import json
import secrets
import shutil
import tempfile

import torch
from safetensors.torch import save_file, load_file

PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


@torch.no_grad()
def export_worker_model(base, permuter, source, destination):
    """Publish only transformed linear weights and public model/tokenizer metadata.

    Never accept a checkpoint path, layer, or tensor via RPC. Build a new
    directory outside the original checkpoint and publish it in one rename.
    """
    dest = Path(destination).resolve()
    original = Path(source).resolve()
    if dest.exists() or original in dest.parents:
        raise ValueError("use a new export directory outside the original checkpoint")
    dest.parent.mkdir(parents=True, exist_ok=True)
    deployment_id = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        work = Path(temp) / "worker"
        work.mkdir()
        mapping = {}
        total = 0
        for idx, layer in enumerate(base.model.layers):
            if idx == 0:
                continue
            if any(layer.get_submodule(name).bias is not None for name in PROJECTIONS):
                raise ValueError("the review export supports bias-free Qwen3 and Llama3 only")
            permuter.permute_attention_weights(layer)
            permuter.permute_mlp_weights(layer)
            shard = f"layer-{idx:05d}.safetensors"
            weights = {f"model.layers.{idx}.{name}.weight":
                       layer.get_submodule(name).weight.detach().cpu().contiguous()
                       for name in PROJECTIONS}
            save_file(weights, work / shard, metadata={"format": "pt"})
            mapping.update(dict.fromkeys(weights, shard))
            total += sum(t.numel() * t.element_size() for t in weights.values())
        if not mapping:
            raise ValueError("a worker needs at least one offloaded block")
        (work / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total}, "weight_map": mapping}, indent=2))
        config = base.config.to_dict()
        for key in ("_name_or_path", "auto_map", "perm_seed", "quantization_config"):
            config.pop(key, None)
        config["lotus_deployment_id"] = deployment_id
        (work / "config.json").write_text(json.dumps(config, indent=2))
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                     "merges.txt", "vocab.json", "tokenizer.model", "added_tokens.json",
                     "chat_template.jinja", "generation_config.json"):
            if (original / name).is_file():
                shutil.copyfile(original / name, work / name)
        work.rename(dest)
    return deployment_id


def check_deployment(config, remote):
    expected = getattr(remote, "deployment_id", None)
    if not expected or getattr(config, "lotus_deployment_id", None) != expected:
        raise ValueError("worker model is untransformed or belongs to a different TEE export")


def load_worker_layer(root, idx, layer):
    weights = load_file(Path(root) / f"layer-{idx:05d}.safetensors", device="cpu")
    prefix = f"model.layers.{idx}."
    if set(weights) != {prefix + name + ".weight" for name in PROJECTIONS}:
        raise ValueError(f"unexpected tensor set for layer {idx}")
    layer.load_state_dict({k[len(prefix):]: v for k, v in weights.items()}, strict=True)
