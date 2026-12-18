"""Reference implementations for the six families and paired mask ablations."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Lotus_pub"))
from transformers import AutoConfig, AutoTokenizer
from lotus.masking import add_beta_arguments
from lotus.qwen3 import Qwen3ForCausalLM, SecureQwen3ForCausalLMV3

if __package__:
    from .attacks import evaluate
else:
    from attacks import evaluate

FAMILIES = ("ER", "TBS", "CLS", "AUG", "SEMI", "GEN")


def load_windows(path, tokenizer, count, length, field):
    tokens = []
    with path.open(encoding="utf-8") as src:
        for line in src:
            if not line.strip():
                continue
            text = json.loads(line)[field] if path.suffix == ".jsonl" else line
            tokens.extend(tokenizer.encode(text, add_special_tokens=False))
            if len(tokens) >= count * length:
                return torch.tensor(tokens[:count * length]).reshape(count, length)
    raise ValueError(f"{path.name} has fewer than {count * length} tokens")


def inputs(args):
    source = args.model
    options = {"local_files_only": args.offline}
    config = AutoConfig.from_pretrained(source, **options)
    if config.model_type != "qwen3" or config.num_hidden_layers < 3:
        raise ValueError("expected a Qwen3 text checkpoint with at least three blocks")
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    train, test = [load_windows(path, tokenizer, n, args.length, args.field)
                   for path, n in [(args.train_file, args.train), (args.test_file, args.test)]]
    if set(map(tuple, train.tolist())) & set(map(tuple, test.tolist())):
        raise ValueError("duplicate windows across splits")
    model, info = Qwen3ForCausalLM.from_pretrained(
        source, dtype=getattr(torch, args.dtype), output_loading_info=True, **options)
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"incomplete checkpoint ({key}): {info[key][:5]}")
    return model.eval().requires_grad_(False), train.to(args.device), test.to(args.device)


def recovery_prefix(backbone):
    # ER needs the pre-norm output of block 1. Share the frozen modules, but
    # give this view its own registry so provisioning can consume the backbone.
    prefix = copy.copy(backbone)
    prefix._modules = backbone._modules.copy()
    prefix.layers = backbone.layers[:2]
    prefix.norm = nn.Identity()
    return prefix.eval()


def capture_pair(layers, start, forward):
    observed = []

    def record(layer, inp, out):
        observed.append(out.detach().float().clone())

    with layers[start].register_forward_hook(record), \
            layers[start + 1].register_forward_hook(record):
        forward()
    first, second = observed
    return first, second


def alignment_score(ref, delta):
    # Avoid reporting an alignment above 100% from float32 reduction error.
    return F.cosine_similarity(ref.flatten().double(), delta.flatten().double(),
                               dim=0).clamp(-1, 1).item()


def beta_only(secure, sample, kwargs):
    # init_request samples the same beta as the paired LOTUS pass. Replace
    # sequence indices before the first offloaded block, for this pass only.
    def keep_order(layer, inp):
        tee = secure.tee
        identity = torch.arange(sample.size(1), device=tee.tee_device)
        tee.Pi_s = [identity] * len(secure.layers)
        tee.Pi_s_inv = [identity] * len(secure.layers)

    with secure.layers[0].register_forward_pre_hook(keep_order):
        pair = capture_pair(secure.layers, 0, lambda: secure(sample, **kwargs))
    # The evaluator removes the fixed feature transform for this control only.
    inverse = secure.tee.P1_inv.to(sample.device)
    return tuple(x[..., inverse] for x in pair)


@torch.no_grad()
def traces(model, ids, args):
    backbone = model.model.to(args.device)
    rows = {name: [] for name in ("none", "beta", "lotus")}
    alignment = {k: [] for k in rows}
    deltas = []
    for sample in ids.split(1):
        first, second = capture_pair(
            backbone.layers, 1, lambda: backbone(sample, use_cache=False))
        rows["none"].append(first)
        delta = second - first
        deltas.append(delta)
        alignment["none"].append(alignment_score(delta, delta))

    # Preserve just the frozen modules used by ER while converting every
    # offloaded block. No second full plaintext model is kept in memory.
    prefix = recovery_prefix(backbone)
    secure = SecureQwen3ForCausalLMV3.from_qwen3(
        model.cpu(), tee_device="cpu", layer_devices=[args.device],
        perm_seed=args.seed, use_v4=True,
        beta_dist=args.beta_dist, beta_injection=args.beta_injection).eval()
    perm = secure.tee.P1.to(args.device)
    for i, sample in enumerate(ids.split(1)):
        kwargs = dict(sigma=args.sigma, logits_to_keep=1, init_rng_seed=args.seed + i)
        for name in ("beta", "lotus"):
            secure.tee.reset_kv_cache()
            if name == "beta":
                first, second = beta_only(secure, sample, kwargs)
                ref = deltas[i]
            else:
                first, second = capture_pair(
                    secure.layers, 0, lambda: secure(sample, **kwargs))
                ref = deltas[i][..., perm]
            rows[name].append(first)
            alignment[name].append(alignment_score(ref, second - first))
    return prefix.to(args.device), {k: torch.cat(v) for k, v in rows.items()}, alignment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", required=True, help="Qwen3 checkpoint directory or Hub ID")
    parser.add_argument("--offline", action="store_true", help="use only local or cached files")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--field", default="instruction")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--seed", type=int, default=42)
    add_beta_arguments(parser)
    parser.add_argument("--sigma", "--beta-scale", type=float, default=1.0,
                        help="Standard deviation for N, half-width for U")
    parser.add_argument("--length", "--k", type=int, default=2048)
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--test", type=int, default=2)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--attacks", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.smoke:
        for key, limit in dict(length=8, train=3, test=2, steps=2, epochs=2, rank=4).items():
            setattr(args, key, min(getattr(args, key), limit))
    if min(args.length, args.train, args.test, args.epochs, args.steps, args.rank, args.sigma) <= 0:
        parser.error("counts and sigma must be positive")
    if args.output.exists():
        parser.error("select a new output path")
    if Path(args.model).is_dir():
        args.model = Path(args.model)
    torch.manual_seed(args.seed)
    model, train, test = inputs(args)
    prefix, inputs_by_variant, scores = traces(model, torch.cat((train, test)), args)
    report = {"run": "checkpoint-smoke" if args.smoke else "reference-rerun",
              "checkpoint": {"model_type": model.config.model_type,
                             "layers": model.config.num_hidden_layers,
                             "hidden_size": model.config.hidden_size,
                             "revision": getattr(model.config, "_commit_hash", None)},
              "settings": {k: v.name if isinstance(v, Path) else v for k, v in vars(args).items()},
              "split_sha256": [hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()
                               for t in (train, test)], "variants": {}}
    del model
    for name, x in inputs_by_variant.items():
        torch.manual_seed(args.seed)
        attacks = evaluate(prefix, x[:args.train], x[args.train:], train, test, args)
        report["variants"][name] = {
            "attacks": attacks,
            "max_f1_pct": max(row["token_f1_pct"] for row in attacks.values()),
            "delta_align_pct": 100 * sum(scores[name][args.train:]) / args.test,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    main()
