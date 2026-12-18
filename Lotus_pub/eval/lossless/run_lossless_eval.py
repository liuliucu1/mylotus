#!/usr/bin/env python3
"""
run_lossless_eval.py
====================
Main experiment: LOTUS vs Plaintext lossless evaluation.

For each model/dataset combination:
  1. Load plaintext model → run lm-eval → collect logits on sample inputs
  2. Build secure V3 model from same weights → run lm-eval → collect logits
  3. Compare logits: max|Δlogit|, token_match_rate
  4. Output JSON summary

Usage:
  python run_lossless_eval.py \
    --model_path /path/to/qwen_1.7B \
    --model_type qwen3 \
    --tasks wikitext,mmlu,lambada_openai,gsm8k \
    --device cuda:0 \
    --out_dir ./results_lossless

  python run_lossless_eval.py \
    --model_path /path/to/llama3-70b \
    --model_type llama3 \
    --tasks wikitext,mmlu,lambada_openai,gsm8k \
    --device auto \
    --out_dir ./results_lossless \
    --sequential
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parents[1]))
from lotus.masking import add_beta_arguments

_DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}

_QUANT_DTYPES = {"int8", "int4"}


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(
    model_path: str, model_type: str, device: str, dtype: str = "fp16",
):
    """Load plaintext HF model + tokenizer.

    Args:
        dtype: one of fp16, bf16, fp32, int8, int4.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    is_quant = dtype in _QUANT_DTYPES
    if is_quant:
        from transformers import BitsAndBytesConfig
        compute_dtype = torch.float16
        if dtype == "int8":
            bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        else:  # int4
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
            )
        load_kwargs = dict(
            quantization_config=bnb_cfg,
            torch_dtype=compute_dtype,
            trust_remote_code=True,
        )
    else:
        torch_dtype = _DTYPE_MAP[dtype]
        load_kwargs = dict(torch_dtype=torch_dtype, trust_remote_code=True)

    if device == "auto":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = {"": device}

    if model_type == "qwen3":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    elif model_type == "llama3":
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(model_path, **load_kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.eval()
    return model, tokenizer


def _dequantize_model(model):
    """Dequantize a bitsandbytes-quantized model to fp16 dense weights."""
    import bitsandbytes as bnb
    for name, module in model.named_modules():
        if isinstance(module, (bnb.nn.Linear8bitLt, bnb.nn.Linear4bit)):
            w = module.weight
            if hasattr(w, "CB") and w.CB is not None:
                deq = (w.CB.float() * w.SCB.float().unsqueeze(1) / 127.0).to(torch.float16)
            elif hasattr(module, "dequantize"):
                deq = module.dequantize().to(torch.float16)
            else:
                deq = w.data.to(torch.float16)
            new_linear = torch.nn.Linear(
                deq.shape[1], deq.shape[0],
                bias=module.bias is not None,
                device=deq.device, dtype=torch.float16,
            )
            new_linear.weight.data.copy_(deq)
            if module.bias is not None:
                new_linear.bias.data.copy_(module.bias.data.to(torch.float16))
            parts = name.rsplit(".", 1)
            parent = model if len(parts) == 1 else dict(model.named_modules())[parts[0]]
            setattr(parent, parts[-1] if len(parts) > 1 else parts[0], new_linear)
    return model


def build_secure_model(
    plaintext_model, model_type: str, tee_device: str = "cuda:1",
    is_quantized: bool = False, beta_dist="normal", beta_injection="after_layer0",
    keep_plaintext=False,
):
    """Build V3 secure model from plaintext model."""
    if is_quantized:
        print("  [build_secure] Dequantizing model for V3 permutation...")
        plaintext_model = _dequantize_model(plaintext_model)

    if model_type == "qwen3":
        from lotus.qwen3.modeling_qwen3 import SecureQwen3ForCausalLMV3
        return SecureQwen3ForCausalLMV3.from_qwen3(
            plaintext_model, tee_device=tee_device, perm_seed=42,
            beta_dist=beta_dist, beta_injection=beta_injection,
            release_source_layers=not keep_plaintext)
    elif model_type == "llama3":
        from lotus.llama3.modeling_llama3 import SecureLlama3ForCausalLMV3
        return SecureLlama3ForCausalLMV3.from_llama3(
            plaintext_model, tee_device=tee_device, perm_seed=42,
            beta_dist=beta_dist, beta_injection=beta_injection)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


# ---------------------------------------------------------------------------
# Dataset sampling for logit comparison
# ---------------------------------------------------------------------------

def sample_comparison_inputs(
    tokenizer,
    datasets_to_sample: list[str],
    n_per_dataset: int = 50,
    max_seq_len: int = 128,
    datasets_root: str | None = None,
) -> dict[str, list[torch.Tensor]]:
    """
    Sample tokenized inputs from each dataset for logit comparison.
    Returns {dataset_name: [tensor [1, N], ...]}.
    """
    from datasets import load_dataset

    results = {}

    local_dataset_map = {
        "wikitext": ("WikiText-2", "wikitext-2-raw-v1", "test"),
        "mmlu": ("MMLU", "all", "test"),
        "lambada_openai": ("lambada_openai", "default", "test"),
        "gsm8k": ("GSM8K", "main", "test"),
    }

    def _load_task_dataset(task_name: str):
        if datasets_root and task_name in local_dataset_map:
            rel_dir, config_name, split_name = local_dataset_map[task_name]
            local_path = Path(datasets_root) / rel_dir
            cache_dir = Path(datasets_root) / ".hf_cache" / "datasets"
            cache_dir.mkdir(parents=True, exist_ok=True)
            if not local_path.exists():
                raise FileNotFoundError(
                    f"Local dataset dir not found for {task_name}: {local_path}")
            return load_dataset(
                str(local_path), config_name, split=split_name,
                cache_dir=str(cache_dir),
            )
        if task_name == "wikitext":
            return load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        if task_name == "mmlu":
            return load_dataset("cais/mmlu", "all", split="test")
        if task_name == "lambada_openai":
            return load_dataset("lambada", split="test")
        if task_name == "gsm8k":
            return load_dataset("gsm8k", "main", split="test")
        raise ValueError(f"Unsupported dataset for sampling: {task_name}")

    for ds_name in datasets_to_sample:
        inputs = []
        try:
            if ds_name == "wikitext":
                ds = _load_task_dataset(ds_name)
                texts = [t for t in ds["text"] if len(t.strip()) > 50][:n_per_dataset * 2]
                for text in texts[:n_per_dataset]:
                    enc = tokenizer.encode(text, add_special_tokens=False)[:max_seq_len]
                    if len(enc) >= 4:
                        inputs.append(torch.tensor([enc], dtype=torch.long))

            elif ds_name == "mmlu":
                ds = _load_task_dataset(ds_name)
                for i, ex in enumerate(ds):
                    if i >= n_per_dataset:
                        break
                    q = ex["question"]
                    choices = ex["choices"]
                    prompt = f"Question: {q}\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\nAnswer:"
                    enc = tokenizer.encode(prompt, add_special_tokens=False)[:max_seq_len]
                    if len(enc) >= 4:
                        inputs.append(torch.tensor([enc], dtype=torch.long))

            elif ds_name == "lambada_openai":
                ds = _load_task_dataset(ds_name)
                for i, ex in enumerate(ds):
                    if i >= n_per_dataset:
                        break
                    text = ex["text"]
                    enc = tokenizer.encode(text, add_special_tokens=False)[:max_seq_len]
                    if len(enc) >= 4:
                        inputs.append(torch.tensor([enc], dtype=torch.long))

            elif ds_name == "gsm8k":
                ds = _load_task_dataset(ds_name)
                for i, ex in enumerate(ds):
                    if i >= n_per_dataset:
                        break
                    q = ex["question"]
                    prompt = f"Question: {q}\nAnswer: Let's think step by step."
                    enc = tokenizer.encode(prompt, add_special_tokens=False)[:max_seq_len]
                    if len(enc) >= 4:
                        inputs.append(torch.tensor([enc], dtype=torch.long))
            else:
                print(f"[WARN] Unknown dataset for sampling: {ds_name}, skipping")
                continue

        except Exception as e:
            print(f"[WARN] Failed to load dataset {ds_name}: {e}")
            vocab_size = tokenizer.vocab_size or 32000
            for _ in range(min(n_per_dataset, 20)):
                ids = torch.randint(1, vocab_size, (1, max_seq_len), dtype=torch.long)
                inputs.append(ids)

        results[ds_name] = inputs
        print(f"  Sampled {len(inputs)} inputs from {ds_name}")

    return results


# ---------------------------------------------------------------------------
# Logit comparison
# ---------------------------------------------------------------------------

@torch.no_grad()
def compare_all_datasets(
    plaintext_model,
    secure_model,
    dataset_inputs: dict[str, list[torch.Tensor]],
    device: str = "cuda",
) -> dict:
    results = {}
    for ds_name, inputs in dataset_inputs.items():
        if not inputs:
            results[ds_name] = {"max_abs_diff": 0.0, "token_match_rate": 1.0, "n_samples": 0}
            continue

        all_max_diffs = []
        total_match = 0
        total_tokens = 0

        for ids in inputs:
            ids_dev = ids.to(device)
            pt_out = plaintext_model(ids_dev)
            pt_logits = (pt_out.logits if hasattr(pt_out, "logits") else pt_out).float()

            s_logits = secure_model(ids_dev, sigma=1.0)
            if isinstance(s_logits, tuple):
                s_logits = s_logits[0]
            s_logits = s_logits.float().to(pt_logits.device)

            L_min = min(pt_logits.shape[1], s_logits.shape[1])
            pt_l = pt_logits[0, -L_min:, :]
            s_l = s_logits[0, -L_min:, :]

            diff = (pt_l - s_l).abs()
            all_max_diffs.append(diff.max().item())

            pt_tok = pt_l.argmax(dim=-1)
            s_tok = s_l.argmax(dim=-1)
            total_match += (pt_tok == s_tok).sum().item()
            total_tokens += pt_tok.numel()

        results[ds_name] = {
            "max_abs_diff": max(all_max_diffs) if all_max_diffs else 0.0,
            "mean_max_abs_diff": sum(all_max_diffs) / len(all_max_diffs) if all_max_diffs else 0.0,
            "token_match_rate": total_match / total_tokens if total_tokens > 0 else 1.0,
            "n_samples": len(inputs),
            "n_tokens": total_tokens,
        }
        print(f"  [{ds_name}] max|Δlogit|={results[ds_name]['max_abs_diff']:.6f}, "
              f"token_match={results[ds_name]['token_match_rate']:.6f}")

    return results


@torch.no_grad()
def compare_all_datasets_sequential(
    model_path: str,
    model_type: str,
    device: str,
    dataset_inputs: dict[str, list[torch.Tensor]],
    tee_device: str = "cuda:1",
    dtype: str = "fp16",
    beta_dist="normal", beta_injection="after_layer0",
) -> dict:
    """Sequential mode for large models (70B) that can't hold both simultaneously."""
    is_quant = dtype in _QUANT_DTYPES
    print("[sequential] Phase 1: Plaintext logits collection...")
    model, tokenizer = load_model_and_tokenizer(model_path, model_type, device, dtype=dtype)

    if device == "auto":
        infer_device = next(model.parameters()).device
    else:
        infer_device = torch.device(device)

    pt_logits_cache = {}
    for ds_name, inputs in dataset_inputs.items():
        pt_logits_cache[ds_name] = []
        for ids in inputs:
            ids_dev = ids.to(infer_device)
            out = model(ids_dev)
            logits = (out.logits if hasattr(out, "logits") else out).float().cpu()
            pt_logits_cache[ds_name].append(logits)
        print(f"  Plaintext: {ds_name} — {len(inputs)} samples done")

    print("[sequential] Phase 2: Building secure model...")
    secure_model = build_secure_model(
        model, model_type, tee_device, is_quantized=is_quant,
        beta_dist=beta_dist, beta_injection=beta_injection)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[sequential] Phase 3: Secure logits + comparison...")
    results = {}
    for ds_name, inputs in dataset_inputs.items():
        all_max_diffs = []
        total_match = 0
        total_tokens = 0

        for i, ids in enumerate(inputs):
            ids_dev = ids.to(infer_device)
            s_logits = secure_model(ids_dev, sigma=1.0)
            if isinstance(s_logits, tuple):
                s_logits = s_logits[0]
            s_logits = s_logits.float().cpu()

            pt_logits = pt_logits_cache[ds_name][i]
            L_min = min(pt_logits.shape[1], s_logits.shape[1])
            pt_l = pt_logits[0, -L_min:, :]
            s_l = s_logits[0, -L_min:, :]

            diff = (pt_l - s_l).abs()
            all_max_diffs.append(diff.max().item())

            pt_tok = pt_l.argmax(dim=-1)
            s_tok = s_l.argmax(dim=-1)
            total_match += (pt_tok == s_tok).sum().item()
            total_tokens += pt_tok.numel()

        results[ds_name] = {
            "max_abs_diff": max(all_max_diffs) if all_max_diffs else 0.0,
            "mean_max_abs_diff": sum(all_max_diffs) / len(all_max_diffs) if all_max_diffs else 0.0,
            "token_match_rate": total_match / total_tokens if total_tokens > 0 else 1.0,
            "n_samples": len(inputs),
            "n_tokens": total_tokens,
        }
        print(f"  [{ds_name}] max|Δlogit|={results[ds_name]['max_abs_diff']:.6f}, "
              f"token_match={results[ds_name]['token_match_rate']:.6f}")

    del secure_model, pt_logits_cache
    gc.collect()
    torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# lm-eval runner
# ---------------------------------------------------------------------------

def run_lm_eval(
    model,
    tokenizer,
    tasks: list[str],
    is_secure: bool = False,
    num_fewshot: int = 0,
    limit: int | None = None,
    lm_eval_include_path: str | None = None,
) -> dict:
    """Run lm-eval and return results dict."""
    import lm_eval
    from lm_eval_lotus_wrapper import LOTUSModelLM
    from lm_eval.tasks import TaskManager

    lm = LOTUSModelLM(
        model=model,
        tokenizer=tokenizer,
        is_secure=is_secure,
        max_length=4096,
        batch_size=1,
    )

    # Secure model can't do generate_until (gsm8k)
    if is_secure:
        tasks = [t for t in tasks if t != "gsm8k"]

    if not tasks:
        return {}

    task_manager = None
    if lm_eval_include_path:
        task_manager = TaskManager(include_path=lm_eval_include_path)
        print(f"  [lm-eval] include_path={lm_eval_include_path}")

    eval_results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=num_fewshot,
        limit=limit,
        batch_size=1,
        task_manager=task_manager,
    )

    return eval_results.get("results", {})


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment(args, dtype_override: str | None = None):
    dtype = dtype_override or args.dtype
    tee_device = args.tee_device
    beta_options = dict(beta_dist=args.beta_dist, beta_injection=args.beta_injection)
    is_quant = dtype in _QUANT_DTYPES

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [t.strip() for t in args.tasks.split(",")]
    task_map = {
        "wikitext": "wikitext",
        "mmlu": "mmlu",
        "lambada_openai": "lambada_openai",
        "gsm8k": "gsm8k",
    }
    lm_eval_tasks = [task_map.get(t, t) for t in tasks]

    print(f"{'='*60}")
    print(f"LOTUS Lossless Evaluation")
    print(f"  Model: {args.model_path}")
    print(f"  Type:  {args.model_type}")
    print(f"  Dtype: {dtype}")
    print(f"  Tasks: {tasks}")
    print(f"  Device: {args.device}")
    print(f"  TEE Device: {tee_device}")
    print(f"{'='*60}")

    # Step 1: Load tokenizer & sample comparison inputs
    print("\n[Step 1] Loading tokenizer and sampling comparison inputs...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dataset_inputs = sample_comparison_inputs(
        tokenizer,
        datasets_to_sample=tasks,
        n_per_dataset=args.n_compare_samples,
        max_seq_len=args.compare_seq_len,
        datasets_root=args.datasets_root,
    )

    # Step 2: Load plaintext model
    print(f"\n[Step 2] Loading plaintext model (dtype={dtype})...")
    t0 = time.time()
    model, _ = load_model_and_tokenizer(
        args.model_path, args.model_type, args.device, dtype=dtype)
    print(f"  Loaded in {time.time()-t0:.1f}s")

    # Step 3: Plaintext lm-eval
    plaintext_results = {}
    if not args.skip_lm_eval:
        print("\n[Step 3] Running plaintext lm-eval...")
        t0 = time.time()
        plaintext_results = run_lm_eval(
            model, tokenizer, lm_eval_tasks,
            is_secure=False,
            num_fewshot=args.num_fewshot,
            limit=args.limit,
            lm_eval_include_path=args.lm_eval_include_path,
        )
        print(f"  Done in {time.time()-t0:.1f}s")
        print(f"  Results: {json.dumps(plaintext_results, indent=2, default=str)}")

    # Step 4: Build secure model + logit comparison
    if args.sequential:
        print("\n[Step 4] Sequential logit comparison...")
        del model
        gc.collect()
        torch.cuda.empty_cache()

        comparison_results = compare_all_datasets_sequential(
            args.model_path, args.model_type, args.device,
            dataset_inputs, tee_device=tee_device, dtype=dtype, **beta_options,
        )

        if not args.skip_lm_eval:
            print("\n[Step 4b] Secure lm-eval (sequential reload)...")
            model2, _ = load_model_and_tokenizer(
                args.model_path, args.model_type, args.device, dtype=dtype)
            secure_model = build_secure_model(
                model2, args.model_type, tee_device, is_quantized=is_quant, **beta_options)
            del model2
            gc.collect()
            torch.cuda.empty_cache()

            t0 = time.time()
            secure_results = run_lm_eval(
                secure_model, tokenizer, lm_eval_tasks,
                is_secure=True,
                num_fewshot=args.num_fewshot,
                limit=args.limit,
                lm_eval_include_path=args.lm_eval_include_path,
            )
            print(f"  Done in {time.time()-t0:.1f}s")
            del secure_model
            gc.collect()
            torch.cuda.empty_cache()
        else:
            secure_results = {}
    else:
        print(f"\n[Step 4] Building secure model (tee_device={tee_device})...")
        t0 = time.time()
        secure_model = build_secure_model(
            model, args.model_type, tee_device, is_quantized=is_quant, keep_plaintext=True, **beta_options)
        print(f"  Built in {time.time()-t0:.1f}s")

        print("\n[Step 4b] Logit comparison...")
        infer_device = args.device if args.device != "auto" else str(next(model.parameters()).device)
        comparison_results = compare_all_datasets(
            model, secure_model, dataset_inputs, device=infer_device)

        secure_results = {}
        if not args.skip_lm_eval:
            print("\n[Step 4c] Running secure lm-eval...")
            t0 = time.time()
            secure_results = run_lm_eval(
                secure_model, tokenizer, lm_eval_tasks,
                is_secure=True,
                num_fewshot=args.num_fewshot,
                limit=args.limit,
                lm_eval_include_path=args.lm_eval_include_path,
            )
            print(f"  Done in {time.time()-t0:.1f}s")

        del model, secure_model
        gc.collect()
        torch.cuda.empty_cache()

    # Step 5: Aggregate and save
    print("\n[Step 5] Saving results...")

    summary = {
        "model_path": args.model_path,
        "model_type": args.model_type,
        "dtype": dtype,
        "tee_device": tee_device,
        **beta_options,
        "tasks": tasks,
        "device": args.device,
        "plaintext_eval": plaintext_results,
        "secure_eval": secure_results,
        "logit_comparison": comparison_results,
    }

    task_table = []
    for task in tasks:
        row = {"task": task}
        if task in plaintext_results:
            pr = plaintext_results[task]
            row["plaintext_acc"] = pr.get("acc,none", pr.get("acc", None))
            row["plaintext_ppl"] = pr.get("word_perplexity,none",
                                         pr.get("word_perplexity", None))
        if task in secure_results:
            sr = secure_results[task]
            row["secure_acc"] = sr.get("acc,none", sr.get("acc", None))
            row["secure_ppl"] = sr.get("word_perplexity,none",
                                      sr.get("word_perplexity", None))
        if task in comparison_results:
            cr = comparison_results[task]
            row["max_abs_diff"] = cr["max_abs_diff"]
            row["token_match_rate"] = cr["token_match_rate"]
        task_table.append(row)

    summary["task_table"] = task_table

    out_file = out_dir / f"lossless_eval_{args.model_type}_{dtype}.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nResults saved to {out_file}")

    print(f"\n{'='*80}")
    print(f"{'Task':<20} {'PT Acc':>10} {'SC Acc':>10} {'PT PPL':>10} {'SC PPL':>10} "
          f"{'max|Δ|':>10} {'TokMatch':>10}")
    print("-" * 80)
    for row in task_table:
        def fv(v, fmt=".4f"):
            return f"{v:{fmt}}" if v is not None else "--"
        print(f"{row['task']:<20} "
              f"{fv(row.get('plaintext_acc')):>10} "
              f"{fv(row.get('secure_acc')):>10} "
              f"{fv(row.get('plaintext_ppl'), '.2f'):>10} "
              f"{fv(row.get('secure_ppl'), '.2f'):>10} "
              f"{fv(row.get('max_abs_diff'), '.6f'):>10} "
              f"{fv(row.get('token_match_rate'), '.6f'):>10}")
    print("=" * 80)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="LOTUS vs Plaintext Lossless Evaluation")
    add_beta_arguments(parser)
    parser.add_argument("--model_path", required=True,
                       help="Path to pretrained model")
    parser.add_argument("--model_type", required=True, choices=["qwen3", "llama3"],
                       help="Model architecture")
    parser.add_argument("--tasks", default="wikitext,mmlu,lambada_openai,gsm8k",
                       help="Comma-separated task names")
    parser.add_argument("--device", default="cuda:0",
                       help="Device (cuda:N or auto)")
    parser.add_argument("--out_dir", default="./results_lossless",
                       help="Output directory")
    parser.add_argument("--sequential", action="store_true",
                       help="Sequential mode for large models (70B)")
    parser.add_argument("--n_compare_samples", type=int, default=50,
                       help="Number of samples per dataset for logit comparison")
    parser.add_argument("--compare_seq_len", type=int, default=128,
                       help="Max sequence length for comparison samples")
    parser.add_argument("--num_fewshot", type=int, default=0,
                       help="Number of few-shot examples for lm-eval")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of lm-eval examples (for debugging)")
    parser.add_argument("--skip_lm_eval", action="store_true",
                       help="Skip lm-eval, only do logit comparison")
    parser.add_argument("--dtype", default="fp16",
                       choices=["fp16", "bf16", "fp32", "int8", "int4"],
                       help="Model weight precision")
    parser.add_argument("--tee_device", default="cuda:1",
                       help="Device for TEE components")
    parser.add_argument("--run_all_dtypes", action="store_true",
                       help="Loop over fp16,bf16,fp32 (and int8,int4 if available)")
    parser.add_argument(
        "--datasets_root",
        default=os.environ.get("LOTUS_DATASETS_ROOT"),
        help="Local datasets root (default: $LOTUS_DATASETS_ROOT env var)",
    )
    parser.add_argument(
        "--lm_eval_include_path",
        default=str(THIS_DIR / "lm_eval_tasks_local"),
        help="Path containing custom lm-eval task YAMLs",
    )

    args = parser.parse_args()

    if args.run_all_dtypes:
        dtypes = ["fp16", "bf16", "fp32"]
        try:
            import bitsandbytes  # noqa: F401
            dtypes += ["int8", "int4"]
        except ImportError:
            print("[WARN] bitsandbytes not installed, skipping int8/int4")
        for dt in dtypes:
            print(f"\n{'#'*60}")
            print(f"# Running dtype={dt}")
            print(f"{'#'*60}")
            try:
                run_experiment(args, dtype_override=dt)
            except Exception as e:
                print(f"[ERROR] dtype={dt} failed: {e}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()
