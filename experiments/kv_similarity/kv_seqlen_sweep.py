"""Table 2 sweep: CosSim(x, x*Pi) vs N, in-memory (default 32 points 1k..32k).

No KV-cache files: plaintext forward gives x; LOTUS side x*Pi is synthesized
by index permutations (K: head shuffle; V: head + intra-head shuffle).
GPU-ready: --device cuda --dtype float32 (40GB card fits FP32 + 32k KV).

Writes outputs/kv_seqlen_sweep.csv: N,cos_k,pos_k,cos_v,pos_v
"""

import os

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import sys
import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_MODEL = os.environ.get("LOTUS_EVAL_MODEL")
CORPUS_DIR = Path(os.environ.get("LOTUS_CORPUS_DIR", "corpus"))
DEFAULT_OUT = Path("outputs/kv_seqlen_sweep.csv")
POS_CAP = 4096
PREFILL_CHUNK = 2048  # chunked prefill keeps FP32 attention scores O(chunk*N)

sys.path.insert(0, str(REPO_ROOT / "Lotus_pub"))
from lotus.qwen3.modeling_qwen3 import WeightPrePermuter  # noqa: E402


def flat(t: torch.Tensor) -> torch.Tensor:
    return t.transpose(1, 2).reshape(t.shape[2], -1)


def metrics(a: torch.Tensor, b: torch.Tensor):
    a_n = F.normalize(a.float(), dim=1)
    b_n = F.normalize(b.float(), dim=1)
    cosim = (a_n * b_n).sum(1).mean().item()
    a_s = a_n[:POS_CAP] if a_n.shape[0] > POS_CAP else a_n
    posrec = (
        (a_s @ b_n.T).argmax(1) == torch.arange(a_s.shape[0], device=a.device)
    ).float().mean().item() * 100.0
    return cosim, posrec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL)
    ap.add_argument("--corpus_dir", default=str(CORPUS_DIR))
    ap.add_argument("--out_csv", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--ns", default="",
                    help="comma-separated lengths in k, e.g. 8,12,16,20,24,28,32")
    args = ap.parse_args()
    if not args.model_path:
        ap.error("set --model_path to the evaluation checkpoint")
    if not Path(args.corpus_dir).is_dir():
        ap.error("set --corpus_dir to a directory containing .txt or .tex files")
    ns = [int(x) * 1024 for x in args.ns.split(",") if x.strip()] or [
        i * 1024 for i in range(1, 33)
    ]
    dtype = getattr(torch, args.dtype)

    text = "\n\n".join(
        pth.read_text(errors="ignore")
        for pth in sorted(Path(args.corpus_dir).iterdir())
        if pth.is_file() and pth.suffix in {".txt", ".tex"}
    )
    if not text.strip():
        ap.error("empty evaluation corpus")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    print(f"[corpus] tokens available: {ids.shape[1]}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=dtype, attn_implementation="sdpa"
    ).to(args.device).eval()
    perm = WeightPrePermuter(model.config, seed=42)
    Ph_kv = perm.Ph_kv
    Pc_kv = perm.Pc_kv

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "cos_k", "pos_k", "cos_v", "pos_v"])
        print(f"{'N':>6} | {'CosSim K':>8} {'PosRec K':>8} | "
              f"{'CosSim V':>8} {'PosRec V':>8} | {'s':>5}", flush=True)
        for N in ns:
            if ids.shape[1] < N:
                print(f"{N:>6} | skipped (corpus too small)", flush=True)
                continue
            t0 = time.time()
            seq = ids[:, :N].to(args.device)
            with torch.no_grad():
                cache = None
                for s in range(0, N, PREFILL_CHUNK):
                    out = model(input_ids=seq[:, s:s + PREFILL_CHUNK],
                                past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    del out
            past = cache
            if hasattr(past, "key_cache") and hasattr(past, "value_cache"):
                past = list(zip(past.key_cache, past.value_cache))
            elif hasattr(past, "to_legacy_cache"):
                past = past.to_legacy_cache()

            ck = pk = cv = pv = 0.0
            for layer in past:
                k, v = layer[0], layer[1]
                K = flat(k)
                V = flat(v)
                c1, p1 = metrics(K, K[..., Ph_kv])
                c2, p2 = metrics(V, V[..., Pc_kv])
                ck += c1
                pk += p1
                cv += c2
                pv += p2
            L = len(past)
            ck, pk, cv, pv = ck / L, pk / L, cv / L, pv / L
            w.writerow([N, f"{ck:.4f}", f"{pk:.2f}", f"{cv:.4f}", f"{pv:.2f}"])
            print(f"{N:>6} | {ck:8.4f} {pk:7.1f}% | {cv:8.4f} {pv:7.1f}% | "
                  f"{time.time()-t0:5.0f}", flush=True)
            del past, cache, seq
            torch.cuda.empty_cache()

    print(f"✓ wrote {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
