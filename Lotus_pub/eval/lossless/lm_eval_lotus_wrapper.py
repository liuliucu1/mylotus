"""
lm_eval_lotus_wrapper.py
========================
lm-eval (v0.4.x) LM wrapper for plaintext and LOTUS V3 secure models.

Supports:
  - loglikelihood: MMLU, lambada_openai, etc.
  - loglikelihood_rolling: WikiText-2 PPL
  - generate_until: GSM8K (plaintext only; secure returns "")

Records per-forward logits for post-hoc comparison (max|Δlogit|, token match).

Usage:
    from lm_eval_lotus_wrapper import LOTUSModelLM
    import lm_eval

    lm = LOTUSModelLM(model, tokenizer, is_secure=False)
    results = lm_eval.simple_evaluate(model=lm, tasks=["wikitext"], num_fewshot=0)
"""

from __future__ import annotations

import os
import json
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

try:
    from lm_eval.api.model import LM
    from lm_eval.api.instance import Instance
except ImportError:
    raise ImportError("lm_eval not installed. Run: pip install lm_eval>=0.4")


class LOTUSModelLM(LM):
    """Wraps either a plain HF CausalLM or a SecureV3 model for lm-eval."""

    def __init__(
        self,
        model,
        tokenizer,
        is_secure: bool = False,
        max_length: int = 4096,
        batch_size: int = 1,
        record_logits: bool = False,
        logit_log_path: Optional[str] = None,
    ):
        super().__init__()
        self._model = model
        self._tokenizer = tokenizer
        self._is_secure = is_secure
        self._max_length = max_length
        self._batch_size_val = batch_size

        self._record_logits = record_logits
        self._logit_log_path = logit_log_path
        self._logit_records: list[dict] = []

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

    @property
    def eot_token_id(self):
        return self._tokenizer.eos_token_id

    @property
    def prefix_token_id(self) -> int:
        t = self._tokenizer
        if getattr(t, "bos_token_id", None) is not None:
            return t.bos_token_id
        return t.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def max_gen_toks(self):
        return 256

    @property
    def batch_size(self):
        return self._batch_size_val

    @property
    def device(self):
        if self._is_secure:
            try:
                return next(self._model.layers[0].self_attn.q_proj.parameters()).device
            except (StopIteration, AttributeError):
                return torch.device("cpu")
        try:
            return next(self._model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @property
    def tokenizer_name(self):
        return getattr(self._tokenizer, "name_or_path", "unknown")

    def tok_encode(self, string: str, add_special_tokens: bool = False):
        return self._tokenizer.encode(string, add_special_tokens=add_special_tokens)

    def tok_decode(self, tokens):
        return self._tokenizer.decode(tokens, skip_special_tokens=True)

    def _model_forward(self, input_ids: torch.Tensor, attention_mask=None):
        """Returns logits tensor [B, N, V]."""
        with torch.no_grad():
            if self._is_secure:
                logits = self._model(input_ids, attention_mask=attention_mask, sigma=1.0)
                if isinstance(logits, tuple):
                    logits = logits[0]
            else:
                out = self._model(input_ids, attention_mask=attention_mask)
                logits = out.logits if hasattr(out, "logits") else out
        return logits.float()

    def loglikelihood(self, requests: list) -> list:
        results = []
        for req in requests:
            ctx_str, cont_str = req.args
            ctx_enc = self.tok_encode(ctx_str)
            cont_enc = self.tok_encode(cont_str)

            if not ctx_enc:
                ctx_enc = [self.eot_token_id]

            full_enc = (ctx_enc + cont_enc)
            if len(full_enc) > self._max_length:
                full_enc = full_enc[-self._max_length:]
            cont_len = len(cont_enc)
            if cont_len >= len(full_enc):
                cont_len = len(full_enc) - 1

            input_ids = torch.tensor([full_enc], dtype=torch.long, device=self.device)
            logits = self._model_forward(input_ids)

            shift_logits = logits[0, -(cont_len + 1):-1, :]
            shift_labels = input_ids[0, -cont_len:]
            shift_labels = shift_labels.to(shift_logits.device)

            log_probs = F.log_softmax(shift_logits, dim=-1)
            token_lps = log_probs.gather(1, shift_labels.unsqueeze(1)).squeeze(1)
            total_lp = token_lps.sum().item()

            greedy = shift_logits.argmax(dim=-1)
            is_greedy = bool((greedy == shift_labels).all().item())

            if self._record_logits:
                self._logit_records.append({
                    "type": "loglikelihood",
                    "logits_last": logits[0, -1, :].cpu().half().tolist(),
                    "greedy_ids": greedy.cpu().tolist(),
                    "label_ids": shift_labels.cpu().tolist(),
                })

            results.append((total_lp, is_greedy))
        return results

    def _continuation_logprob_sum(
        self, context_enc: list[int], continuation_enc: list[int]
    ) -> float:
        if not continuation_enc:
            return 0.0
        contlen = len(continuation_enc)
        combined = context_enc + continuation_enc
        if len(combined) > self._max_length + 1:
            combined = combined[-(self._max_length + 1):]
        inp = combined[:-1]
        inplen = len(inp)
        if inplen < 1:
            return float("-inf")
        contlen = min(contlen, inplen)
        if contlen < 1:
            return 0.0
        input_ids = torch.tensor([inp], dtype=torch.long, device=self.device)
        logits = self._model_forward(input_ids)[0]
        slice_logits = logits[inplen - contlen : inplen]
        cont_tokens = combined[-contlen:]
        labels = torch.tensor(cont_tokens, dtype=torch.long, device=self.device)
        log_probs = F.log_softmax(slice_logits, dim=-1)
        token_lps = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        return token_lps.sum().item()

    def loglikelihood_rolling(self, requests: list, disable_tqdm: bool = False) -> list:
        from lm_eval import utils as lm_eval_utils

        results = []
        for req in requests:
            (string,) = req.args
            enc = self.tok_encode(string)
            if not enc:
                results.append(-float("inf"))
                continue

            total_lp = 0.0
            prefix = self.prefix_token_id
            for pair in lm_eval_utils.get_rolling_token_windows(
                enc, prefix, self._max_length, 1
            ):
                context_enc, continuation_enc = lm_eval_utils.make_disjoint_window(pair)
                total_lp += self._continuation_logprob_sum(context_enc, continuation_enc)
            results.append(total_lp)
        return results

    def generate_until(self, requests: list) -> list:
        results = []
        for req in requests:
            ctx_str = req.args[0]
            gen_kwargs = req.args[1] if len(req.args) > 1 else {}

            if self._is_secure:
                results.append("")
                continue

            max_gen = gen_kwargs.get("max_gen_toks", self.max_gen_toks)
            stop_seqs = gen_kwargs.get("until", [])
            if isinstance(stop_seqs, str):
                stop_seqs = [stop_seqs]

            ctx_enc = self.tok_encode(ctx_str)
            max_ctx = self._max_length - max_gen
            if len(ctx_enc) > max_ctx:
                ctx_enc = ctx_enc[-max_ctx:]

            input_ids = torch.tensor([ctx_enc], dtype=torch.long, device=self.device)

            with torch.no_grad():
                output = self._model.generate(
                    input_ids,
                    max_new_tokens=max_gen,
                    do_sample=False,
                    eos_token_id=self.eot_token_id,
                )

            gen_tokens = output[0, input_ids.shape[1]:]
            gen_str = self.tok_decode(gen_tokens.tolist())

            for s in stop_seqs:
                idx = gen_str.find(s)
                if idx >= 0:
                    gen_str = gen_str[:idx]

            results.append(gen_str)
        return results

    def save_logit_log(self, path: Optional[str] = None):
        path = path or self._logit_log_path
        if path and self._logit_records:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                json.dump(self._logit_records, f)
            print(f"[LOTUSModelLM] Saved {len(self._logit_records)} logit records → {path}")

    def clear_logit_log(self):
        self._logit_records.clear()


# ---------------------------------------------------------------------------
# Logit comparison utilities
# ---------------------------------------------------------------------------

@torch.no_grad()
def compare_logits_per_dataset(
    plaintext_model,
    secure_model,
    input_ids_list: list[torch.Tensor],
    is_qwen3: bool = True,
) -> dict:
    all_max_diffs = []
    all_matches = 0
    all_tokens = 0
    per_sample = []

    for ids in input_ids_list:
        device = ids.device
        pt_out = plaintext_model(ids)
        pt_logits = (pt_out.logits if hasattr(pt_out, "logits") else pt_out).float()

        s_logits = secure_model(ids, sigma=1.0).float().to(device)

        L_min = min(pt_logits.shape[1], s_logits.shape[1])
        pt_l = pt_logits[0, -L_min:, :]
        s_l = s_logits[0, -L_min:, :]

        diff = (pt_l - s_l).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()

        pt_tok = pt_l.argmax(dim=-1)
        s_tok = s_l.argmax(dim=-1)
        match = (pt_tok == s_tok).sum().item()
        total = pt_tok.numel()

        all_max_diffs.append(max_diff)
        all_matches += match
        all_tokens += total

        per_sample.append({
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "token_match_rate": match / total if total > 0 else 1.0,
        })

    return {
        "max_abs_diff": max(all_max_diffs) if all_max_diffs else 0.0,
        "mean_abs_diff": sum(d["mean_abs_diff"] for d in per_sample) / max(len(per_sample), 1),
        "token_match_rate": all_matches / all_tokens if all_tokens > 0 else 1.0,
        "per_sample": per_sample,
    }


@torch.no_grad()
def compare_logits_sequential(
    model_loader_fn,
    secure_builder_fn,
    input_ids_list: list[torch.Tensor],
    device: str = "cuda",
) -> dict:
    import gc

    print("[compare] Loading plaintext model...")
    model, tokenizer = model_loader_fn()
    pt_logits_list = []
    for i, ids in enumerate(input_ids_list):
        ids_dev = ids.to(device)
        out = model(ids_dev)
        logits = (out.logits if hasattr(out, "logits") else out).float().cpu()
        pt_logits_list.append(logits)
        if (i + 1) % 10 == 0:
            print(f"  plaintext: {i+1}/{len(input_ids_list)}")

    print("[compare] Building secure model...")
    secure_model = secure_builder_fn(model)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    all_max_diffs = []
    all_matches = 0
    all_tokens = 0
    per_sample = []

    for i, ids in enumerate(input_ids_list):
        ids_dev = ids.to(device)
        s_logits = secure_model(ids_dev, sigma=1.0).float().cpu()
        pt_logits = pt_logits_list[i]

        L_min = min(pt_logits.shape[1], s_logits.shape[1])
        pt_l = pt_logits[0, -L_min:, :]
        s_l = s_logits[0, -L_min:, :]

        diff = (pt_l - s_l).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        pt_tok = pt_l.argmax(dim=-1)
        s_tok = s_l.argmax(dim=-1)
        match = (pt_tok == s_tok).sum().item()
        total = pt_tok.numel()

        all_max_diffs.append(max_diff)
        all_matches += match
        all_tokens += total
        per_sample.append({
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "token_match_rate": match / total if total > 0 else 1.0,
        })
        if (i + 1) % 10 == 0:
            print(f"  secure: {i+1}/{len(input_ids_list)}")

    del secure_model, pt_logits_list
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "max_abs_diff": max(all_max_diffs) if all_max_diffs else 0.0,
        "mean_abs_diff": sum(d["mean_abs_diff"] for d in per_sample) / max(len(per_sample), 1),
        "token_match_rate": all_matches / all_tokens if all_tokens > 0 else 1.0,
        "per_sample": per_sample,
    }
