# Intermediate-state evaluation

These are new reference implementations of the six families described in
the appendix. They load a full pretrained Qwen3 text model and its tokenizer
with `from_pretrained` and collect fresh activations on supplied public text. They do not load traces from another service.
The original training checkpoints, exact data split, historical hyperparameters
and the three third-party defenses are not included. The scripts evaluate
LOTUS and its controls. They do not regenerate the historical four-defense table.

## Inputs and commands

Use `--beta-dist U --beta-injection before_layer0` for uniform masking
at the embedding output. The defaults are `N` and `after_layer0`.
The beta-only and LOTUS runs use the same [mask settings](../../Lotus_pub/readme.md#additive-mask),
which are recorded in the report. The plaintext run is unchanged.

Pass a model directory or a Hugging Face ID such as `Qwen/Qwen3-1.7B`.
Use `--offline` for local files or cached snapshots only. Missing or mismatched
model weights stop the run. Use distinct train and held-out files. Plain text uses nonempty lines. For
JSONL, set `--field` to the public text field. Tokenization concatenates the
records in each split without special tokens and takes nonoverlapping windows.
Exact duplicate windows across splits cause an error. Prepare the splits
before tokenization to avoid document overlap. The numbers below are explicit
rerun settings. Adjust them to the available corpus and report any changes.

```bash
python experiments/security/run_security.py --model /models/Qwen3-1.7B \
  --train-file /data/wt2/train.txt --test-file /data/wt2/test.txt \
  --length 1024 --train 8 --test 2 --device cuda:0 --dtype float16 \
  --steps 50 --epochs 10 --rank 64 --seed 42 --output outputs/wt2.json

python experiments/security/run_security.py --model /models/Qwen3-1.7B \
  --train-file /data/evol/train.jsonl --test-file /data/evol/test.jsonl \
  --field instruction --k 2048 --train 8 --test 2 --device cuda:0 --dtype float16 \
  --steps 50 --epochs 10 --rank 64 --seed 42 --output outputs/evol.json
```

For a short integration run, append `--smoke` to either command and choose
a new output file. This caps the window length at 8, the train/test counts at
3/2, the ER steps and decoder epochs at 2, and the SVD rank at 4. It uses the
same checkpoint, tokenizer, precision and input files as the regular run.
These small samples test execution only.

The following test verifies the last block runs for every window in each
variant and checks all six metrics. It skips when the inputs are unset.

```bash
LOTUS_TEST_MODEL=/models/Qwen3-1.7B LOTUS_TEST_TRAIN=/data/wt2/train.txt \
  LOTUS_TEST_TEST=/data/wt2/test.txt python -m pytest -q experiments/security
```

## Protocol

Each window passes through the full plaintext backbone and two full LOTUS
forwards. Hooks record outputs of blocks 1 and 2 (zero-based). ER alone
uses a frozen view of blocks 0 and 1 to match the first observation before
final normalization. All other attacks use the collected states.

| Variant | Observation |
| --- | --- |
| `none` | Plaintext block outputs. |
| `beta` | The trusted evaluator sets token permutations to identity before the first offloaded block and removes the static feature permutation from the captured outputs. The additive mask stays in place. |
| `lotus` | Unmodified masked outputs in the worker's feature and token order. |

The two protected forwards share a request seed per window to pair their
additive masks. Each starts with an empty cache. For LOTUS Delta-Align, only
the evaluator permutes the reference features and leaves token order intact.

| Family | Reference procedure |
| --- | --- |
| ER | Optimize continuous inputs through the frozen plaintext prefix, then select nearest token embeddings. |
| TBS | Compare rows and embeddings in the leading right-singular subspace of the observed matrix. |
| CLS | Train a multilayer classifier on the training windows and their original token order. |
| AUG | Add stochastic feature dropout examples to CLS. |
| SEMI | Initialize pseudo-labels from public embeddings and enforce prediction consistency without training token labels. |
| GEN | Train a GRU encoder and autoregressive GRU decoder with teacher forcing. |

Supervised decoders use the training vocabulary. SEMI uses its pseudo-label
vocabulary. There is no oracle row alignment. Token F1 uses multiset overlap
per window, averaged across the held-out split. Defense is 100 minus F1 in
percent. Max F1 takes the maximum across the selected attacks. The default
runs all six. Delta-Align is 100 times mean flattened cosine similarity, not
a fraction of exact index matches. The report records model depth, hidden size, revision when available,
settings and hashes of both tokenized splits. It contains no raw texts or reconstructed prompts.
