"""
Benchmark: GPU-Only vs Lotus vs Full-TEE across prompt lengths.

Usage:
    python benchmark_compare.py --url http://<gpu_worker_ip>:8000
    python benchmark_compare.py --url http://localhost:8000 --lengths 16 1024
"""

import argparse
import json
import sys
import time
import urllib.request

# ---------------------------------------------------------------------------
# Fixed sample text (~20K chars, ~5K English tokens).
# Source: opening of "Erta Ale" + "Transformer (deep learning)" Wikipedia,
# concatenated and lightly trimmed to be self-contained.
# For 16K tokens we repeat this block.
# ---------------------------------------------------------------------------
SAMPLE_TEXT = """
Artificial intelligence (AI) is the intelligence of machines or software, as
opposed to the intelligence of humans or animals. It is a field of study in
computer science that develops and studies intelligent machines. Such machines
may be called AIs. AI technology is widely used throughout industry, government,
and science. Some high-profile applications include advanced web search engines,
recommendation systems, interacting via human speech, self-driving cars,
generative and creative tools, and superhuman play and analysis in strategy games.

The field was founded as an academic discipline in 1956, and the field went
through multiple cycles of optimism, followed by periods of disappointment and
loss of funding, known as AI winters. Funding and interest vastly increased
after 2012 when deep learning surpassed all previous AI techniques, and after
2017 with the transformer architecture. This led to the AI spring of the
early 2020s, with companies, universities, and laboratories overwhelmingly
based in the United States pioneering significant advances in artificial
intelligence.

The growing use of artificial intelligence in the 21st century is influencing
a societal and economic shift towards increased automation, data-driven
decision-making, and the integration of AI systems into various economic
sectors and areas of life, impacting job markets, healthcare, government,
industry, education, propaganda, and disinformation. This raises questions
about the long-term effects, ethical implications, and risks of AI, prompting
discussions about regulatory policies to ensure the safety and benefits of
the technology.

The general problem of simulating (or creating) intelligence has been broken
into sub-problems. These consist of particular traits or capabilities that
researchers expect an intelligent system to display. The traits described
below have received the most attention and cover the scope of AI research.

Reasoning and problem solving. Early researchers developed algorithms that
imitated step-by-step reasoning that humans use when they solve puzzles or
make logical deductions. By the late 1980s and 1990s, methods were developed
for dealing with uncertain or incomplete information, employing concepts from
probability and economics.

Many of these algorithms are insufficient for solving large reasoning problems
because they experience a combinatorial explosion: they became exponentially
slower as the problems grew larger. Even humans rarely use the step-by-step
deduction that early AI research could model. They solve most of their
problems using fast, intuitive judgments. Accurate and efficient reasoning
is an unsolved problem.

Knowledge representation and knowledge engineering are central to classical
AI research. Some expert systems attempt to gather explicit knowledge
possessed by experts in some narrow domain. In addition, some projects
attempt to acquire common-sense knowledge. Many of the things people know
take the form of working assumptions. Knowledge representation and
reasoning are important in AI because intelligent behavior depends on an
internal model of the world.

Natural language processing allows programs to read, write and communicate
in human languages such as English. Specific problems include speech
recognition, speech synthesis, machine translation, information extraction,
information retrieval, and question answering. Early work, based on Noam
Chomsky's generative grammar and target principles in linguistics, had
difficulty with word-sense disambiguation unless restricted to small domains
known as micro-worlds. Margaret Masterman believed that it was meaning and
not grammar that was the key to understanding languages, and that thesauri
and not dictionaries should be the basis of computational language structure.

Modern deep learning techniques for NLP include word embedding, transformers,
and large language models. In 2019, generative pre-trained transformer (GPT)
language models began to generate coherent text, and by 2023 these models
were able to get human-level scores on the bar exam, SAT, GRE, and many
other real-world tests.

A transformer is a deep learning architecture developed by researchers at
Google and based on the multi-head attention mechanism, proposed in the 2017
paper "Attention Is All You Need". Text is converted to numerical
representations called tokens, and each token is converted into a vector via
looking up from a word embedding table. At each layer, each token is then
contextualized within the scope of the context window with other (unmasked)
tokens via a parallel multi-head attention mechanism, allowing the signal
for key tokens to be amplified and less important tokens to be diminished.

Transformers have the advantage of having no recurrent units, and therefore
require less training time than earlier recurrent neural architectures such
as long short-term memory (LSTM). Later variations have been widely adopted
for training large language models (LLM) on large (language) datasets, such
as the Wikipedia corpus and Common Crawl. This architecture is now used not
only in natural language processing and computer vision, but also in audio,
multi-modal processing, and robotics. It has also led to the development of
pre-trained systems, such as GPTs and BERT.

The original transformer operates on a traditional encoder-decoder
architecture, as described in the original paper. The encoder consists of
encoding layers that process the input iteratively one layer after another,
while the decoder consists of decoding layers that do the same thing to the
encoder's output. The function of each encoder layer is to generate encodings
that contain information about which parts of the inputs are relevant to each
other. It passes its encodings to the next encoder layer as inputs. Each
decoder layer does the reverse, taking all the encodings and using their
incorporated contextual information to generate an output sequence. To
achieve this, each encoder and decoder layer makes use of an attention
mechanism, which for each input, weighs the relevance of every other input
and draws information from them accordingly to produce the output. Each
decoder layer also has an additional attention mechanism which draws
information from the outputs of previous decoders, before the decoder layer
draws information from the encodings. Both the encoder and decoder layers
have a feed-forward neural network for additional processing of the outputs
and contain residual connections and layer normalization steps.

The scaled dot-product attention is the fundamental building block of
transformer models. Given a set of queries Q, keys K, and values V, the
attention function computes a weighted sum of the values, where the weight
assigned to each value is determined by the compatibility of the query with
the corresponding key. The attention mechanism allows the model to focus on
different parts of the input sequence when producing each element of the
output sequence.

Multi-head attention allows the model to jointly attend to information from
different representation subspaces at different positions. With a single
attention head, averaging inhibits this. Instead of performing a single
attention function with model-dimensional keys, values and queries, the
queries, keys and values are linearly projected h times with different,
learned linear projections. On each of these projected versions of queries,
keys and values, the attention function is performed in parallel, yielding
output values which are concatenated and once again projected, resulting in
the final values.

Position-wise feed-forward networks are applied to each position separately
and identically. This consists of two linear transformations with a ReLU
activation in between. While the linear transformations are the same across
different positions, they use different parameters from layer to layer.

Since the model contains no recurrence and no convolution, in order for the
model to make use of the order of the sequence, it must inject some
information about the relative or absolute position of the tokens in the
sequence. To this end, positional encodings are added to the input embeddings
at the bottoms of the encoder and decoder stacks. The positional encodings
have the same dimension as the embeddings, so that the two can be summed.

Large language models are artificial neural networks, typically built using
transformer architecture, that are pre-trained on vast amounts of text data.
They are designed to understand and generate human-like text. LLMs learn the
statistical patterns, grammar, facts, and even some reasoning abilities from
the training data. The pre-training phase involves predicting the next word
in a sentence or filling in missing words, which helps the model develop a
deep understanding of language structure and context.

After pre-training, LLMs can be fine-tuned for specific tasks such as
question answering, summarization, translation, and code generation. Some
notable examples of LLMs include GPT (Generative Pre-trained Transformer),
BERT (Bidirectional Encoder Representations from Transformers), LLaMA, and
PaLM. These models have demonstrated remarkable capabilities in various
natural language processing tasks and have become foundational components
in many AI applications.

The scaling laws of LLMs suggest that model performance improves predictably
with increases in model size, training data, and compute budget. This has led
to a trend of training increasingly larger models, with some reaching
hundreds of billions or even trillions of parameters. However, this scaling
comes with significant costs in terms of compute resources, energy
consumption, and environmental impact. Researchers are exploring more
efficient architectures and training methods to achieve better performance
with fewer resources.
""".strip()


def build_prompt(tokenizer, target_tokens: int) -> str:
    """Build a prompt of approximately `target_tokens` by truncating/repeating SAMPLE_TEXT."""
    # Repeat text enough to cover target length
    text = SAMPLE_TEXT
    while len(tokenizer.encode(text)) < target_tokens + 100:
        text = text + "\n\n" + SAMPLE_TEXT

    token_ids = tokenizer.encode(text)
    truncated_ids = token_ids[:target_tokens]
    return tokenizer.decode(truncated_ids)


def call_compare(url: str, prompt: str, max_new_tokens: int = 30, timeout: int = 600) -> dict:
    """Call the /compare endpoint and return parsed JSON."""
    payload = json.dumps({
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "temperature": 0,
    }).encode()

    req = urllib.request.Request(
        f"{url.rstrip('/')}/compare",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def format_table(results: list[dict]) -> str:
    """Format results into a Markdown table."""
    lines = []
    lines.append("")
    lines.append("### 实测速度对比：GPU-Only vs Lotus vs Full-TEE")
    lines.append("")
    lines.append("| Prompt Len | 方案 | Prefill (ms) | Decode (ms/tok) | 总耗时 (ms) | tok/s |")
    lines.append("|-----------|------|-------------|----------------|------------|-------|")

    for r in results:
        prompt_len = r["prompt_tokens"]
        for mode_key, mode_label in [("gpu_only", "GPU-Only"), ("lotus", "Lotus"), ("full_tee", "Full-TEE")]:
            m = r["modes"].get(mode_key)
            if m:
                lines.append(
                    f"| {prompt_len:>9} | {mode_label:<8} "
                    f"| {m['prefill_ms']:>11.1f} "
                    f"| {m['avg_decode_ms']:>14.1f} "
                    f"| {m['total_ms']:>10.1f} "
                    f"| {m['tps']:>5.1f} |"
                )
            else:
                lines.append(
                    f"| {prompt_len:>9} | {mode_label:<8} | {'N/A':>11} | {'N/A':>14} | {'N/A':>10} | {'N/A':>5} |"
                )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Benchmark GPU-Only vs Lotus vs Full-TEE")
    parser.add_argument("--url", type=str, default="http://localhost:8000",
                        help="GPU Worker HTTP URL")
    parser.add_argument("--lengths", type=int, nargs="+", default=[16, 1024, 16384],
                        help="Target prompt lengths in tokens (default: 16 1024 16384)")
    parser.add_argument("--max_new_tokens", type=int, default=30,
                        help="Tokens to generate per test (default: 30)")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Model path for tokenizer (default: auto-detect Qwen3-0.6B)")
    parser.add_argument("--skip_full_tee_above", type=int, default=4096,
                        help="Skip Full-TEE for prompts longer than N tokens (too slow)")
    args = parser.parse_args()

    # Load tokenizer
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("ERROR: transformers not installed. Run: pip install transformers")
        sys.exit(1)

    model_path = args.model_path
    if model_path is None:
        import os
        default = os.path.expanduser("~/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B/")
        if os.path.exists(default):
            model_path = default
        else:
            model_path = "Qwen/Qwen3-0.6B"

    print(f"Loading tokenizer from {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Build prompts
    prompts = {}
    for length in args.lengths:
        prompt = build_prompt(tokenizer, length)
        actual_len = len(tokenizer.encode(prompt))
        prompts[length] = (prompt, actual_len)
        print(f"  Prompt target={length} -> actual={actual_len} tokens ({len(prompt)} chars)")

    # Health check
    print(f"\nConnecting to {args.url} ...")
    try:
        req = urllib.request.Request(f"{args.url.rstrip('/')}/health")
        with urllib.request.urlopen(req, timeout=10) as resp:
            health = json.loads(resp.read())
            print(f"  Health: {health}")
    except Exception as e:
        print(f"  ERROR: Cannot reach GPU Worker: {e}")
        sys.exit(1)

    # Run benchmarks
    results = []
    for target_len in args.lengths:
        prompt, actual_len = prompts[target_len]
        print(f"\n{'='*60}")
        print(f"Benchmarking prompt_len={actual_len} (target={target_len})")
        print(f"{'='*60}")

        if target_len > args.skip_full_tee_above:
            print(f"  NOTE: Full-TEE will be very slow at {actual_len} tokens, "
                  f"consider --skip_full_tee_above")

        t0 = time.perf_counter()
        try:
            # Use longer timeout for long prompts
            timeout = max(600, target_len // 2)
            resp = call_compare(args.url, prompt, args.max_new_tokens, timeout=timeout)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        elapsed = time.perf_counter() - t0
        print(f"  Total benchmark time: {elapsed:.1f}s")

        modes = resp.get("modes", {})
        for mode_key, mode_label in [("gpu_only", "GPU-Only"), ("lotus", "Lotus"), ("full_tee", "Full-TEE")]:
            m = modes.get(mode_key)
            if m:
                print(f"  {mode_label:>10}: prefill={m['prefill_ms']:.1f}ms  "
                      f"decode={m['avg_decode_ms']:.1f}ms/tok  "
                      f"total={m['total_ms']:.1f}ms  "
                      f"tps={m['tps']:.1f}")

        results.append({
            "prompt_tokens": actual_len,
            "target_tokens": target_len,
            "max_new_tokens": args.max_new_tokens,
            "modes": modes,
        })

    # Print Markdown table
    if results:
        table = format_table(results)
        print(f"\n{'='*60}")
        print("MARKDOWN TABLE (copy to document):")
        print(f"{'='*60}")
        print(table)

        # Save raw JSON
        out_file = "benchmark_results.json"
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nRaw results saved to {out_file}")


if __name__ == "__main__":
    main()
