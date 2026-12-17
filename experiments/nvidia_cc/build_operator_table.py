"""Build the per-operator timing table from aggregated H20 artifacts.

Reads the summaries.csv and operators.csv files produced by
run_aggregate_h20.sh (pulled from the server), prints a Markdown table,
and emits a LaTeX table `tab:operator-breakdown`.

Usage:
    python3 build_operator_table.py <aggregated_root> [context] [output_dir]

<aggregated_root> must contain c<context>/summaries.csv and operators.csv.
"""

import csv
import sys
from pathlib import Path


DISPLAY_ORDER = [
    "layer0", "init_request", "rmsnorm_attn_v4", "attention_total",
    "qkv_projection", "qk_rmsnorm", "rope", "kv_cache_update", "attention",
    "output_projection", "tee_mlp_with_residual", "mlp_total",
    "mlp_gate_up", "mlp_activation", "mlp_down", "finalize",
    "lotus_security_ops_total", "lm_head", "token_select",
]


def load_rows(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def index_summaries(rows):
    index = {}
    for row in rows:
        key = (row["mode"], row["phase"], row["summary"])
        index[key] = float(row["median_us"]) / 1000.0
    return index


def index_operators(rows):
    index = {}
    for row in rows:
        key = (row["mode"], row["phase"], row["operator"])
        index[key] = {
            "per_request_ms": float(row["median_run_total_us"]) / 1000.0
            if row["median_run_total_us"] else None,
            "share": float(row["end_to_end_share"])
            if row["end_to_end_share"] else None,
        }
    return index


def fmt(value):
    if value is None:
        return "--"
    if value >= 100:
        return "%.0f" % value
    if value >= 1:
        return "%.1f" % value
    return "%.3f" % value


def collect(summary_index, operator_index, ctx):
    """Yield (label, indent, plain_prefill, lotus_prefill, plain_decode,
    lotus_decode) rows in display order."""
    rows = []
    summaries = {
        name for name in DISPLAY_ORDER
        if any(key[2] == name for key in summary_index)
    }
    for name in DISPLAY_ORDER:
        leaf = name not in summaries
        plain_pf = summary_index.get(("plaintext", "prefill", name))
        lotus_pf = summary_index.get(("lotus", "prefill", name))
        plain_dc = summary_index.get(("plaintext", "decode_steady", name))
        lotus_dc = summary_index.get(("lotus", "decode_steady", name))
        if leaf:
            info = operator_index.get(("plaintext", "prefill", name)) or \
                operator_index.get(("lotus", "prefill", name))
            if info is None:
                continue
            plain_pf = (operator_index.get(("plaintext", "prefill", name)) or {}).get("per_request_ms")
            lotus_pf = (operator_index.get(("lotus", "prefill", name)) or {}).get("per_request_ms")
            plain_dc = (operator_index.get(("plaintext", "decode_steady", name)) or {}).get("per_request_ms")
            lotus_dc = (operator_index.get(("lotus", "decode_steady", name)) or {}).get("per_request_ms")
        if all(value is None for value in (plain_pf, lotus_pf, plain_dc, lotus_dc)):
            continue
        rows.append((name, leaf, plain_pf, lotus_pf, plain_dc, lotus_dc))
    return rows


def print_markdown(rows, ctx):
    print("\nContext %d — per-request GPU time (ms), median of 20 repetitions" % ctx)
    print("(decode columns are the full 128-step decode window per request)\n")
    print("| Operator | Plain prefill | LOTUS prefill | Plain decode(128) | LOTUS decode(128) | decode Δ |")
    print("|---|---|---|---|---|---|")
    for name, leaf, pp, lp, pd, ld in rows:
        label = ("\\quad " if leaf else "**") + name + ("**" if not leaf else "")
        delta = None
        if pd is not None and ld is not None:
            delta = ld - pd
        print("| %s | %s | %s | %s | %s | %s |" % (
            label, fmt(pp), fmt(lp), fmt(pd), fmt(ld),
            "--" if delta is None else "%+.3f" % delta,
        ))


def build_latex(rows, ctx, out_path):
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Per-operator GPU time breakdown on real NVIDIA H20 CC "
        r"hardware, context length %d, Qwen3-1.7B, FP16. Per-request "
        r"medians over 20 repetitions. Prefill values are the full "
        r"request prefill; decode values are the 128-step decode window "
        r"per request (divide by 128 for per-token). Grouped rows follow "
        r"the operator taxonomy; indented rows are leaf operators. "
        r"\texttt{--}: operator does not exist in that mode. Leaf sums "
        r"cover 67--85\%% of phase totals; the remainder is "
        r"inter-operator GPU time not attributed to a leaf.}" % ctx
    )
    lines.append(r"\label{tab:operator-breakdown}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\begin{tabular}{@{}l rrrr r@{}}")
    lines.append(r"\toprule")
    lines.append(
        r" & \multicolumn{2}{c}{Prefill (ms/req)}"
        r" & \multicolumn{2}{c}{Decode (ms/128 tokens)} & \\"
    )
    lines.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    lines.append(
        r"Operator & Plain & \sysname{}-GT & Plain & \sysname{}-GT"
        r" & $\Delta$decode \\"
    )
    lines.append(r"\midrule")
    for name, leaf, pp, lp, pd, ld in rows:
        label = (
            r"\quad\texttt{%s}" % name.replace("_", r"\_")
            if leaf else r"\textbf{%s}" % name.replace("_", r"\_")
        )
        delta = "--"
        if pd is not None and ld is not None:
            delta = "%+.3f" % (ld - pd)
        lines.append("%s & %s & %s & %s & %s & %s \\\\" % (
            label, fmt(pp), fmt(lp), fmt(pd), fmt(ld), delta,
        ))
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    root = Path(sys.argv[1])
    ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else root
    ctx_dir = root / ("c%d" % ctx)
    summary_index = index_summaries(load_rows(ctx_dir / "summaries.csv"))
    operator_index = index_operators(load_rows(ctx_dir / "operators.csv"))
    rows = collect(summary_index, operator_index, ctx)
    print_markdown(rows, ctx)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / ("tab_operator_breakdown_c%d.tex" % ctx)
    build_latex(rows, ctx, out_path)
    print("\nwrote: %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
