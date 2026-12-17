"""Build the H20 CC validation LaTeX table from backed-up artifacts.

Reads the local artifact backup (phase_cuda_totals.jsonl for timing,
manifest.json global_memory_windows for memory), aggregates medians over
timing repetitions and memory passes, and emits the paper-ready table
`tab:nvidia-cc-validation` following experiment_plan_README.md section 1.7.

Usage:
    python3 build_h20_table.py [backup_root] [output_dir]
"""

import json
import statistics
import sys
from pathlib import Path


def load_phase_totals(path):
    per_rep = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("record_type") != "phase_cuda_total":
                continue
            per_rep.setdefault(record["repetition"], {}).setdefault(
                record["phase"], []
            ).append(record["cuda_time_us"] / 1000.0)
    return per_rep


def summarize(backup_root):
    rows = {}
    for run_dir in sorted(Path(backup_root).iterdir()):
        if not run_dir.is_dir() or not (run_dir / "manifest.json").exists():
            continue
        manifest = json.loads((run_dir / "manifest.json").read_text())
        if manifest.get("exit_status") != 0:
            continue
        parts = run_dir.name.split("-")
        mode, ctx = parts[3], int(parts[4][1:])
        row = rows.setdefault((mode, ctx), {
            "ttft": [], "tpot_steady": [], "tpot_first": [],
            "prefill_mem": [], "decode_mem": [],
        })
        totals_file = run_dir / "phase_cuda_totals.jsonl"
        if totals_file.exists():
            for rep_phases in load_phase_totals(totals_file).values():
                if "prefill" in rep_phases:
                    row["ttft"].append(rep_phases["prefill"][0])
                if "decode_first" in rep_phases:
                    row["tpot_first"].append(rep_phases["decode_first"][0])
                if "decode_steady" in rep_phases:
                    steady = rep_phases["decode_steady"][1:]
                    if steady:
                        row["tpot_steady"].append(sum(steady) / len(steady))
        windows = manifest.get("environment", {}).get(
            "global_memory_windows", {}
        )
        if "prefill" in windows:
            row["prefill_mem"].append(
                windows["prefill"]["peak_allocated_bytes"] / 1e9
            )
        if "decode" in windows:
            row["decode_mem"].append(
                windows["decode"]["peak_allocated_bytes"] / 1e9
            )
    return rows


def med(row, key):
    return statistics.median(row[key]) if row[key] else None


def fmt(value, digits=1):
    if value is None:
        return "--"
    if value >= 1000:
        groups = "{:,}".format(int(round(value))).split(",")
        return ("{,}".join(groups))
    return ("%." + str(digits) + "f") % value


def fmt_gb(value):
    return "--" if value is None else "%.1f" % value


def fmt_ctx(ctx):
    return {1024: "1k", 4096: "4k", 16384: "16k", 65536: "64k"}.get(
        ctx, str(ctx)
    )


def build_latex(rows, out_path):
    contexts = sorted({ctx for _, ctx in rows})
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Validation of \sysname{}-GT on real NVIDIA H20 "
        r"Confidential Computing hardware (CC mode ON, TDX CPU). "
        r"Qwen3-1.7B, FP16, batch size 1, eager attention, median of 20 "
        r"timing repetitions; memory peaks from three independent fresh "
        r"processes. TTFT is the prefill CUDA total; TPOT is the steady "
        r"decode per-token CUDA total.}"
    )
    lines.append(r"\label{tab:nvidia-cc-validation}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\begin{tabular}{@{}l rrrrrr r@{}}")
    lines.append(r"\toprule")
    lines.append(
        r" & \multicolumn{2}{c}{TTFT (ms)} & \multicolumn{2}{c}{TPOT (ms)}"
        r" & \multicolumn{2}{c}{Peak mem (GB)} & \multicolumn{1}{c}{TTFT} \\"
    )
    lines.append(
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}"
    )
    lines.append(
        r"Seq & Plain & \sysname{}-GT & Plain & \sysname{}-GT"
        r" & Plain & \sysname{}-GT & OH \\"
    )
    lines.append(r"\midrule")
    for ctx in contexts:
        plain = rows.get(("plaintext", ctx))
        lotus = rows.get(("lotus", ctx))
        if plain is None or lotus is None:
            continue
        oh = med(lotus, "ttft") / med(plain, "ttft")
        lines.append(
            "%s & %s & %s & %s & %s & %s & %s & %.2f$\\times$ \\\\" % (
                fmt_ctx(ctx),
                fmt(med(plain, "ttft")), fmt(med(lotus, "ttft")),
                fmt(med(plain, "tpot_steady")), fmt(med(lotus, "tpot_steady")),
                fmt_gb(med(plain, "prefill_mem")),
                fmt_gb(med(lotus, "prefill_mem")),
                oh,
            )
        )
    lines.append(r"\midrule")
    first, last = contexts[0], contexts[-1]
    oh_first = (
        med(rows[("lotus", first)], "ttft")
        / med(rows[("plaintext", first)], "ttft")
    )
    oh_last = (
        med(rows[("lotus", last)], "ttft")
        / med(rows[("plaintext", last)], "ttft")
    )
    tpot_oh = [
        med(rows[("lotus", ctx)], "tpot_steady")
        / med(rows[("plaintext", ctx)], "tpot_steady")
        for ctx in contexts
    ]
    lines.append(
        r"OH range & \multicolumn{6}{c}{TTFT %.2f$\times$\,$\to$"
        r"%.2f$\times$; TPOT %.2f$\times$\,--\,%.2f$\times$} & \\"
        % (oh_first, oh_last, min(tpot_oh), max(tpot_oh))
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    backup_root = sys.argv[1] if len(sys.argv) > 1 else "outputs/h20-sweep"
    output_dir = Path(
        sys.argv[2] if len(sys.argv) > 2 else backup_root
    ) / "aggregated"
    rows = summarize(backup_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "%-9s %6s | %9s %9s | %9s %9s | %8s %8s | %8s %8s"
        % ("mode", "ctx", "TTFT_p", "TTFT_l", "TPOT_p", "TPOT_l",
           "pfMem_p", "pfMem_l", "dcMem_p", "dcMem_l")
    )
    print("aggregated medians (plain / lotus per column pair):")
    print("-" * len(header))
    for (mode, ctx) in sorted(rows, key=lambda k: (k[1], k[0])):
        row = rows[(mode, ctx)]
        print(
            "%-9s %6d | %9s %9s | %9s %9s | %8s %8s | %8s %8s" % (
                mode, ctx,
                fmt(med(row, "ttft")), "",
                fmt(med(row, "tpot_steady")), "",
                fmt_gb(med(row, "prefill_mem")), "",
                fmt_gb(med(row, "decode_mem")), "",
            )
        )
    build_latex(rows, output_dir / "tab_nvidia_cc_validation.tex")
    summary = {
        "%s-c%d" % (mode, ctx): {
            key: med(row, key) for key in (
                "ttft", "tpot_steady", "tpot_first",
                "prefill_mem", "decode_mem",
            )
        }
        for (mode, ctx), row in sorted(rows.items())
    }
    (output_dir / "h20_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("\nwrote:")
    print("  ", output_dir / "tab_nvidia_cc_validation.tex")
    print("  ", output_dir / "h20_summary.json")


if __name__ == "__main__":
    main()
