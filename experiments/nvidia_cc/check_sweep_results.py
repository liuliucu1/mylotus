"""Print a summary table from completed H20 sweep run directories.

Usage (on the H20 server):
    python3 check_sweep_results.py /root/artifacts/h20-sweep

Reads phase_cuda_totals.jsonl (timing runs) and manifest.json
(global_memory_windows of memory runs), groups by (mode, context),
and reports TTFT / first-decode / steady-decode TPOT / peak memory.
"""

import json
import statistics
import sys
from pathlib import Path


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def collect(root):
    rows = {}
    for run_dir in sorted(Path(root).iterdir()):
        if not run_dir.is_dir():
            continue
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("exit_status") != 0:
            continue
        name = run_dir.name
        # h20cc-qwen3-1.7b-<mode>-c<ctx>-<pass>-<idx>
        parts = name.split("-")
        mode = parts[3]
        ctx = int(parts[4][1:])
        key = (mode, ctx)
        row = rows.setdefault(key, {
            "prefill_ms": [], "decode_first_ms": [], "decode_steady_ms": [],
            "prefill_mem_gb": [], "decode_mem_gb": [],
        })

        totals_path = run_dir / "phase_cuda_totals.jsonl"
        if totals_path.exists():
            per_rep = {}
            for record in load_jsonl(totals_path):
                if record.get("record_type") != "phase_cuda_total":
                    continue
                rep = record["repetition"]
                per_rep.setdefault(record["phase"], []).append(
                    record["cuda_time_us"] / 1000.0
                )
            for phase, values in per_rep.items():
                if phase == "prefill":
                    row["prefill_ms"].append(values[0])
                elif phase == "decode_first":
                    row["decode_first_ms"].append(values[0])
                elif phase == "decode_steady":
                    steady = values[1:] if len(values) > 1 else values
                    row["decode_steady_ms"].append(
                        sum(steady) / len(steady)
                    )

        windows = manifest.get("environment", {}).get("global_memory_windows")
        if windows:
            if "prefill" in windows:
                row["prefill_mem_gb"].append(
                    windows["prefill"]["peak_allocated_bytes"] / 1e9
                )
            if "decode" in windows:
                row["decode_mem_gb"].append(
                    windows["decode"]["peak_allocated_bytes"] / 1e9
                )
    return rows


def fmt(values):
    if not values:
        return "-"
    return "%.1f" % statistics.median(values)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/root/artifacts/h20-sweep"
    rows = collect(root)
    header = (
        "%-9s %6s | %10s %10s %10s | %10s %10s"
        % ("mode", "ctx", "TTFT(ms)", "dec1(ms)", "TPOT(ms)",
           "prefMem(GB)", "decMem(GB)")
    )
    print(header)
    print("-" * len(header))
    for (mode, ctx) in sorted(rows, key=lambda k: (k[1], k[0])):
        row = rows[(mode, ctx)]
        print(
            "%-9s %6d | %10s %10s %10s | %10s %10s"
            % (
                mode, ctx,
                fmt(row["prefill_ms"]), fmt(row["decode_first_ms"]),
                fmt(row["decode_steady_ms"]),
                fmt(row["prefill_mem_gb"]), fmt(row["decode_mem_gb"]),
            )
        )
    done = len(rows)
    print("\ncompleted (mode,ctx) pairs: %d / 8" % done)


if __name__ == "__main__":
    main()
