"""Validate raw NVIDIA CC artifacts and emit auditable aggregates."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .artifacts import canonical_json_bytes
from .records import OperatorRecord, ValidationError
from .taxonomy import FUNCTION_SUMMARIES


PRIMARY_KEY = (
    "run_id", "repetition", "phase", "decode_step", "layer_id",
    "operator", "call_index", "rank",
)


def percentile(values: Sequence[float], quantile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return float(ordered[index])


def read_jsonl(paths: Sequence[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValidationError(
                        "%s:%d: invalid JSON: %s" % (path, line_number, exc)
                    ) from exc
    return rows


def validate_operator_rows(rows: Sequence[Mapping[str, Any]]) -> List[OperatorRecord]:
    records: List[OperatorRecord] = []
    seen = set()
    for row in rows:
        record = OperatorRecord.from_dict(row)
        key = tuple(getattr(record, name) for name in PRIMARY_KEY)
        if key in seen:
            raise ValidationError("duplicate operator primary key %r" % (key,))
        seen.add(key)
        records.append(record)
    return records


def _identity(record: OperatorRecord) -> Tuple[Any, ...]:
    return (
        record.hardware, record.mode, record.model, record.context_length,
        record.phase, record.operator,
    )


def aggregate_operators(records: Sequence[OperatorRecord]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[OperatorRecord]] = defaultdict(list)
    phase_totals: Dict[Tuple[Any, ...], float] = defaultdict(float)
    for record in records:
        groups[_identity(record)].append(record)
        if record.pass_type == "timing" and record.cuda_time_us is not None:
            phase_key = (
                record.hardware, record.mode, record.model,
                record.context_length, record.phase, record.repetition,
            )
            phase_totals[phase_key] += record.cuda_time_us

    output: List[Dict[str, Any]] = []
    for key, members in sorted(groups.items()):
        timing = [row.cuda_time_us for row in members if row.cuda_time_us is not None]
        temporary = [
            row.temporary_peak_bytes for row in members
            if row.temporary_peak_bytes is not None
        ]
        net = [row.net_allocated_bytes for row in members if row.net_allocated_bytes is not None]
        resident = [
            row.resident_delta_bytes for row in members
            if row.resident_delta_bytes is not None
        ]
        run_totals: Dict[Tuple[str, int], float] = defaultdict(float)
        for row in members:
            if row.cuda_time_us is not None:
                run_totals[(row.run_id, row.repetition)] += row.cuda_time_us
        phase_denominators = [
            phase_totals[
                (row.hardware, row.mode, row.model, row.context_length,
                 row.phase, row.repetition)
            ]
            for row in members if row.cuda_time_us is not None
        ]
        median_run_total = (
            float(statistics.median(run_totals.values())) if run_totals else None
        )
        median_phase_total = (
            float(statistics.median(phase_denominators))
            if phase_denominators else None
        )
        output.append({
            "hardware": key[0], "mode": key[1], "model": key[2],
            "context_length": key[3], "phase": key[4], "operator": key[5],
            "call_count": len(timing),
            "cuda_median_us": float(statistics.median(timing)) if timing else None,
            "cuda_p95_us": percentile(timing, 0.95),
            "cuda_total_us": float(sum(timing)) if timing else None,
            "median_run_total_us": median_run_total,
            "end_to_end_share": (
                median_run_total / median_phase_total
                if median_run_total is not None and median_phase_total else None
            ),
            "temporary_peak_median_bytes": (
                float(statistics.median(temporary)) if temporary else None
            ),
            "temporary_peak_p95_bytes": percentile(temporary, 0.95),
            "net_allocated_median_bytes": (
                float(statistics.median(net)) if net else None
            ),
            "resident_delta_median_bytes": (
                float(statistics.median(resident)) if resident else None
            ),
        })
    return output


def aggregate_summaries(records: Sequence[OperatorRecord]) -> List[Dict[str, Any]]:
    timing = [row for row in records if row.cuda_time_us is not None]
    buckets: Dict[Tuple[Any, ...], Dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for row in timing:
        key = (
            row.hardware, row.mode, row.model, row.context_length, row.phase,
            row.run_id, row.repetition,
        )
        buckets[key][row.operator] += float(row.cuda_time_us)
    values: Dict[Tuple[Any, ...], List[float]] = defaultdict(list)
    for key, leaves in buckets.items():
        prefix = key[:5]
        for name, operators in FUNCTION_SUMMARIES.items():
            values[prefix + (name,)].append(sum(leaves.get(op, 0.0) for op in operators))
    return [
        {
            "hardware": key[0], "mode": key[1], "model": key[2],
            "context_length": key[3], "phase": key[4], "summary": key[5],
            "median_us": float(statistics.median(samples)),
            "p95_us": percentile(samples, 0.95), "run_count": len(samples),
        }
        for key, samples in sorted(values.items())
    ]


def aggregate_layers(records: Sequence[OperatorRecord]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[OperatorRecord]] = defaultdict(list)
    for row in records:
        groups[(
            row.hardware, row.mode, row.model, row.context_length, row.phase,
            row.operator, row.layer_id, row.pass_type,
        )].append(row)
    output = []
    for key, members in sorted(groups.items()):
        timing = [row.cuda_time_us for row in members if row.cuda_time_us is not None]
        memory = [
            row.temporary_peak_bytes for row in members
            if row.temporary_peak_bytes is not None
        ]
        output.append({
            "hardware": key[0], "mode": key[1], "model": key[2],
            "context_length": key[3], "phase": key[4], "operator": key[5],
            "layer_id": key[6], "pass_type": key[7],
            "call_count": len(members),
            "median": float(statistics.median(timing or memory)),
            "p95": percentile(timing or memory, 0.95),
            "sum": float(sum(timing or memory)),
            "unit": "us" if timing else "bytes",
        })
    return output


def aggregate_across_layers(layer_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[float]] = defaultdict(list)
    for row in layer_rows:
        key = (
            row["hardware"], row["mode"], row["model"],
            row["context_length"], row["phase"], row["operator"],
            row["pass_type"], row["unit"],
        )
        groups[key].append(float(row["median"]))
    return [
        {
            "hardware": key[0], "mode": key[1], "model": key[2],
            "context_length": key[3], "phase": key[4], "operator": key[5],
            "pass_type": key[6], "unit": key[7], "layer_count": len(values),
            "layer_sum": float(sum(values)),
            "layer_median": float(statistics.median(values)),
            "layer_p95": percentile(values, 0.95),
        }
        for key, values in sorted(groups.items())
    ]


def validate_fairness(records: Sequence[OperatorRecord]) -> None:
    groups: Dict[Tuple[Any, ...], set] = defaultdict(set)
    for row in records:
        key = (row.model, row.context_length, row.phase)
        groups[key].add((
            row.input_hash, row.model_revision, row.tokenizer_revision,
            row.dtype, row.attention_backend,
        ))
    mismatches = [key for key, values in groups.items() if len(values) > 1]
    if mismatches:
        raise ValidationError("fairness metadata mismatch for %r" % mismatches)


def closure_report(
    records: Sequence[OperatorRecord],
    phase_rows: Sequence[Mapping[str, Any]],
    threshold: float = 0.02,
) -> List[Dict[str, Any]]:
    leaves: Dict[Tuple[Any, ...], float] = defaultdict(float)
    run_metadata: Dict[str, Tuple[Any, ...]] = {}
    for row in records:
        if row.cuda_time_us is None:
            continue
        key = (row.run_id, row.repetition, row.phase, row.decode_step)
        leaves[key] += row.cuda_time_us
        run_metadata[row.run_id] = (
            row.hardware, row.mode, row.model, row.context_length,
        )
    output: List[Dict[str, Any]] = []
    for row in phase_rows:
        key = (
            row["run_id"], int(row["repetition"]), row["phase"],
            row.get("decode_step"),
        )
        total = float(row["cuda_time_us"])
        leaf_sum = leaves.get(key, 0.0)
        error = abs(total - leaf_sum) / total if total else 0.0
        metadata = run_metadata.get(row["run_id"], (None,) * 4)
        output.append({
            "run_id": row["run_id"], "repetition": row["repetition"],
            "phase": row["phase"], "decode_step": row.get("decode_step"),
            "hardware": metadata[0], "mode": metadata[1],
            "model": metadata[2], "context_length": metadata[3],
            "profiled_cuda_total_us": total, "leaf_sum_us": leaf_sum,
            "closure_error": error, "passed": error <= threshold,
        })
    return output


def comparison_rows(operator_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    index = {
        (row["hardware"], row["mode"], row["model"], row["context_length"],
         row["phase"], row["operator"]): row
        for row in operator_rows
    }
    dimensions = sorted({key[2:] for key in index})
    output = []
    for dimension in dimensions:
        def value(hw: str, mode: str, field: str) -> Optional[float]:
            row = index.get((hw, mode) + dimension)
            return row.get(field) if row else None

        h_l = value("h20_cc", "lotus", "median_run_total_us")
        h_p = value("h20_cc", "plaintext", "median_run_total_us")
        a_l = value("a40", "lotus", "median_run_total_us")
        a_p = value("a40", "plaintext", "median_run_total_us")
        h_overhead = h_l / h_p if h_l is not None and h_p else None
        a_overhead = a_l / a_p if a_l is not None and a_p else None
        h_mem = value("h20_cc", "lotus", "temporary_peak_median_bytes")
        a_mem = value("a40", "lotus", "temporary_peak_median_bytes")
        output.append({
            "model": dimension[0], "context_length": dimension[1],
            "phase": dimension[2], "operator": dimension[3],
            "h20_lotus_overhead": h_overhead,
            "a40_lotus_overhead": a_overhead,
            "simulation_fidelity_ratio": (
                h_overhead / a_overhead if h_overhead is not None and a_overhead else None
            ),
            "raw_hardware_speedup_lotus": (
                a_l / h_l if a_l is not None and h_l else None
            ),
            "operator_memory_ratio": (
                h_mem / a_mem if h_mem is not None and a_mem else None
            ),
        })
    return output


def aggregate_e2e(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["hardware"], row["mode"], row["model"], row["context_length"],
        )
        groups[key].append(row)
    output = []
    for key, members in sorted(groups.items()):
        ttft = [float(row["ttft_us"]) for row in members]
        tpot = [float(value) for row in members for value in row["tpot_us"]]
        memory_sum = [int(row["nvml_peak_sum_bytes"]) for row in members]
        memory_max = [int(row["nvml_peak_max_rank_bytes"]) for row in members]
        output.append({
            "hardware": key[0], "mode": key[1], "model": key[2],
            "context_length": key[3], "request_count": len(members),
            "ttft_median_us": float(statistics.median(ttft)),
            "ttft_p95_us": percentile(ttft, 0.95),
            "tpot_median_us": float(statistics.median(tpot)) if tpot else None,
            "tpot_p95_us": percentile(tpot, 0.95),
            "nvml_peak_sum_median_bytes": float(statistics.median(memory_sum)),
            "nvml_peak_max_rank_median_bytes": float(statistics.median(memory_max)),
        })
    return output


def aggregate_global_memory(manifests: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for manifest in manifests:
        environment = manifest.get("environment", {})
        configuration = str(manifest.get("configuration", ""))
        fields = configuration.split("-")
        hardware = fields[0] if fields else None
        mode = fields[1] if len(fields) > 1 else None
        model_load = environment.get("model_load_memory")
        if model_load:
            output.append({
                "run_id": manifest["run_id"], "hardware": hardware,
                "mode": mode, "window": "model_load", **model_load,
            })
        for window, values in environment.get("global_memory_windows", {}).items():
            output.append({
                "run_id": manifest["run_id"], "hardware": hardware,
                "mode": mode, "window": window, **values,
            })
        serving_idle = environment.get("server_idle_nvml_bytes")
        if serving_idle:
            output.append({
                "run_id": manifest["run_id"], "hardware": hardware,
                "mode": mode, "window": "vllm_idle_reservation",
                "nvml_peak_sum_bytes": sum(serving_idle.values()),
                "nvml_peak_max_rank_bytes": max(serving_idle.values()),
            })
    return output


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = list(rows[0]) if rows else []
    lines = ["\\begin{tabular}{%s}" % ("l" * len(columns))]
    if columns:
        lines.append(" & ".join(columns) + " \\\\")
        lines.append("\\hline")
        for row in rows:
            lines.append(" & ".join(str(row[col]).replace("_", "\\_") for col in columns) + " \\\\")
    lines.append("\\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operators", nargs="+", required=True)
    parser.add_argument("--phase-totals", nargs="*", default=[])
    parser.add_argument("--e2e", nargs="*", default=[])
    parser.add_argument("--manifests", nargs="*", default=[])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--closure-threshold", type=float, default=0.02)
    args = parser.parse_args(argv)

    records = validate_operator_rows(read_jsonl(args.operators))
    validate_fairness(records)
    operators = aggregate_operators(records)
    summaries = aggregate_summaries(records)
    layers = aggregate_layers(records)
    across_layers = aggregate_across_layers(layers)
    comparisons = comparison_rows(operators)
    closures = closure_report(
        records, read_jsonl(args.phase_totals), args.closure_threshold
    )
    e2e = aggregate_e2e(read_jsonl(args.e2e))
    manifests = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in args.manifests
    ]
    global_memory = aggregate_global_memory(manifests)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    products = {
        "operators": operators, "summaries": summaries,
        "layers": layers, "across_layers": across_layers,
        "comparisons": comparisons, "closure": closures, "e2e": e2e,
        "global_memory": global_memory,
    }
    (output / "aggregates.json").write_bytes(canonical_json_bytes(products) + b"\n")
    for name, rows in products.items():
        write_csv(output / (name + ".csv"), rows)
        write_latex(output / (name + ".tex"), rows)
    if closures and not all(row["passed"] for row in closures):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
