"""Compose the split-deployment end-to-end estimate from measured parts.

Inputs are three independent artifacts:

* TEE-side compute: ``aggregates.json`` from an ``h20_cc`` / ``lotus``
  operator bench run (summaries ``init_request`` + ``finalize``).
* GPU-side compute: ``aggregates.json`` from an ``a40`` / ``lotus`` operator
  bench run (summaries ``attention_total`` + ``mlp_total``).  The TEE-side
  summaries in that file are deliberately ignored.
* Communication: ``comm_summary.json`` from ``run_comm_bench``.

The output is an analytical composition under serial, no-overlap execution.
It is intentionally not labeled as a measured end-to-end latency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .aggregate import write_csv, write_latex
from .artifacts import canonical_json_bytes


COMPOSITION_LABEL = "analytical_serial_no_overlap"

TEE_SUMMARIES = ("init_request", "finalize")
GPU_SUMMARIES = ("attention_total", "mlp_total")

# Operator-bench phase -> comm-bench phase. decode_first is skipped because
# the comm plan models steady decode (kv_len = context + offset).
PHASE_MAPPING = (
    ("prefill", "prefill"),
    ("decode_steady", "decode"),
)


def _load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _summary_index(
    aggregates: Mapping[str, Any], hardware: str
) -> Dict[Tuple[str, str, int, str], float]:
    """Map (model, phase, context_length, summary) -> median_us."""
    index: Dict[Tuple[str, str, int, str], float] = {}
    for row in aggregates.get("summaries", []):
        if row.get("hardware") != hardware or row.get("mode") != "lotus":
            continue
        key = (
            row["model"],
            row["phase"],
            int(row["context_length"]),
            row["summary"],
        )
        if key in index:
            raise ValueError("duplicate summary row for %r" % (key,))
        index[key] = float(row["median_us"])
    return index


def _summarized_total(
    index: Mapping[Tuple[str, str, int, str], float],
    model: str,
    phase: str,
    context_length: int,
    names: Sequence[str],
) -> Optional[float]:
    values: List[float] = []
    for name in names:
        value = index.get((model, phase, context_length, name))
        if value is None:
            return None
        values.append(value)
    return sum(values)


def compose_split_rows(
    tee_aggregates: Mapping[str, Any],
    gpu_aggregates: Mapping[str, Any],
    comm_summary: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    tee_index = _summary_index(tee_aggregates, "h20_cc")
    gpu_index = _summary_index(gpu_aggregates, "a40")
    if not tee_index:
        raise ValueError("no h20_cc lotus summary rows found")
    if not gpu_index:
        raise ValueError("no a40 lotus summary rows found")
    models = {key[0] for key in tee_index} | {key[0] for key in gpu_index}
    if len(models) > 1:
        raise ValueError("model mismatch across component runs: %r" % models)
    model = models.pop()

    rows: List[Dict[str, Any]] = []
    for comm_phase in comm_summary.get("phases", []):
        context = int(comm_phase["context_length"])
        for operator_phase, comm_phase_name in PHASE_MAPPING:
            if comm_phase["phase"] != comm_phase_name:
                continue
            tee_us = _summarized_total(
                tee_index, model, operator_phase, context, TEE_SUMMARIES
            )
            gpu_us = _summarized_total(
                gpu_index, model, operator_phase, context, GPU_SUMMARIES
            )
            if tee_us is None or gpu_us is None:
                continue
            link_model = comm_phase["link_model"]
            comm_total = float(comm_phase["comm_total_us"])
            rows.append({
                "model": model,
                "context_length": context,
                "phase": operator_phase,
                "tee_side_us": tee_us,
                "tee_hardware": "h20_cc",
                "gpu_side_us": gpu_us,
                "gpu_hardware": "a40",
                "comm_handling_us": float(comm_phase["handling_total_us"]),
                "comm_link_us": float(link_model["link_total_us"]),
                "comm_total_us": comm_total,
                "link_bandwidth_gbps": link_model["bandwidth_gbps"],
                "bandwidth_source": link_model["bandwidth_source"],
                "composed_total_us": tee_us + gpu_us + comm_total,
                "composition": COMPOSITION_LABEL,
            })
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tee-aggregates", required=True,
        help="aggregates.json from the h20_cc lotus operator bench",
    )
    parser.add_argument(
        "--gpu-aggregates", required=True,
        help="aggregates.json from the a40 lotus operator bench",
    )
    parser.add_argument(
        "--comm-summary", required=True,
        help="comm_summary.json from run_comm_bench",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    rows = compose_split_rows(
        _load_json(args.tee_aggregates),
        _load_json(args.gpu_aggregates),
        _load_json(args.comm_summary),
    )
    if not rows:
        print("no composable (model, phase, context) rows found", file=sys.stderr)
        return 2
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "composition": COMPOSITION_LABEL,
        "assumptions": [
            "serial execution of TEE compute, communication, and GPU compute",
            "no overlap between transfers and compute",
            "link time modeled from the declared bandwidth in comm_summary",
        ],
        "rows": rows,
    }
    output.with_suffix(".json").write_bytes(canonical_json_bytes(payload) + b"\n")
    write_csv(output.with_suffix(".csv"), rows)
    write_latex(output.with_suffix(".tex"), rows)
    print("wrote %s (%d rows)" % (output.with_suffix(".json"), len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
