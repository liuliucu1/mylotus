"""Run the TEE<->GPU communication decomposition benchmark.

Measures handling overhead (serialization, loopback socket transport,
deserialization, optional device copies) for the LOTUS V4 transfer plan and
models pure link time from a declared bandwidth.  The link term is an
estimate whenever the TEE host and plaintext host are not co-located; the
bandwidth source is recorded in every artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .artifacts import append_jsonl, canonical_json_bytes, write_manifest
from .comm_bench import (
    bench_loopback,
    build_transfer_plan,
    estimate_link_us,
    summarize_loopback,
)
from .environment import collect_preflight, require_preflight, write_report
from .records import RunManifest, utc_now_iso


DTYPES = {"fp16": "float16", "bf16": "bfloat16"}


def _git_state(repo: Path) -> tuple:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True,
        text=True, check=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(repo),
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    )
    return revision, dirty


def _parse_contexts(value: str) -> List[int]:
    contexts = [int(item.strip()) for item in value.split(",") if item.strip()]
    if any(context <= 0 for context in contexts):
        raise argparse.ArgumentTypeError("contexts must be positive")
    return contexts


def _plan_parameters(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "model_name": args.model_name,
        "hidden_size": args.hidden_size,
        "num_hidden_layers": args.num_hidden_layers,
        "vocab_size": args.vocab_size,
        "dtype": DTYPES[args.dtype],
        "logits_to_keep": args.logits_to_keep,
        "contexts": args.contexts,
        "decode_offset": args.decode_offset,
        "tp_size": args.tp_size,
    }


def _input_hash(parameters: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(parameters)).hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("h20_cc", "a40"), required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--num-hidden-layers", type=int, required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--contexts", type=_parse_contexts, required=True)
    parser.add_argument(
        "--decode-offset", type=int, default=32,
        help="decode kv length = context + offset (tokens already generated)",
    )
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp16")
    parser.add_argument("--tp-size", type=int, default=1, help="ranks for the analytical ring count")
    parser.add_argument("--logits-to-keep", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--device", default="cpu",
        help="tensor device; use cuda:0 to include D2H/H2D copies",
    )
    parser.add_argument(
        "--link-bandwidth-gbps", type=float, required=True,
        help="declared TEE<->plaintext link bandwidth used for the model term",
    )
    parser.add_argument(
        "--bandwidth-source", required=True,
        help="where the bandwidth value comes from (measured run id, spec...)",
    )
    parser.add_argument("--link-rtt-us", type=float, default=0.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--hostname-alias", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser


def run(args: argparse.Namespace) -> int:
    repo = Path(__file__).resolve().parents[2]
    code_revision, code_dirty = _git_state(repo)
    if code_dirty and not args.allow_dirty:
        raise RuntimeError("Git work tree is dirty; formal run rejected")

    output = Path(args.output_dir) / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    raw_path = output / "comm_records.jsonl"
    preflight_path = output / "preflight.json"
    summary_path = output / "comm_summary.json"
    manifest_path = output / "manifest.json"

    parameters = _plan_parameters(args)
    input_hash = _input_hash(parameters)
    manifest = RunManifest(
        run_id=args.run_id,
        configuration="%s-comm" % args.profile,
        command=list(sys.argv),
        hostname_alias=args.hostname_alias,
        start_timestamp_utc=utc_now_iso(),
        code_git_commit=code_revision,
        code_git_dirty=code_dirty,
        input_hash=input_hash,
        model_hash="0" * 64,
        environment={"parameters": parameters},
    )
    write_manifest(manifest_path, manifest)

    exit_status = 1
    deviations: List[str] = []
    try:
        report = collect_preflight(args.profile)
        write_report(str(preflight_path), report)
        manifest.environment["preflight"] = report.to_dict()
        require_preflight(report)

        torch_module = None
        if args.device != "cpu":
            import torch as torch_module
            if not torch_module.cuda.is_available():
                raise RuntimeError("CUDA requested but not available")
            torch_module.cuda.set_device(args.device)

        phases: List[Dict[str, Any]] = []
        for context in args.contexts:
            for phase, seq_len, kv_len in (
                ("prefill", context, context),
                ("decode", 1, context + args.decode_offset),
            ):
                plan = build_transfer_plan(
                    phase=phase,
                    seq_len=seq_len,
                    kv_len=kv_len,
                    hidden_size=args.hidden_size,
                    num_hidden_layers=args.num_hidden_layers,
                    vocab_size=args.vocab_size,
                    dtype=DTYPES[args.dtype],
                    logits_to_keep=args.logits_to_keep,
                )
                samples, wire_stats = bench_loopback(
                    plan, repeats=args.repeats, device=args.device,
                    torch_module=torch_module,
                )
                for sample in samples:
                    append_jsonl(
                        raw_path,
                        {
                            "record_type": "comm_transfer",
                            "metric_scope": "comm_handling",
                            "run_id": args.run_id,
                            "hardware": args.profile,
                            "phase": phase,
                            "context_length": context,
                            "transfer": sample.name,
                            "direction": sample.direction,
                            "payload_bytes": sample.payload_bytes,
                            "repetition": sample.repetition,
                            "serialize_us": sample.serialize_us,
                            "socket_send_us": sample.socket_send_us,
                            "deserialize_us": sample.deserialize_us,
                            "host_to_device_us": sample.host_to_device_us,
                            "device": args.device,
                            "timestamp_utc": utc_now_iso(),
                        },
                    )
                link = estimate_link_us(
                    plan, args.link_bandwidth_gbps, args.link_rtt_us
                )
                medians = summarize_loopback(samples)
                handling_us = sum(
                    row["handling_median_us"] + row["host_to_device_median_us"]
                    for row in medians.values()
                )
                phases.append({
                    "phase": phase,
                    "context_length": context,
                    "seq_len": plan.seq_len,
                    "kv_len": plan.kv_len,
                    "plan": plan.to_dict(),
                    "paper_payload": plan.paper_payload(args.tp_size),
                    "wire_stats_per_repeat": {
                        key: value // args.repeats
                        for key, value in wire_stats.items()
                    },
                    "transfers": medians,
                    "handling_total_us": handling_us,
                    "link_model": {
                        **link,
                        "bandwidth_gbps": args.link_bandwidth_gbps,
                        "bandwidth_source": args.bandwidth_source,
                        "rtt_us": args.link_rtt_us,
                        "note": (
                            "Link term is bytes/bandwidth + RTT per RPC call; "
                            "it is a model estimate unless bandwidth was "
                            "measured on the deployed link."
                        ),
                    },
                    "comm_total_us": handling_us + link["link_total_us"],
                })

        summary = {
            "run_id": args.run_id,
            "hardware": args.profile,
            "device": args.device,
            "repeats": args.repeats,
            "parameters": parameters,
            "composition_note": (
                "Handling overhead is measured; link time is modeled from a "
                "declared bandwidth. Composition with TEE-side and GPU-side "
                "compute assumes serial execution without overlap."
            ),
            "phases": phases,
        }
        summary_path.write_bytes(canonical_json_bytes(summary) + b"\n")
        manifest.environment["comm_summary_path"] = str(summary_path)
        exit_status = 0
    except BaseException as exc:
        deviations.append("%s: %s" % (type(exc).__name__, exc))
        exit_status = 2
    finally:
        manifest.end_timestamp_utc = utc_now_iso()
        manifest.exit_status = exit_status
        manifest.deviations = deviations
        write_manifest(manifest_path, manifest, complete=True)
    return exit_status


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    try:
        return run(args)
    except Exception as exc:
        print("comm bench failed: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
