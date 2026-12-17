"""Measure streamed TTFT/TPOT and request-window NVML memory."""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .artifacts import append_jsonl
from .e2e import (
    E2ERecord,
    NvmlPeakSampler,
    parse_sse_data,
    query_nvml_memory,
    streamed_token_times,
    timing_from_arrivals,
)
from .inputs import load_fixture
from .records import RunManifest, utc_now_iso
from .runner import classify_failure, finalize_manifest


def git_state() -> Tuple[str, bool]:
    repo = Path(__file__).resolve().parents[2]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True,
        text=True, check=True,
    ).stdout.strip()
    dirty = bool(subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(repo), capture_output=True,
        text=True, check=True,
    ).stdout.strip())
    return revision, dirty


def load_passed_preflight(path: str, profile: str) -> Dict[str, Any]:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("profile") != profile or report.get("passed") is not True:
        raise RuntimeError("a passed matching preflight report is required")
    return report


def request_payload(args: argparse.Namespace, token_ids: Sequence[int]) -> bytes:
    return json.dumps(
        {
            "model": args.served_model,
            "prompt": list(token_ids),
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "logprobs": 0,
            "stream": True,
            "ignore_eos": True,
        },
        separators=(",", ":"),
    ).encode("utf-8")


def one_request(
    args: argparse.Namespace,
    token_ids: Sequence[int],
    opener: Any = urllib.request.urlopen,
    clock_ns: Any = time.perf_counter_ns,
) -> Dict[str, Any]:
    request = urllib.request.Request(
        args.endpoint.rstrip("/") + "/v1/completions",
        data=request_payload(args, token_ids),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    sampler = NvmlPeakSampler(interval_seconds=args.nvml_interval_ms / 1000.0)
    start_ns = clock_ns()
    with sampler:
        with opener(request, timeout=args.timeout_seconds) as response:
            arrivals = streamed_token_times(
                parse_sse_data(response), start_ns, clock_ns=clock_ns
            )
    end_ns = clock_ns()
    result = timing_from_arrivals(start_ns, end_ns, arrivals)
    result["nvml_peak_per_gpu_bytes"] = dict(sampler.peaks)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("h20_cc", "a40"), required=True)
    parser.add_argument("--mode", choices=("plaintext", "lotus"), required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--input-fixture", required=True)
    parser.add_argument("--preflight-report", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--hostname-alias", required=True)
    parser.add_argument("--model-hash", required=True)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--pp-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--warmup-requests", type=int, default=5)
    parser.add_argument("--measured-requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--nvml-interval-ms", type=float, default=10.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_tokens <= 0 or args.measured_requests <= 0:
        raise SystemExit("token and request counts must be positive")
    if args.tp_size <= 0 or args.pp_size <= 0:
        raise SystemExit("TP and PP sizes must be positive")
    fixture, input_hash = load_fixture(args.input_fixture)
    if fixture.model != args.model_name:
        raise RuntimeError("fixture model does not match --model-name")
    preflight = load_passed_preflight(args.preflight_report, args.profile)
    environment = preflight["environment"]
    if environment.get("expected_gpu_count") != args.tp_size * args.pp_size:
        raise RuntimeError("preflight GPU count does not match TP x PP")
    code_revision, code_dirty = git_state()
    manifest = RunManifest(
        run_id=args.run_id,
        configuration="%s-%s-vllm-e2e" % (args.profile, args.mode),
        command=list(sys.argv),
        hostname_alias=args.hostname_alias,
        start_timestamp_utc=utc_now_iso(),
        code_git_commit=code_revision,
        code_git_dirty=code_dirty,
        input_hash=input_hash,
        model_hash=args.model_hash,
        environment={
            "startup_preflight": preflight,
            "server_idle_nvml_bytes": query_nvml_memory(),
            "serving_config": {
                "tp_size": args.tp_size,
                "pp_size": args.pp_size,
                "max_model_len": args.max_model_len,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "enforce_eager": args.enforce_eager,
            },
        },
    )
    exit_status = 1
    deviations: List[str] = []
    try:
        if code_dirty and not args.allow_dirty:
            raise RuntimeError("Git work tree is dirty; formal run rejected")
        for _ in range(args.warmup_requests):
            one_request(args, fixture.token_ids)
        for request_index in range(args.measured_requests):
            result = one_request(args, fixture.token_ids)
            peaks = result.pop("nvml_peak_per_gpu_bytes")
            expected_uuids = {
                gpu["gpu_uuid"] for gpu in environment.get("gpus", [])
            }
            if set(peaks) != expected_uuids:
                raise RuntimeError("NVML samples do not cover every preflight GPU")
            record = E2ERecord(
                run_id=args.run_id,
                hardware=args.profile,
                cc_state=str(environment["cc_state"]),
                mode=args.mode,
                backend="vllm_openai_streaming",
                model=args.model_name,
                model_revision=args.model_revision,
                dtype=args.dtype,
                context_length=fixture.context_length,
                input_hash=input_hash,
                request_index=request_index,
                nvml_peak_per_gpu_bytes=peaks,
                nvml_peak_sum_bytes=sum(peaks.values()),
                nvml_peak_max_rank_bytes=max(peaks.values()) if peaks else 0,
                **result,
            )
            append_jsonl(args.output_jsonl, record.to_dict())
        exit_status = 0
    except BaseException as exc:
        deviations.append(classify_failure(exc))
        exit_status = 2
    finally:
        finalize_manifest(
            manifest, args.manifest,
            [args.output_jsonl, args.preflight_report], exit_status,
            deviations=deviations,
        )
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
