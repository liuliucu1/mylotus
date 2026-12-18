"""Run direct/eager plaintext or LOTUS Qwen3 operator measurements."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .artifacts import append_jsonl, write_manifest
from .collectors import CudaEventCollector, CudaMemoryCollector
from .environment import collect_preflight, require_preflight, write_report
from .inputs import load_fixture
from .records import RunManifest, utc_now_iso
from .runner import (
    classify_failure,
    configure_determinism,
    finalize_manifest,
    samples_to_records,
    write_operator_records,
)


DTYPES = {"fp16": "float16", "bf16": "bfloat16"}


def _sha256(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise argparse.ArgumentTypeError("expected 64 lowercase hexadecimal characters")
    return value


def _nvml_process_bytes() -> Optional[int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) == 2 and fields[0] == str(os.getpid()):
            try:
                return int(float(fields[1])) * 1024 * 1024
            except ValueError:
                return None
    return None


def _git_state(repo: Path) -> Tuple[str, bool]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True,
        text=True, check=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo), capture_output=True, text=True, check=True,
        ).stdout.strip()
    )
    return revision, dirty


def _remove_controller_flags(argv: Sequence[str]) -> List[str]:
    result: List[str] = []
    skip_value = False
    for value in argv:
        if skip_value:
            skip_value = False
            continue
        if value == "--worker":
            continue
        if value in {"--pass-type", "--run-index"}:
            skip_value = True
            continue
        result.append(value)
    return result


def run_controller(args: argparse.Namespace, original_argv: Sequence[str]) -> int:
    base = [sys.executable, "-m", "experiments.nvidia_cc.run_operator_bench"]
    base.extend(_remove_controller_flags(original_argv))
    commands = [base + ["--worker", "--pass-type", "timing", "--run-index", "0"]]
    commands.extend(
        base + [
            "--worker", "--pass-type", "memory", "--run-index", str(index)
        ]
        for index in range(args.memory_repetitions)
    )
    for command in commands:
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            return int(result.returncode)
    return 0


def _load_model(args: argparse.Namespace, torch: Any) -> Any:
    repo = Path(__file__).resolve().parents[2]
    lotus_root = repo / "Lotus_pub"
    if str(lotus_root) not in sys.path:
        sys.path.insert(0, str(lotus_root))
    from lotus.qwen3.modeling_qwen3 import (
        Qwen3ForCausalLM,
        SecureQwen3ForCausalLMV3,
    )

    dtype = getattr(torch, DTYPES[args.dtype])
    model = Qwen3ForCausalLM.from_pretrained(
        args.model_path,
        revision=args.model_revision,
        local_files_only=args.local_files_only,
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to("cuda:0").eval()
    if args.mode == "plaintext":
        return model
    return SecureQwen3ForCausalLMV3.from_qwen3(
        model,
        tee_device="cuda:0",
        layer_devices=["cuda:0"],
        perm_seed=args.permutation_seed,
        beta_dist=args.beta_dist, beta_injection=args.beta_injection,
        use_v4=True,
    ).eval()


def _new_cache(model: Any, mode: str) -> Any:
    from transformers.cache_utils import DynamicCache

    if mode == "lotus":
        model.tee.reset_kv_cache()
        return DynamicCache()
    try:
        return DynamicCache(config=model.config)
    except TypeError:
        return DynamicCache()


def _forward(
    model: Any,
    mode: str,
    input_ids: Any,
    cache: Any,
    seed: int,
) -> Any:
    import torch

    # Inference-only: without no_grad the autograd graph of every decode
    # step stays alive, inflating allocator peaks by tens of GB.
    with torch.no_grad():
        if mode == "lotus":
            return model(
                input_ids,
                past_key_values=cache,
                logits_to_keep=1,
                sigma=1.0,
                qk_scale_range=2.0,
                init_rng_seed=seed,
            )
        return model(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits


def _prefill_forward(
    model: Any,
    mode: str,
    input_ids: Any,
    cache: Any,
    seed: int,
    prefill_chunk: int,
) -> Any:
    """Run the prefill, chunking long prompts so eager-attention peak
    memory stays bounded (a full 4k+ attention matrix exceeds 96GB)."""
    import torch

    if prefill_chunk <= 0 or input_ids.shape[1] <= prefill_chunk:
        return _forward(model, mode, input_ids, cache, seed)
    logits = None
    with torch.no_grad():
        for begin in range(0, input_ids.shape[1], prefill_chunk):
            logits = _forward(
                model, mode, input_ids[:, begin:begin + prefill_chunk],
                cache, seed,
            )
    return logits


def _one_request(
    model: Any,
    mode: str,
    prompt: Any,
    decode_steps: int,
    seed: int,
    profiler: Any = None,
    common: Optional[Dict[str, Any]] = None,
    pass_type: Optional[str] = None,
    raw_path: Optional[str] = None,
    phase_totals_path: Optional[str] = None,
    repetition: int = 0,
    prefill_chunk: int = 0,
) -> None:
    import torch

    cache = _new_cache(model, mode)
    model.set_operator_profiler(profiler)
    token_ids = prompt
    for step in range(decode_steps + 1):
        phase = "prefill" if step == 0 else (
            "decode_first" if step == 1 else "decode_steady"
        )
        decode_step = None if step == 0 else step - 1
        before = len(profiler.samples) if pass_type == "memory" else 0
        phase_start = None
        phase_end = None
        if pass_type == "timing":
            stream = torch.cuda.current_stream(0)
            phase_start = torch.cuda.Event(enable_timing=True)
            phase_end = torch.cuda.Event(enable_timing=True)
            phase_start.record(stream)
        if step == 0:
            logits = _prefill_forward(
                model, mode, token_ids, cache, seed + step, prefill_chunk
            )
        else:
            logits = _forward(model, mode, token_ids, cache, seed + step)
        with (profiler.measure("token_select", -1) if profiler is not None else _null_measure()):
            token_ids = logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
        if phase_end is not None:
            phase_end.record(torch.cuda.current_stream(0))
        if profiler is None:
            continue
        if pass_type == "timing":
            samples = profiler.flush()
            append_jsonl(
                phase_totals_path or "",
                {
                    "record_type": "phase_cuda_total",
                    "metric_scope": "gpu_phase",
                    "run_id": (common or {})["run_id"],
                    "phase": phase,
                    "decode_step": decode_step,
                    "repetition": repetition,
                    "cuda_time_us": float(
                        phase_start.elapsed_time(phase_end)
                    ) * 1000.0,
                    "timestamp_utc": utc_now_iso(),
                },
            )
        else:
            samples = profiler.samples[before:]
        records = samples_to_records(
            samples, common or {}, pass_type or "", phase, decode_step
        )
        write_operator_records(raw_path or "", records)
    model.set_operator_profiler(None)


def _global_memory_windows(
    model: Any,
    mode: str,
    prompt: Any,
    decode_steps: int,
    seed: int,
    prefill_chunk: int = 0,
) -> Dict[str, Dict[str, object]]:
    """Measure request-wide allocator peaks without per-operator resets."""
    import torch

    model.set_operator_profiler(None)
    cache = _new_cache(model, mode)
    windows: Dict[str, Dict[str, object]] = {}

    def measure(name: str, token_ids: Any, chunked: bool = False) -> Any:
        torch.cuda.synchronize(0)
        before_allocated = int(torch.cuda.memory_allocated(0))
        before_reserved = int(torch.cuda.memory_reserved(0))
        nvml_before = _nvml_process_bytes()
        torch.cuda.reset_peak_memory_stats(0)
        if chunked:
            logits = _prefill_forward(
                model, mode, token_ids, cache, seed, prefill_chunk
            )
        else:
            logits = _forward(model, mode, token_ids, cache, seed)
        next_token = logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
        torch.cuda.synchronize(0)
        after_allocated = int(torch.cuda.memory_allocated(0))
        after_reserved = int(torch.cuda.memory_reserved(0))
        windows[name] = {
            "allocated_before_bytes": before_allocated,
            "allocated_after_bytes": after_allocated,
            "reserved_before_bytes": before_reserved,
            "reserved_after_bytes": after_reserved,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
            "nvml_process_before_bytes": nvml_before,
            "nvml_process_after_bytes": _nvml_process_bytes(),
        }
        return next_token

    token_ids = measure("prefill", prompt, chunked=True)
    if decode_steps:
        torch.cuda.synchronize(0)
        before_allocated = int(torch.cuda.memory_allocated(0))
        before_reserved = int(torch.cuda.memory_reserved(0))
        nvml_before = _nvml_process_bytes()
        torch.cuda.reset_peak_memory_stats(0)
        for _ in range(decode_steps):
            logits = _forward(model, mode, token_ids, cache, seed)
            token_ids = logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
        torch.cuda.synchronize(0)
        windows["decode"] = {
            "allocated_before_bytes": before_allocated,
            "allocated_after_bytes": int(torch.cuda.memory_allocated(0)),
            "reserved_before_bytes": before_reserved,
            "reserved_after_bytes": int(torch.cuda.memory_reserved(0)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
            "nvml_process_before_bytes": nvml_before,
            "nvml_process_after_bytes": _nvml_process_bytes(),
        }
    del cache, token_ids
    torch.cuda.synchronize(0)
    return windows


class _null_measure:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        return False


def _common_record_fields(
    args: argparse.Namespace,
    report: Any,
    fixture_hash: str,
    code_revision: str,
    code_dirty: bool,
    run_id: str,
) -> Dict[str, Any]:
    env = report.environment
    return {
        "backend": "direct_eager",
        "mode": args.mode,
        "hardware": args.profile,
        "gpu_name": env["gpu_name"],
        "gpu_uuid": env["gpu_uuid"],
        "cc_state": env["cc_state"],
        "cc_ready_state": env["cc_ready_state"],
        "tdx_state": (
            "on" if args.profile == "h20_cc" else "not_applicable"
        ),
        "model": args.model_name,
        "model_revision": args.model_revision,
        "tokenizer_revision": args.tokenizer_revision,
        "dtype": args.dtype,
        "batch_size": 1,
        "context_length": args.context_length,
        "run_id": run_id,
        "repetition": 0,
        "rank": 0,
        "num_gpus": 1,
        "tp_size": 1,
        "pp_size": 1,
        "attention_backend": "eager",
        "input_hash": fixture_hash,
        "model_hash": args.model_hash,
        "code_git_commit": code_revision,
        "paper_git_commit": args.paper_git_commit,
        "git_dirty": code_dirty,
        "driver_version": str(env["driver_version"]),
        "cuda_version": str(env["torch_cuda_version"]),
        "torch_version": str(env["torch_version"]),
        "transformers_version": str(env["transformers_version"]),
        "vllm_version": env["vllm_version"],
        "power_limit_w": float(env["power_limit_w"]),
        "sm_clock_mhz": int(env["sm_clock_mhz"]),
        "memory_clock_mhz": int(env["memory_clock_mhz"]),
    }


def run_worker(args: argparse.Namespace) -> int:
    fixture, fixture_hash = load_fixture(args.input_fixture)
    if fixture.context_length != args.context_length:
        raise ValueError("fixture context length does not match --context-length")
    if fixture.model != args.model_name:
        raise ValueError("fixture model does not match --model-name")
    if fixture.tokenizer_revision != args.tokenizer_revision:
        raise ValueError("fixture tokenizer revision mismatch")

    repo = Path(__file__).resolve().parents[2]
    code_revision, code_dirty = _git_state(repo)
    run_id = "%s-%s-%02d" % (args.run_id, args.pass_type, args.run_index)
    output = Path(args.output_dir) / run_id
    output.mkdir(parents=True, exist_ok=False)
    raw_path = output / "operators.jsonl"
    error_path = output / "errors.jsonl"
    phase_totals_path = output / "phase_cuda_totals.jsonl"
    preflight_path = output / "preflight.json"
    manifest_path = output / "manifest.json"
    manifest = RunManifest(
        run_id=run_id,
        configuration="%s-%s-%s" % (args.profile, args.mode, args.pass_type),
        command=list(sys.argv),
        hostname_alias=args.hostname_alias,
        start_timestamp_utc=utc_now_iso(),
        code_git_commit=code_revision,
        code_git_dirty=code_dirty,
        input_hash=fixture_hash,
        model_hash=args.model_hash,
        environment={},
    )
    write_manifest(manifest_path, manifest)
    artifact_paths = [
        str(raw_path), str(phase_totals_path), str(error_path),
        str(preflight_path),
    ]
    deviations: List[str] = []
    exit_status = 1
    try:
        report = collect_preflight(args.profile)
        write_report(str(preflight_path), report)
        manifest.environment["preflight"] = report.to_dict()
        require_preflight(report)
        if code_dirty and not args.allow_dirty:
            raise RuntimeError("Git work tree is dirty; formal run rejected")

        import torch

        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        )
        configure_determinism(args.seed, torch)
        torch.cuda.set_device(0)
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        allocated_before_load = int(torch.cuda.memory_allocated(0))
        nvml_before_load = _nvml_process_bytes()
        model = _load_model(args, torch)
        if args.mode == "lotus":
            manifest.environment.update(beta_dist=args.beta_dist, beta_injection=args.beta_injection)
        if int(model.config.vocab_size) != fixture.vocab_size:
            raise RuntimeError(
                "fixture vocabulary does not match loaded model configuration"
            )
        torch.cuda.synchronize(0)
        manifest.environment["model_load_memory"] = {
            "allocated_before_bytes": allocated_before_load,
            "allocated_after_bytes": int(torch.cuda.memory_allocated(0)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
            "nvml_process_before_bytes": nvml_before_load,
            "nvml_process_after_bytes": _nvml_process_bytes(),
        }
        prompt = torch.tensor(
            [fixture.token_ids], dtype=torch.long, device="cuda:0"
        )
        for _ in range(args.warmup_requests):
            _one_request(
                model, args.mode, prompt, args.decode_steps, args.seed,
                prefill_chunk=args.prefill_chunk,
            )

        if args.pass_type == "memory":
            manifest.environment["global_memory_windows"] = _global_memory_windows(
                model, args.mode, prompt, args.decode_steps, args.seed,
                args.prefill_chunk,
            )

        if args.mode == "lotus":
            model.tee.reset_kv_cache()

        common = _common_record_fields(
            args, report, fixture_hash, code_revision, code_dirty, run_id
        )
        profiler = (
            CudaEventCollector(device=0, torch_module=torch)
            if args.pass_type == "timing"
            else CudaMemoryCollector(device=0, torch_module=torch)
        )
        repetitions = args.timing_repetitions if args.pass_type == "timing" else 1
        for repetition in range(repetitions):
            common["repetition"] = repetition
            _one_request(
                model, args.mode, prompt, args.decode_steps,
                args.seed + repetition, profiler, common, args.pass_type,
                str(raw_path), str(phase_totals_path), repetition,
                args.prefill_chunk,
            )
        if args.pass_type == "memory" and profiler.samples:
            manifest.environment["profiled_request_memory"] = {
                "peak_allocated_bytes": max(
                    sample.peak_allocated_bytes for sample in profiler.samples
                ),
                "peak_reserved_bytes": max(
                    sample.peak_reserved_bytes for sample in profiler.samples
                ),
            }
        exit_status = 0
    except BaseException as exc:
        deviation = classify_failure(exc)
        deviations.append(deviation)
        append_jsonl(
            error_path,
            {
                "record_type": "run_error",
                "run_id": run_id,
                "pass_type": args.pass_type,
                "timestamp_utc": utc_now_iso(),
                "error": deviation,
            },
        )
        exit_status = 3 if deviation.startswith("oom:") else 2
    finally:
        finalize_manifest(
            manifest, str(manifest_path), artifact_paths, exit_status,
            deviations=deviations, closure_passed=None,
        )
    return exit_status


def build_parser() -> argparse.ArgumentParser:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Lotus_pub"))
    from lotus.masking import add_beta_arguments
    parser = argparse.ArgumentParser(description=__doc__)
    add_beta_arguments(parser)
    parser.add_argument("--profile", choices=("h20_cc", "a40"), required=True)
    parser.add_argument("--mode", choices=("plaintext", "lotus"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--model-hash", type=_sha256, required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--input-fixture", required=True)
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--hostname-alias", required=True)
    parser.add_argument("--paper-git-commit")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp16")
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--permutation-seed", type=int, default=42)
    parser.add_argument("--warmup-requests", type=int, default=5)
    parser.add_argument("--timing-repetitions", type=int, default=20)
    parser.add_argument("--memory-repetitions", type=int, default=3)
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument(
        "--prefill-chunk", type=int, default=0,
        help="chunk long prompts during prefill to bound eager-attention "
             "peak memory; 0 disables chunking. WARNING: chunking resets "
             "LOTUS per-request mask state per chunk and is only valid for "
             "plaintext mode",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--pass-type", choices=("timing", "memory"), help=argparse.SUPPRESS
    )
    parser.add_argument("--run-index", type=int, default=0, help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    original_argv = list(argv if argv is not None else sys.argv[1:])
    args = build_parser().parse_args(original_argv)
    if args.worker:
        if args.pass_type is None:
            raise SystemExit("--worker requires --pass-type")
        return run_worker(args)
    return run_controller(args, original_argv)


if __name__ == "__main__":
    raise SystemExit(main())
