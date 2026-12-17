"""Dependency-light orchestration primitives for direct operator runs."""

import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .artifacts import append_jsonl, count_jsonl_records, sha256_file, write_manifest
from .records import ArtifactEntry, OperatorRecord, RunManifest, utc_now_iso


PHASE_ORDER = ("prefill", "decode_first", "decode_steady")


@dataclass(frozen=True)
class PhaseInvocation:
    phase: str
    decode_step: Optional[int]
    token_ids: List[int]


def configure_determinism(seed: int, torch_module: Any = None) -> None:
    """Seed supported runtimes without importing optional dependencies."""
    random.seed(seed)
    try:
        import numpy
    except ImportError:
        pass
    else:
        numpy.random.seed(seed)

    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            return
    torch_module.manual_seed(seed)
    if hasattr(torch_module, "cuda") and torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(seed)
    deterministic = getattr(torch_module, "use_deterministic_algorithms", None)
    if deterministic is not None:
        deterministic(True, warn_only=True)


def phase_invocations(
    prompt_token_ids: Sequence[int],
    generated_token_ids: Sequence[int],
    decode_steps: int,
) -> List[PhaseInvocation]:
    """Create explicit prefill/first/steady calls with no EOS semantics."""
    if not prompt_token_ids:
        raise ValueError("prompt_token_ids must not be empty")
    if decode_steps < 0:
        raise ValueError("decode_steps must be non-negative")
    if len(generated_token_ids) < decode_steps:
        raise ValueError("generated_token_ids is shorter than decode_steps")
    invocations = [
        PhaseInvocation("prefill", None, [int(token) for token in prompt_token_ids])
    ]
    for index in range(decode_steps):
        invocations.append(
            PhaseInvocation(
                "decode_first" if index == 0 else "decode_steady",
                index,
                [int(generated_token_ids[index])],
            )
        )
    return invocations


def samples_to_records(
    samples: Iterable[Any],
    common: Mapping[str, Any],
    pass_type: str,
    phase: str,
    decode_step: Optional[int],
) -> List[OperatorRecord]:
    """Convert collector samples into validated artifact records."""
    if pass_type not in {"timing", "memory"}:
        raise ValueError("pass_type must be timing or memory")
    records: List[OperatorRecord] = []
    for sample in samples:
        values = dict(common)
        values.update(
            {
                "record_type": "operator",
                "metric_scope": "gpu_operator",
                "pass_type": pass_type,
                "phase": phase,
                "decode_step": decode_step,
                "layer_id": int(sample.layer_id),
                "operator": str(sample.operator),
                "call_index": int(sample.call_index),
                "executed": True,
                "device_index": int(sample.device_index),
                "stream_id": int(getattr(sample, "stream_id", -1)),
            }
        )
        if pass_type == "timing":
            values["cuda_time_us"] = float(sample.cuda_time_us)
        else:
            for field_name in (
                "allocated_before_bytes",
                "allocated_after_bytes",
                "reserved_before_bytes",
                "reserved_after_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
                "temporary_peak_bytes",
                "net_allocated_bytes",
                "resident_delta_bytes",
            ):
                values[field_name] = int(getattr(sample, field_name))
        record = OperatorRecord(**values)
        record.validate()
        records.append(record)
    return records


def write_operator_records(path: str, records: Iterable[OperatorRecord]) -> int:
    count = 0
    for record in records:
        append_jsonl(path, record)
        count += 1
    return count


def finalize_manifest(
    manifest: RunManifest,
    manifest_path: str,
    raw_paths: Sequence[str],
    exit_status: int,
    deviations: Optional[Sequence[str]] = None,
    closure_passed: Optional[bool] = None,
) -> None:
    """Seal all existing artifacts even for OOM or other failed runs."""
    manifest.end_timestamp_utc = utc_now_iso()
    manifest.exit_status = int(exit_status)
    manifest.closure_passed = closure_passed
    manifest.deviations.extend(str(item) for item in (deviations or []))
    manifest.artifacts = []
    for path in raw_paths:
        target = Path(path)
        if target.exists():
            manifest.artifacts.append(
                ArtifactEntry(
                    path=str(target),
                    sha256=sha256_file(target),
                    byte_count=target.stat().st_size,
                    record_count=(
                        count_jsonl_records(target)
                        if target.suffix == ".jsonl"
                        else None
                    ),
                )
            )
    write_manifest(manifest_path, manifest, complete=True)


def classify_failure(exc: BaseException) -> str:
    text = "%s: %s" % (type(exc).__name__, exc)
    if "out of memory" in text.lower():
        return "oom: " + text
    return "error: " + text


def pass_command(base_argv: Sequence[str], pass_type: str) -> List[str]:
    if pass_type not in {"timing", "memory"}:
        raise ValueError("pass_type must be timing or memory")
    return list(base_argv) + ["--pass-type", pass_type, "--worker"]


def launch_isolated_passes(
    base_argv: Sequence[str],
    runner: Callable[..., Any] = subprocess.run,
    env: Optional[Mapping[str, str]] = None,
) -> List[int]:
    """Run timing and memory sequentially in distinct Python processes."""
    child_env = dict(os.environ)
    child_env.update(dict(env or {}))
    statuses: List[int] = []
    for pass_type in ("timing", "memory"):
        result = runner(pass_command(base_argv, pass_type), env=child_env, check=False)
        statuses.append(int(result.returncode))
        if result.returncode != 0:
            break
    return statuses


def current_python_command(module: str, argv: Sequence[str]) -> List[str]:
    return [sys.executable, "-m", module] + list(argv)
