"""Read-only, fail-closed environment evidence for formal GPU runs."""

import argparse
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from .artifacts import canonical_json_bytes
from .records import utc_now_iso


class PreflightError(RuntimeError):
    """The environment cannot prove all requirements for a formal run."""


@dataclass
class CommandEvidence:
    argv: List[str]
    returncode: int
    stdout: str
    stderr: str


@dataclass
class PreflightReport:
    profile: str
    passed: bool
    checks: Dict[str, bool]
    errors: List[str]
    warnings: List[str]
    environment: Dict[str, object]
    commands: Dict[str, CommandEvidence]
    timestamp_utc: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


Runner = Callable[[Sequence[str]], CommandEvidence]


def run_command(argv: Sequence[str], timeout: int = 20) -> CommandEvidence:
    try:
        result = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return CommandEvidence(
            argv=list(argv),
            returncode=int(result.returncode),
            stdout=result.stdout,
            stderr=result.stderr,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CommandEvidence(
            argv=list(argv),
            returncode=127,
            stdout="",
            stderr="%s: %s" % (type(exc).__name__, exc),
        )


def _normalize_state(value: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", value.strip().upper()).strip("_")


def parse_cc_state(output: str) -> Optional[str]:
    patterns = (
        r"(?im)^\s*CC\s+(?:mode\s+)?status\s*:\s*([^\r\n]+)",
        r"(?im)^\s*Confidential\s+Compute\s*:\s*([^\r\n]+)",
        r"(?im)^\s*CC\s+Mode\s*:\s*([^\r\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, output)
        if match:
            return _normalize_state(match.group(1).split()[0])
    return None


def parse_ready_state(output: str) -> Optional[str]:
    match = re.search(
        r"(?im)(?:^|[\s:])Ready\s+state\s*:\s*([^\r\n]+)",
        output,
    )
    if match:
        return _normalize_state(match.group(1).split()[0])
    return None


def parse_csv_line(output: str, expected_fields: int) -> Optional[List[str]]:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    fields = [field.strip() for field in lines[0].split(",")]
    return fields if len(fields) == expected_fields else None


def parse_csv_lines(output: str, expected_fields: int) -> Optional[List[List[str]]]:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return None
    rows = [[field.strip() for field in line.split(",")] for line in lines]
    return rows if all(len(row) == expected_fields for row in rows) else None


def parse_compute_processes(output: str) -> List[Dict[str, str]]:
    text = output.strip()
    if not text or text.lower().startswith("no running"):
        return []
    processes: List[Dict[str, str]] = []
    for line in text.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3:
            processes.append(
                {"pid": fields[0], "name": fields[1], "used_memory": fields[2]}
            )
    return processes


def parse_cpu_has_tdx(cpuinfo: str) -> bool:
    return re.search(r"\btdx_guest\b", cpuinfo, re.IGNORECASE) is not None


def _read_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def probe_python_environment() -> Dict[str, object]:
    packages: Dict[str, Optional[str]] = {}
    for name in ("transformers", "vllm"):
        try:
            packages[name + "_version"] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name + "_version"] = None
    try:
        import torch
    except Exception:
        packages.update(
            {
                "torch_version": None,
                "torch_cuda_version": None,
                "torch_cuda_available": False,
                "torch_cuda_device_count": 0,
            }
        )
    else:
        torch_cuda_version = torch.version.cuda
        packages.update(
            {
                "torch_version": str(torch.__version__),
                "torch_cuda_version": (
                    str(torch_cuda_version)
                    if torch_cuda_version is not None
                    else None
                ),
                "torch_cuda_available": bool(torch.cuda.is_available()),
                "torch_cuda_device_count": int(torch.cuda.device_count()),
            }
        )
    return packages


def collect_preflight(
    profile: str,
    runner: Runner = run_command,
    file_exists: Callable[[str], bool] = os.path.exists,
    read_text: Callable[[str], str] = _read_text,
    python_probe: Callable[[], Dict[str, object]] = probe_python_environment,
    expected_gpu_count: int = 1,
) -> PreflightReport:
    if profile not in {"h20_cc", "a40"}:
        raise ValueError("profile must be h20_cc or a40")
    if expected_gpu_count <= 0:
        raise ValueError("expected_gpu_count must be positive")

    commands: Dict[str, CommandEvidence] = {}
    commands["gpu"] = runner(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,memory.total,memory.free,driver_version,power.limit,clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ]
    )
    commands["processes"] = runner(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    if profile == "h20_cc":
        commands["cc"] = runner(["nvidia-smi", "conf-compute", "-f"])
        commands["ready"] = runner(["nvidia-smi", "conf-compute", "-grs"])

    checks: Dict[str, bool] = {}
    errors: List[str] = []
    warnings: List[str] = []
    environment: Dict[str, object] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }
    environment.update(python_probe())

    gpu_rows = None
    if commands["gpu"].returncode == 0:
        gpu_rows = parse_csv_lines(commands["gpu"].stdout, 8)
    checks["gpu_count"] = (
        gpu_rows is not None and len(gpu_rows) == expected_gpu_count
    )
    environment["expected_gpu_count"] = expected_gpu_count
    if not checks["gpu_count"]:
        actual = len(gpu_rows) if gpu_rows is not None else "unknown"
        errors.append(
            "expected %d queryable NVIDIA GPU(s), found %s"
            % (expected_gpu_count, actual)
        )
    else:
        assert gpu_rows is not None
        environment["gpus"] = []
        expected_name = "H20" if profile == "h20_cc" else "A40"
        model_checks: List[bool] = []
        uuid_checks: List[bool] = []
        for gpu_fields in gpu_rows:
            (
                gpu_name,
                gpu_uuid,
                memory_total_mb,
                memory_free_mb,
                driver_version,
                power_limit_w,
                sm_clock_mhz,
                memory_clock_mhz,
            ) = gpu_fields
            environment["gpus"].append(
                {
                    "gpu_name": gpu_name,
                    "gpu_uuid": gpu_uuid,
                    "memory_total_mb": memory_total_mb,
                    "memory_free_mb": memory_free_mb,
                    "driver_version": driver_version,
                    "power_limit_w": power_limit_w,
                    "sm_clock_mhz": sm_clock_mhz,
                    "memory_clock_mhz": memory_clock_mhz,
                }
            )
            model_checks.append(expected_name.lower() in gpu_name.lower())
            uuid_checks.append(gpu_uuid.startswith("GPU-"))
        (
            gpu_name,
            gpu_uuid,
            memory_total_mb,
            memory_free_mb,
            driver_version,
            power_limit_w,
            sm_clock_mhz,
            memory_clock_mhz,
        ) = gpu_rows[0]
        environment.update(
            {
                "gpu_name": gpu_name,
                "gpu_uuid": gpu_uuid,
                "memory_total_mb": memory_total_mb,
                "memory_free_mb": memory_free_mb,
                "driver_version": driver_version,
                "power_limit_w": power_limit_w,
                "sm_clock_mhz": sm_clock_mhz,
                "memory_clock_mhz": memory_clock_mhz,
            }
        )
        checks["expected_gpu_model"] = all(model_checks)
        if not checks["expected_gpu_model"]:
            errors.append("not every GPU matches expected model %s" % expected_name)
        checks["gpu_uuid_present"] = all(uuid_checks) and len(set(
            row[1] for row in gpu_rows
        )) == expected_gpu_count
        if not checks["gpu_uuid_present"]:
            errors.append("GPU UUID is missing or malformed")

    if commands["processes"].returncode == 0:
        processes = parse_compute_processes(commands["processes"].stdout)
        checks["gpu_idle"] = len(processes) == 0
        environment["compute_processes"] = processes
        if processes:
            errors.append("unrelated GPU compute processes are active")
    else:
        checks["gpu_idle"] = False
        errors.append("could not query GPU compute processes")

    if profile == "h20_cc":
        cc_state = (
            parse_cc_state(commands["cc"].stdout)
            if commands["cc"].returncode == 0
            else None
        )
        ready_state = (
            parse_ready_state(commands["ready"].stdout)
            if commands["ready"].returncode == 0
            else None
        )
        environment["cc_state"] = cc_state
        environment["cc_ready_state"] = ready_state
        checks["cc_on"] = cc_state in {"ON", "ENABLED"}
        checks["cc_ready"] = ready_state in {"ON", "READY", "ENABLED", "1"}
        if not checks["cc_on"]:
            errors.append("NVIDIA CC mode is not proven ON")
        if not checks["cc_ready"]:
            errors.append("NVIDIA CC ready state is not proven ready")

        tdx_device = file_exists("/dev/tdx_guest")
        tdx_cpu_flag = parse_cpu_has_tdx(read_text("/proc/cpuinfo"))
        checks["tdx_device"] = tdx_device
        checks["tdx_cpu_flag"] = tdx_cpu_flag
        environment["tdx_device"] = tdx_device
        environment["tdx_cpu_flag"] = tdx_cpu_flag
        if not tdx_device:
            errors.append("/dev/tdx_guest is absent")
        if not tdx_cpu_flag:
            errors.append("tdx_guest CPU flag is absent")
    else:
        environment["cc_state"] = "off"
        environment["cc_ready_state"] = "not_applicable"
        environment["tdx_device"] = "not_applicable"
        environment["tdx_cpu_flag"] = "not_applicable"

    required_versions = (
        "torch_version",
        "torch_cuda_version",
        "transformers_version",
    )
    checks["required_python_packages"] = all(
        environment[name] is not None for name in required_versions
    )
    if not checks["required_python_packages"]:
        errors.append("PyTorch and Transformers versions must be importable")
    checks["torch_cuda_available"] = bool(environment["torch_cuda_available"])
    checks["torch_gpu_count"] = (
        environment["torch_cuda_device_count"] == expected_gpu_count
    )
    if not checks["torch_cuda_available"]:
        errors.append("PyTorch cannot access CUDA")
    if not checks["torch_gpu_count"]:
        errors.append(
            "PyTorch visible GPU count does not match expected_gpu_count"
        )
    if environment["vllm_version"] is None:
        warnings.append("vLLM is not importable; direct benchmark may proceed")

    return PreflightReport(
        profile=profile,
        passed=not errors and all(checks.values()),
        checks=checks,
        errors=errors,
        warnings=warnings,
        environment=environment,
        commands=commands,
    )


def require_preflight(report: PreflightReport) -> None:
    if not report.passed:
        raise PreflightError("; ".join(report.errors) or "preflight failed")


def write_report(path: str, report: PreflightReport) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp.%d" % os.getpid())
    temporary.write_bytes(canonical_json_bytes(report.to_dict()) + b"\n")
    os.replace(str(temporary), str(target))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("h20_cc", "a40"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-gpus", type=int, default=1)
    args = parser.parse_args(argv)

    report = collect_preflight(
        args.profile, expected_gpu_count=args.expected_gpus
    )
    write_report(args.output, report)
    json.dump(report.to_dict(), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if report.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
