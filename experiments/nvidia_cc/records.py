"""Dataclass contracts and dependency-free validation for raw artifacts."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Mapping, Optional

from .taxonomy import LEAF_OPERATORS, PASSES, PHASES, SCHEMA_VERSION


class ValidationError(ValueError):
    """A record violates the experiment's versioned data contract."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class OperatorRecord:
    # Identity and experiment context.
    record_type: str
    metric_scope: str
    pass_type: str
    mode: str
    backend: str
    hardware: str
    gpu_name: str
    gpu_uuid: str
    cc_state: str
    cc_ready_state: str
    tdx_state: str
    model: str
    model_revision: str
    tokenizer_revision: str
    dtype: str
    batch_size: int
    context_length: int
    phase: str
    run_id: str
    repetition: int
    layer_id: int
    operator: str
    call_index: int
    executed: bool
    rank: int
    device_index: int
    stream_id: int
    num_gpus: int
    tp_size: int
    pp_size: int
    attention_backend: str
    input_hash: str
    model_hash: str
    code_git_commit: str
    paper_git_commit: Optional[str]
    git_dirty: bool
    driver_version: str
    cuda_version: str
    torch_version: str
    transformers_version: str
    vllm_version: Optional[str]
    power_limit_w: Optional[float]
    sm_clock_mhz: Optional[int]
    memory_clock_mhz: Optional[int]

    # Call and measurement data.
    decode_step: Optional[int] = None
    cuda_time_us: Optional[float] = None
    allocated_before_bytes: Optional[int] = None
    allocated_after_bytes: Optional[int] = None
    reserved_before_bytes: Optional[int] = None
    reserved_after_bytes: Optional[int] = None
    peak_allocated_bytes: Optional[int] = None
    peak_reserved_bytes: Optional[int] = None
    temporary_peak_bytes: Optional[int] = None
    net_allocated_bytes: Optional[int] = None
    resident_delta_bytes: Optional[int] = None
    timestamp_utc: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        errors: List[str] = []
        if self.schema_version != SCHEMA_VERSION:
            errors.append("unsupported schema_version %r" % self.schema_version)
        if self.record_type != "operator":
            errors.append("record_type must be 'operator'")
        if self.metric_scope != "gpu_operator":
            errors.append("operator metric_scope must be 'gpu_operator'")
        if self.pass_type not in PASSES - {"end_to_end"}:
            errors.append("operator pass_type must be timing or memory")
        if self.mode not in {"plaintext", "lotus"}:
            errors.append("mode must be plaintext or lotus")
        if self.phase not in PHASES - {"model_load", "request_total"}:
            errors.append("invalid operator phase %r" % self.phase)
        if self.operator not in LEAF_OPERATORS:
            errors.append("unknown leaf operator %r" % self.operator)
        for name in (
            "batch_size",
            "context_length",
            "call_index",
            "repetition",
            "num_gpus",
            "tp_size",
            "pp_size",
        ):
            if getattr(self, name) < (
                0 if name in {"call_index", "repetition"} else 1
            ):
                errors.append("%s is out of range" % name)
        if self.decode_step is not None and self.decode_step < 0:
            errors.append("decode_step must be non-negative")
        if self.phase.startswith("decode") and self.decode_step is None:
            errors.append("decode phases require decode_step")
        if self.phase == "prefill" and self.decode_step is not None:
            errors.append("prefill must not set decode_step")
        if self.pass_type == "timing":
            if self.executed and self.cuda_time_us is None:
                errors.append("executed timing row requires cuda_time_us")
            if self.cuda_time_us is not None and self.cuda_time_us < 0:
                errors.append("cuda_time_us must be non-negative")
            if any(
                getattr(self, name) is not None
                for name in MEMORY_FIELD_NAMES
            ):
                errors.append("timing row must leave memory fields null")
        if self.pass_type == "memory":
            if self.cuda_time_us is not None:
                errors.append("memory row must leave cuda_time_us null")
            if self.executed and any(
                getattr(self, name) is None for name in MEMORY_FIELD_NAMES
            ):
                errors.append("executed memory row requires every memory field")
            if self.executed:
                self._validate_memory_derivations(errors)
        if not self.executed:
            if self.cuda_time_us is not None or any(
                getattr(self, name) is not None for name in MEMORY_FIELD_NAMES
            ):
                errors.append("unexecuted row must not contain measurements")
        if errors:
            raise ValidationError("; ".join(errors))

    def _validate_memory_derivations(self, errors: List[str]) -> None:
        assert self.allocated_before_bytes is not None
        assert self.allocated_after_bytes is not None
        assert self.peak_allocated_bytes is not None
        assert self.temporary_peak_bytes is not None
        assert self.net_allocated_bytes is not None
        expected_temp = self.peak_allocated_bytes - self.allocated_before_bytes
        expected_net = self.allocated_after_bytes - self.allocated_before_bytes
        if self.temporary_peak_bytes != expected_temp:
            errors.append("temporary_peak_bytes derivation mismatch")
        if self.net_allocated_bytes != expected_net:
            errors.append("net_allocated_bytes derivation mismatch")
        if self.temporary_peak_bytes < 0:
            errors.append("temporary_peak_bytes must be non-negative")

    def to_dict(self, validate: bool = True) -> Dict[str, Any]:
        if validate:
            self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OperatorRecord":
        record = cls(**dict(value))
        record.validate()
        return record


MEMORY_FIELD_NAMES = (
    "allocated_before_bytes",
    "allocated_after_bytes",
    "reserved_before_bytes",
    "reserved_after_bytes",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "temporary_peak_bytes",
    "net_allocated_bytes",
    "resident_delta_bytes",
)


@dataclass
class ArtifactEntry:
    path: str
    sha256: str
    byte_count: int
    record_count: Optional[int] = None
    artifact_uri: Optional[str] = None

    def validate(self) -> None:
        errors: List[str] = []
        if not self.path:
            errors.append("artifact path is required")
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            errors.append("artifact sha256 must be 64 lowercase hex characters")
        if self.byte_count < 0:
            errors.append("artifact byte_count must be non-negative")
        if self.record_count is not None and self.record_count < 0:
            errors.append("artifact record_count must be non-negative")
        if errors:
            raise ValidationError("; ".join(errors))


@dataclass
class RunManifest:
    run_id: str
    configuration: str
    command: List[str]
    hostname_alias: str
    start_timestamp_utc: str
    code_git_commit: str
    code_git_dirty: bool
    input_hash: str
    model_hash: str
    environment: Dict[str, Any]
    schema_version: str = SCHEMA_VERSION
    end_timestamp_utc: Optional[str] = None
    exit_status: Optional[int] = None
    closure_passed: Optional[bool] = None
    deviations: List[str] = field(default_factory=list)
    artifacts: List[ArtifactEntry] = field(default_factory=list)

    def validate(self, complete: bool = False) -> None:
        errors: List[str] = []
        if self.schema_version != SCHEMA_VERSION:
            errors.append("unsupported schema version")
        for name in ("run_id", "configuration", "hostname_alias"):
            if not getattr(self, name):
                errors.append("%s is required" % name)
        if not self.command:
            errors.append("command must not be empty")
        if complete:
            if self.end_timestamp_utc is None:
                errors.append("completed manifest requires end_timestamp_utc")
            if self.exit_status is None:
                errors.append("completed manifest requires exit_status")
        for artifact in self.artifacts:
            try:
                artifact.validate()
            except ValidationError as exc:
                errors.append(str(exc))
        if errors:
            raise ValidationError("; ".join(errors))

    def to_dict(self, complete: bool = False) -> Dict[str, Any]:
        self.validate(complete=complete)
        return asdict(self)
