"""Append-only JSONL and checksum helpers for auditable run artifacts."""

import hashlib
import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Union

from .records import OperatorRecord, RunManifest


PathLike = Union[str, os.PathLike]


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def append_jsonl(path: PathLike, record: Union[OperatorRecord, Mapping[str, Any]]) -> int:
    """Append one canonical JSON line using an O_APPEND file descriptor."""
    if isinstance(record, OperatorRecord):
        payload = record.to_dict(validate=True)
    else:
        payload = dict(record)
    encoded = canonical_json_bytes(payload) + b"\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        written = os.write(fd, encoded)
        if written != len(encoded):
            raise OSError("short JSONL append: %d of %d bytes" % (written, len(encoded)))
    finally:
        os.close(fd)
    return len(encoded)


def write_manifest(path: PathLike, manifest: RunManifest, complete: bool = False) -> None:
    payload = manifest.to_dict(complete=complete)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp.%d" % os.getpid())
    temporary.write_bytes(canonical_json_bytes(payload) + b"\n")
    os.replace(str(temporary), str(target))


def sha256_file(path: PathLike, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def count_jsonl_records(path: PathLike) -> int:
    with open(path, "rb") as handle:
        return sum(1 for line in handle if line.strip())


def serialize_dataclasses(values: Iterable[Any]) -> Iterable[Dict[str, Any]]:
    for value in values:
        if not is_dataclass(value):
            raise TypeError("expected dataclass instance")
        yield asdict(value)
