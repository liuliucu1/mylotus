"""Canonical token-ID fixtures that never depend on re-tokenization."""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .artifacts import canonical_json_bytes


INPUT_SCHEMA_VERSION = "1.0.0"
_UINT64_MASK = (1 << 64) - 1


@dataclass(frozen=True)
class TokenFixture:
    model: str
    tokenizer_revision: str
    vocab_size: int
    context_length: int
    seed: int
    token_ids: List[int]
    schema_version: str = INPUT_SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != INPUT_SCHEMA_VERSION:
            raise ValueError("unsupported input schema version")
        if not self.model or not self.tokenizer_revision:
            raise ValueError("model and tokenizer_revision are required")
        if self.vocab_size <= 1:
            raise ValueError("vocab_size must be greater than one")
        if self.context_length <= 0:
            raise ValueError("context_length must be positive")
        if len(self.token_ids) != self.context_length:
            raise ValueError("token count does not match context_length")
        if any(token < 0 or token >= self.vocab_size for token in self.token_ids):
            raise ValueError("token ID is outside the configured vocabulary")

    def to_dict(self) -> Dict[str, object]:
        self.validate()
        return {
            "context_length": self.context_length,
            "model": self.model,
            "schema_version": self.schema_version,
            "seed": self.seed,
            "token_ids": list(self.token_ids),
            "tokenizer_revision": self.tokenizer_revision,
            "vocab_size": self.vocab_size,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "TokenFixture":
        fixture = cls(
            model=str(value["model"]),
            tokenizer_revision=str(value["tokenizer_revision"]),
            vocab_size=int(value["vocab_size"]),
            context_length=int(value["context_length"]),
            seed=int(value["seed"]),
            token_ids=[int(token) for token in value["token_ids"]],
            schema_version=str(value.get("schema_version", "")),
        )
        fixture.validate()
        return fixture


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & _UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return value ^ (value >> 31)


def generate_token_ids(
    count: int,
    vocab_size: int,
    seed: int,
    minimum_token_id: int = 0,
) -> List[int]:
    """Generate a version-independent deterministic token stream."""
    if count <= 0:
        raise ValueError("count must be positive")
    if minimum_token_id < 0 or minimum_token_id >= vocab_size:
        raise ValueError("minimum_token_id is outside the vocabulary")
    span = vocab_size - minimum_token_id
    return [
        minimum_token_id + (_splitmix64((seed + index) & _UINT64_MASK) % span)
        for index in range(count)
    ]


def fixture_sha256(fixture: TokenFixture) -> str:
    return hashlib.sha256(canonical_json_bytes(fixture.to_dict())).hexdigest()


def write_fixture(path: str, fixture: TokenFixture) -> str:
    payload = canonical_json_bytes(fixture.to_dict()) + b"\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp.%d" % os.getpid())
    temporary.write_bytes(payload)
    os.replace(str(temporary), str(target))
    return hashlib.sha256(payload.rstrip(b"\n")).hexdigest()


def load_fixture(path: str) -> Tuple[TokenFixture, str]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    fixture = TokenFixture.from_dict(value)
    return fixture, fixture_sha256(fixture)


def make_context_fixtures(
    model: str,
    tokenizer_revision: str,
    vocab_size: int,
    context_lengths: Sequence[int],
    seed: int,
    minimum_token_id: int = 0,
) -> List[TokenFixture]:
    """Generate one stream and take prefixes, avoiding tokenizer drift."""
    contexts = sorted(set(int(length) for length in context_lengths))
    if not contexts or contexts[0] <= 0:
        raise ValueError("context lengths must be positive")
    stream = generate_token_ids(
        contexts[-1], vocab_size, seed, minimum_token_id=minimum_token_id
    )
    return [
        TokenFixture(
            model=model,
            tokenizer_revision=tokenizer_revision,
            vocab_size=vocab_size,
            context_length=length,
            seed=seed,
            token_ids=stream[:length],
        )
        for length in contexts
    ]


def _parse_contexts(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--contexts", type=_parse_contexts, required=True)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--minimum-token-id", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    output = Path(args.output_dir)
    fixtures = make_context_fixtures(
        model=args.model,
        tokenizer_revision=args.tokenizer_revision,
        vocab_size=args.vocab_size,
        context_lengths=args.contexts,
        seed=args.seed,
        minimum_token_id=args.minimum_token_id,
    )
    for fixture in fixtures:
        target = output / ("tokens-%d.json" % fixture.context_length)
        digest = write_fixture(str(target), fixture)
        print("%s  %s" % (digest, target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
