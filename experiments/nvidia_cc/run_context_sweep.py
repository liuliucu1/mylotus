"""Launch the canonical direct benchmark matrix one isolated run at a time."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence


def load_sweep_config(path: str) -> Dict[str, object]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"model_name", "contexts", "dtype", "warmup_requests",
                "timing_repetitions", "memory_repetitions", "decode_steps"}
    missing = required - set(config)
    if missing:
        raise ValueError("sweep config is missing: %s" % sorted(missing))
    contexts = [int(value) for value in config["contexts"]]
    if not contexts or any(value <= 0 for value in contexts):
        raise ValueError("contexts must be positive")
    config["contexts"] = contexts
    return config


def build_commands(args: argparse.Namespace, config: Dict[str, object]) -> List[List[str]]:
    commands: List[List[str]] = []
    for context in config["contexts"]:
        fixture = Path(args.input_dir) / ("tokens-%d.json" % context)
        for mode in args.modes:
            command = [
                sys.executable, "-m", "experiments.nvidia_cc.run_operator_bench",
                "--profile", args.profile,
                "--mode", mode,
                "--model-path", args.model_path,
                "--model-name", str(config["model_name"]),
                "--model-revision", args.model_revision,
                "--model-hash", args.model_hash,
                "--tokenizer-revision", args.tokenizer_revision,
                "--input-fixture", str(fixture),
                "--context-length", str(context),
                "--output-dir", args.output_dir,
                "--run-id", "%s-%s-c%d" % (args.run_prefix, mode, context),
                "--hostname-alias", args.hostname_alias,
                "--dtype", str(config["dtype"]),
                "--seed", str(args.seed),
                "--permutation-seed", str(args.permutation_seed),
                "--warmup-requests", str(config["warmup_requests"]),
                "--timing-repetitions", str(config["timing_repetitions"]),
                "--memory-repetitions", str(config["memory_repetitions"]),
                "--decode-steps", str(config["decode_steps"]),
                "--prefill-chunk", str(args.prefill_chunk),
            ]
            if args.paper_git_commit:
                command.extend(["--paper-git-commit", args.paper_git_commit])
            if args.local_files_only:
                command.append("--local-files-only")
            if args.allow_dirty:
                command.append("--allow-dirty")
            commands.append(command)
    return commands


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--profile", choices=("h20_cc", "a40"), required=True)
    parser.add_argument("--modes", nargs="+", choices=("plaintext", "lotus"),
                        default=("plaintext", "lotus"))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--model-hash", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--hostname-alias", required=True)
    parser.add_argument("--paper-git-commit")
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--permutation-seed", type=int, default=42)
    parser.add_argument(
        "--prefill-chunk", type=int, default=0,
        help="chunk long prompts during prefill to bound eager-attention "
             "peak memory; 0 disables chunking. WARNING: chunking resets "
             "LOTUS per-request mask state per chunk and is only valid for "
             "plaintext mode",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_sweep_config(args.config)
    for command in build_commands(args, config):
        if args.dry_run:
            print(json.dumps(command))
            continue
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            return int(result.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
