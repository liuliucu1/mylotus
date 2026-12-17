import argparse
import json
import tempfile
import unittest
from pathlib import Path

from experiments.nvidia_cc.run_context_sweep import build_commands, load_sweep_config


class ContextSweepTest(unittest.TestCase):
    def test_commands_pair_modes_and_contexts(self):
        args = argparse.Namespace(
            profile="h20_cc", modes=["plaintext", "lotus"],
            model_path="/models/qwen", model_revision="model-rev",
            model_hash="a" * 64, tokenizer_revision="token-rev",
            input_dir="/inputs", output_dir="/artifacts", run_prefix="formal",
            hostname_alias="h20-a", paper_git_commit=None, seed=7,
            permutation_seed=42, prefill_chunk=0,
            local_files_only=True, allow_dirty=False,
        )
        config = {
            "model_name": "Qwen/Qwen3-test", "contexts": [128, 1024],
            "dtype": "fp16", "warmup_requests": 5,
            "timing_repetitions": 20, "memory_repetitions": 3,
            "decode_steps": 128,
        }
        commands = build_commands(args, config)
        self.assertEqual(len(commands), 4)
        self.assertIn("formal-plaintext-c128", commands[0])
        self.assertIn("formal-lotus-c128", commands[1])
        self.assertIn("/inputs/tokens-1024.json", commands[-1])
        self.assertIn("--local-files-only", commands[0])

    def test_invalid_config_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"contexts": [128]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing"):
                load_sweep_config(str(path))


if __name__ == "__main__":
    unittest.main()
