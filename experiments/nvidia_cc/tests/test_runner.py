import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.nvidia_cc.collectors import MemorySample, TimingSample
from experiments.nvidia_cc.records import RunManifest
from experiments.nvidia_cc.runner import (
    classify_failure,
    finalize_manifest,
    launch_isolated_passes,
    phase_invocations,
    samples_to_records,
)
from test_contracts import make_record


def common_fields():
    values = make_record().to_dict()
    for name in (
        "schema_version", "timestamp_utc", "record_type", "metric_scope",
        "pass_type", "phase", "decode_step", "layer_id", "operator",
        "call_index", "executed", "device_index", "stream_id",
        "cuda_time_us", "allocated_before_bytes", "allocated_after_bytes",
        "reserved_before_bytes", "reserved_after_bytes", "peak_allocated_bytes",
        "peak_reserved_bytes", "temporary_peak_bytes", "net_allocated_bytes",
        "resident_delta_bytes",
    ):
        values.pop(name, None)
    return values


class PhaseControllerTest(unittest.TestCase):
    def test_phases_are_explicit_and_eos_independent(self):
        calls = phase_invocations([10, 11], [2, 2, 3], 3)
        self.assertEqual(
            [(call.phase, call.decode_step) for call in calls],
            [("prefill", None), ("decode_first", 0),
             ("decode_steady", 1), ("decode_steady", 2)],
        )
        self.assertEqual(calls[1].token_ids, [2])

    def test_decode_source_must_be_long_enough(self):
        with self.assertRaisesRegex(ValueError, "shorter"):
            phase_invocations([1], [2], 2)


class RecordConversionTest(unittest.TestCase):
    def test_timing_sample_maps_to_timing_only_record(self):
        sample = TimingSample(
            operator="rope", layer_id=2, call_index=9, device_index=0,
            stream_id=71, cuda_time_us=12.25, metadata={},
        )
        record = samples_to_records(
            [sample], common_fields(), "timing", "decode_first", 0
        )[0]
        self.assertEqual(record.cuda_time_us, 12.25)
        self.assertIsNone(record.peak_allocated_bytes)
        self.assertEqual(record.call_index, 9)

    def test_memory_sample_maps_all_allocator_fields(self):
        sample = MemorySample(
            operator="mlp_down", layer_id=3, call_index=4, device_index=0,
            allocated_before_bytes=100, allocated_after_bytes=120,
            reserved_before_bytes=200, reserved_after_bytes=220,
            peak_allocated_bytes=150, peak_reserved_bytes=240,
            temporary_peak_bytes=50, net_allocated_bytes=20,
            resident_delta_bytes=30, metadata={},
        )
        record = samples_to_records(
            [sample], common_fields(), "memory", "prefill", None
        )[0]
        self.assertEqual(record.temporary_peak_bytes, 50)
        self.assertIsNone(record.cuda_time_us)
        self.assertEqual(record.stream_id, -1)


class IsolationAndFailureTest(unittest.TestCase):
    def test_timing_and_memory_launch_as_distinct_sequential_calls(self):
        commands = []

        def fake_run(command, env, check):
            commands.append(command)
            return SimpleNamespace(returncode=0)

        statuses = launch_isolated_passes(["python", "bench"], runner=fake_run)
        self.assertEqual(statuses, [0, 0])
        self.assertIn("timing", commands[0])
        self.assertIn("memory", commands[1])

    def test_failure_manifest_keeps_partial_artifact(self):
        manifest = RunManifest(
            run_id="failed", configuration="test", command=["bench"],
            hostname_alias="host", start_timestamp_utc="start",
            code_git_commit="rev", code_git_dirty=False,
            input_hash="input", model_hash="model", environment={},
        )
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw.jsonl"
            raw.write_text('{"partial":true}\n', encoding="utf-8")
            output = Path(directory) / "manifest.json"
            finalize_manifest(
                manifest, str(output), [str(raw)], 3,
                deviations=["oom: CUDA out of memory"],
            )
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["exit_status"], 3)
        self.assertEqual(result["artifacts"][0]["record_count"], 1)
        self.assertIn("oom:", result["deviations"][0])

    def test_non_jsonl_artifact_has_no_record_count(self):
        manifest = RunManifest(
            run_id="failed", configuration="test", command=["bench"],
            hostname_alias="host", start_timestamp_utc="start",
            code_git_commit="rev", code_git_dirty=False,
            input_hash="input", model_hash="model", environment={},
        )
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory) / "preflight.json"
            evidence.write_text('{"passed":false}\n', encoding="utf-8")
            output = Path(directory) / "manifest.json"
            finalize_manifest(manifest, str(output), [str(evidence)], 2)
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertIsNone(result["artifacts"][0]["record_count"])

    def test_oom_classification_is_stable(self):
        self.assertTrue(
            classify_failure(RuntimeError("CUDA out of memory")).startswith("oom:")
        )


if __name__ == "__main__":
    unittest.main()
