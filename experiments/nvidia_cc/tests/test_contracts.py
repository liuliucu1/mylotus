import json
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path

from experiments.nvidia_cc.artifacts import (
    append_jsonl,
    count_jsonl_records,
    sha256_file,
    write_manifest,
)
from experiments.nvidia_cc.records import (
    ArtifactEntry,
    OperatorRecord,
    RunManifest,
    ValidationError,
)
from experiments.nvidia_cc.taxonomy import (
    FUNCTION_SUMMARIES,
    LEAF_OPERATORS,
    OPERATOR_GROUPS,
)


def make_record(**overrides):
    values = {
        "record_type": "operator",
        "metric_scope": "gpu_operator",
        "pass_type": "timing",
        "mode": "plaintext",
        "backend": "direct_eager",
        "hardware": "test_gpu",
        "gpu_name": "Fake GPU",
        "gpu_uuid": "GPU-fake",
        "cc_state": "off",
        "cc_ready_state": "not_applicable",
        "tdx_state": "not_applicable",
        "model": "Qwen3-test",
        "model_revision": "model-rev",
        "tokenizer_revision": "tokenizer-rev",
        "dtype": "float16",
        "batch_size": 1,
        "context_length": 128,
        "phase": "prefill",
        "run_id": "test-run",
        "repetition": 0,
        "layer_id": 1,
        "operator": "qkv_projection",
        "call_index": 0,
        "executed": True,
        "rank": 0,
        "device_index": 0,
        "stream_id": 123,
        "num_gpus": 1,
        "tp_size": 1,
        "pp_size": 1,
        "attention_backend": "eager",
        "input_hash": "input-sha",
        "model_hash": "model-sha",
        "code_git_commit": "code-rev",
        "paper_git_commit": None,
        "git_dirty": False,
        "driver_version": "test",
        "cuda_version": "test",
        "torch_version": "test",
        "transformers_version": "test",
        "vllm_version": None,
        "power_limit_w": None,
        "sm_clock_mhz": None,
        "memory_clock_mhz": None,
        "cuda_time_us": 12.5,
    }
    values.update(overrides)
    return OperatorRecord(**values)


class TaxonomyTest(unittest.TestCase):
    def test_groups_are_unique_and_summaries_are_leaf_only(self):
        grouped = [operator for group in OPERATOR_GROUPS.values() for operator in group]
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertEqual(set(grouped), set(LEAF_OPERATORS))
        for members in FUNCTION_SUMMARIES.values():
            self.assertTrue(set(members).issubset(LEAF_OPERATORS))

    def test_required_closure_operators_exist(self):
        for operator in (
            "qkv_projection",
            "kv_cache_update",
            "next_layer_inverse_sequence",
            "final_inverse_feature",
        ):
            self.assertIn(operator, LEAF_OPERATORS)


class OperatorRecordTest(unittest.TestCase):
    def test_json_schema_and_dataclass_fields_stay_aligned(self):
        schema_path = (
            Path(__file__).parents[1] / "schemas" / "operator_record.schema.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        contract_fields = {field.name for field in fields(OperatorRecord)}
        self.assertEqual(set(schema["properties"]), contract_fields)
        self.assertEqual(set(schema["required"]), contract_fields)

    def test_valid_timing_record_round_trips(self):
        record = make_record()
        payload = record.to_dict()
        restored = OperatorRecord.from_dict(payload)
        self.assertEqual(restored.cuda_time_us, 12.5)
        self.assertIsNone(restored.allocated_before_bytes)

    def test_timing_and_memory_fields_cannot_mix(self):
        record = make_record(allocated_before_bytes=10)
        with self.assertRaisesRegex(ValidationError, "memory fields null"):
            record.validate()

    def test_memory_derivations_are_enforced(self):
        record = make_record(
            pass_type="memory",
            cuda_time_us=None,
            allocated_before_bytes=100,
            allocated_after_bytes=90,
            reserved_before_bytes=200,
            reserved_after_bytes=200,
            peak_allocated_bytes=140,
            peak_reserved_bytes=240,
            temporary_peak_bytes=40,
            net_allocated_bytes=-10,
            resident_delta_bytes=-20,
        )
        record.validate()
        record.temporary_peak_bytes = 39
        with self.assertRaisesRegex(ValidationError, "derivation mismatch"):
            record.validate()

    def test_decode_requires_step(self):
        with self.assertRaisesRegex(ValidationError, "require decode_step"):
            make_record(phase="decode_first").validate()

    def test_unexecuted_record_has_null_measurements(self):
        record = make_record(executed=False, cuda_time_us=None)
        record.validate()
        record.cuda_time_us = 0.0
        with self.assertRaisesRegex(ValidationError, "must not contain"):
            record.validate()


class ArtifactTest(unittest.TestCase):
    def test_manifest_json_schema_and_dataclass_fields_stay_aligned(self):
        schema_path = (
            Path(__file__).parents[1] / "schemas" / "run_manifest.schema.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        contract_fields = {field.name for field in fields(RunManifest)}
        artifact_fields = {field.name for field in fields(ArtifactEntry)}
        self.assertEqual(set(schema["properties"]), contract_fields)
        self.assertEqual(set(schema["required"]), contract_fields)
        artifact_schema = schema["properties"]["artifacts"]["items"]
        self.assertEqual(set(artifact_schema["properties"]), artifact_fields)
        self.assertEqual(set(artifact_schema["required"]), artifact_fields)

    def test_artifact_checksum_contract(self):
        artifact = ArtifactEntry(
            path="raw/rank0.jsonl",
            sha256="a" * 64,
            byte_count=12,
            record_count=1,
        )
        artifact.validate()
        artifact.sha256 = "not-a-checksum"
        with self.assertRaisesRegex(ValidationError, "sha256"):
            artifact.validate()

    def test_jsonl_append_is_canonical_and_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rank0.jsonl"
            append_jsonl(path, make_record(call_index=0))
            append_jsonl(path, make_record(call_index=1))
            self.assertEqual(count_jsonl_records(path), 2)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(json.loads(lines[1])["call_index"], 1)
            self.assertEqual(len(sha256_file(path)), 64)

    def test_manifest_write_requires_completion_fields_when_complete(self):
        manifest = RunManifest(
            run_id="run",
            configuration="test",
            command=["python", "bench.py"],
            hostname_alias="host-a",
            start_timestamp_utc="2026-08-05T00:00:00Z",
            code_git_commit="rev",
            code_git_dirty=False,
            input_hash="input",
            model_hash="model",
            environment={},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            write_manifest(path, manifest, complete=False)
            self.assertEqual(json.loads(path.read_text())["run_id"], "run")
            with self.assertRaisesRegex(ValidationError, "end_timestamp"):
                write_manifest(path, manifest, complete=True)


if __name__ == "__main__":
    unittest.main()
