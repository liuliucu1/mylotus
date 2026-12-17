import tempfile
import unittest
from pathlib import Path

from experiments.nvidia_cc.aggregate import (
    aggregate_e2e,
    aggregate_global_memory,
    aggregate_layers,
    aggregate_across_layers,
    aggregate_operators,
    aggregate_summaries,
    closure_report,
    comparison_rows,
    validate_fairness,
    validate_operator_rows,
    write_csv,
    write_latex,
)
from experiments.nvidia_cc.records import ValidationError
from test_contracts import make_record


class ValidationTest(unittest.TestCase):
    def test_duplicate_primary_key_is_rejected(self):
        row = make_record().to_dict()
        with self.assertRaisesRegex(ValidationError, "duplicate"):
            validate_operator_rows([row, row])

    def test_fairness_metadata_mismatch_is_rejected(self):
        records = [
            make_record(mode="plaintext", input_hash="a"),
            make_record(mode="lotus", input_hash="b", call_index=1),
        ]
        with self.assertRaisesRegex(ValidationError, "fairness"):
            validate_fairness(records)


class AggregateTest(unittest.TestCase):
    def test_operator_summary_and_closure(self):
        records = [
            make_record(mode="lotus", operator="qkv_projection", cuda_time_us=10.0),
            make_record(mode="lotus", operator="rope", call_index=1, cuda_time_us=5.0),
        ]
        operators = aggregate_operators(records)
        qkv = next(row for row in operators if row["operator"] == "qkv_projection")
        self.assertEqual(qkv["cuda_median_us"], 10.0)
        summaries = aggregate_summaries(records)
        attention = next(row for row in summaries if row["summary"] == "attention_total")
        self.assertEqual(attention["median_us"], 15.0)

        phase_rows = [{
            "run_id": "test-run", "repetition": 0, "phase": "prefill",
            "decode_step": None, "cuda_time_us": 15.2,
        }]
        closure = closure_report(records, phase_rows, threshold=0.02)[0]
        self.assertTrue(closure["passed"])
        self.assertAlmostEqual(closure["leaf_sum_us"], 15.0)

    def test_ratio_definitions_are_not_conflated(self):
        rows = []
        for hardware, mode, timing, memory in (
            ("h20_cc", "plaintext", 10.0, 50.0),
            ("h20_cc", "lotus", 15.0, 80.0),
            ("a40", "plaintext", 20.0, 60.0),
            ("a40", "lotus", 40.0, 100.0),
        ):
            rows.append({
                "hardware": hardware, "mode": mode, "model": "qwen",
                "context_length": 128, "phase": "prefill", "operator": "rope",
                "median_run_total_us": timing,
                "temporary_peak_median_bytes": memory,
            })
        result = comparison_rows(rows)[0]
        self.assertEqual(result["h20_lotus_overhead"], 1.5)
        self.assertEqual(result["a40_lotus_overhead"], 2.0)
        self.assertEqual(result["simulation_fidelity_ratio"], 0.75)
        self.assertAlmostEqual(result["raw_hardware_speedup_lotus"], 40.0 / 15.0)
        self.assertEqual(result["operator_memory_ratio"], 0.8)

    def test_e2e_aggregation_and_writers(self):
        rows = [{
            "hardware": "h20_cc", "mode": "lotus", "model": "qwen",
            "context_length": 128, "ttft_us": 10.0, "tpot_us": [2.0, 4.0],
            "nvml_peak_sum_bytes": 100, "nvml_peak_max_rank_bytes": 100,
        }]
        result = aggregate_e2e(rows)
        self.assertEqual(result[0]["tpot_median_us"], 3.0)
        with tempfile.TemporaryDirectory() as directory:
            write_csv(Path(directory) / "x.csv", result)
            write_latex(Path(directory) / "x.tex", result)
            self.assertTrue((Path(directory) / "x.csv").exists())
            self.assertIn("\\begin{tabular}", (Path(directory) / "x.tex").read_text())

    def test_layer_and_global_memory_outputs(self):
        records = [
            make_record(layer_id=1, cuda_time_us=10.0),
            make_record(layer_id=2, call_index=1, cuda_time_us=20.0),
        ]
        layers = aggregate_layers(records)
        across = aggregate_across_layers(layers)
        self.assertEqual(across[0]["layer_sum"], 30.0)
        self.assertEqual(across[0]["layer_median"], 15.0)
        manifests = [{
            "run_id": "r", "configuration": "h20_cc-lotus-memory",
            "environment": {
                "model_load_memory": {"peak_allocated_bytes": 100},
                "global_memory_windows": {
                    "prefill": {"peak_allocated_bytes": 200},
                },
            },
        }]
        memory = aggregate_global_memory(manifests)
        self.assertEqual([row["window"] for row in memory], ["model_load", "prefill"])


if __name__ == "__main__":
    unittest.main()
