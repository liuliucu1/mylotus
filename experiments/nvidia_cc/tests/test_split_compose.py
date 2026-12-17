import json
import tempfile
import unittest
from pathlib import Path

from experiments.nvidia_cc.run_split_compose import (
    COMPOSITION_LABEL,
    compose_split_rows,
    main,
)


MODEL = "Qwen3-test"


def _summary(hardware, phase, context, summary, median):
    return {
        "hardware": hardware,
        "mode": "lotus",
        "model": MODEL,
        "context_length": context,
        "phase": phase,
        "summary": summary,
        "median_us": median,
        "p95_us": median,
        "run_count": 3,
    }


def tee_aggregates():
    return {"summaries": [
        _summary("h20_cc", "prefill", 1024, "init_request", 500.0),
        _summary("h20_cc", "prefill", 1024, "finalize", 100.0),
        _summary("h20_cc", "decode_steady", 1024, "init_request", 20.0),
        _summary("h20_cc", "decode_steady", 1024, "finalize", 15.0),
        # Present in the file but must be ignored by the composer.
        _summary("h20_cc", "prefill", 1024, "attention_total", 999.0),
    ]}


def gpu_aggregates():
    return {"summaries": [
        _summary("a40", "prefill", 1024, "attention_total", 800.0),
        _summary("a40", "prefill", 1024, "mlp_total", 700.0),
        _summary("a40", "decode_steady", 1024, "attention_total", 30.0),
        _summary("a40", "decode_steady", 1024, "mlp_total", 25.0),
        # TEE-side summaries from the a40 run must NOT be used.
        _summary("a40", "prefill", 1024, "init_request", 1.0),
        _summary("a40", "prefill", 1024, "finalize", 1.0),
    ]}


def comm_summary():
    link = {
        "link_transfer_us": 40.0,
        "link_rtt_us": 60.0,
        "link_total_us": 100.0,
        "bandwidth_gbps": 8.0,
        "bandwidth_source": "measured run X",
        "rtt_us": 10.0,
    }
    return {"phases": [
        {
            "phase": "prefill",
            "context_length": 1024,
            "handling_total_us": 250.0,
            "link_model": dict(link, note="model term"),
            "comm_total_us": 350.0,
        },
        {
            "phase": "decode",
            "context_length": 1024,
            "handling_total_us": 30.0,
            "link_model": dict(link, link_transfer_us=4.0, link_total_us=64.0),
            "comm_total_us": 94.0,
        },
    ]}


class ComposeSplitTest(unittest.TestCase):
    def test_rows_sum_components_and_flag_composition(self):
        rows = compose_split_rows(tee_aggregates(), gpu_aggregates(), comm_summary())
        self.assertEqual(len(rows), 2)
        by_phase = {row["phase"]: row for row in rows}

        prefill = by_phase["prefill"]
        self.assertEqual(prefill["tee_side_us"], 600.0)
        self.assertEqual(prefill["gpu_side_us"], 1500.0)
        self.assertEqual(prefill["comm_total_us"], 350.0)
        self.assertEqual(prefill["composed_total_us"], 2450.0)
        self.assertEqual(prefill["composition"], COMPOSITION_LABEL)

        decode = by_phase["decode_steady"]
        self.assertEqual(decode["tee_side_us"], 35.0)
        self.assertEqual(decode["gpu_side_us"], 55.0)
        self.assertEqual(decode["composed_total_us"], 35.0 + 55.0 + 94.0)

    def test_model_mismatch_rejected(self):
        bad_gpu = {"summaries": [
            dict(row, model="Other-model") for row in gpu_aggregates()["summaries"]
        ]}
        with self.assertRaises(ValueError):
            compose_split_rows(tee_aggregates(), bad_gpu, comm_summary())

    def test_missing_component_skips_row(self):
        tee = tee_aggregates()
        tee["summaries"] = [
            row for row in tee["summaries"]
            if not (row["phase"] == "decode_steady" and row["summary"] == "finalize")
        ]
        rows = compose_split_rows(tee, gpu_aggregates(), comm_summary())
        self.assertEqual([row["phase"] for row in rows], ["prefill"])

    def test_cli_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tee_path = Path(tmp) / "tee.json"
            gpu_path = Path(tmp) / "gpu.json"
            comm_path = Path(tmp) / "comm.json"
            tee_path.write_text(json.dumps(tee_aggregates()))
            gpu_path.write_text(json.dumps(gpu_aggregates()))
            comm_path.write_text(json.dumps(comm_summary()))
            output = Path(tmp) / "out" / "composition"
            status = main([
                "--tee-aggregates", str(tee_path),
                "--gpu-aggregates", str(gpu_path),
                "--comm-summary", str(comm_path),
                "--output", str(output),
            ])
            self.assertEqual(status, 0)
            payload = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(payload["composition"], COMPOSITION_LABEL)
            self.assertEqual(len(payload["rows"]), 2)
            self.assertTrue(output.with_suffix(".csv").exists())


if __name__ == "__main__":
    unittest.main()
