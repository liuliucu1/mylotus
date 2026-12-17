import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from experiments.nvidia_cc.environment import (
    CommandEvidence,
    PreflightError,
    collect_preflight,
    parse_cc_state,
    parse_compute_processes,
    parse_ready_state,
    probe_python_environment,
    require_preflight,
    write_report,
)


GPU_QUERY = (
    "NVIDIA H20, GPU-1234, 97871, 97000, 610.43.02, 400.00, 1980, 2600\n"
)


def evidence(argv, stdout="", returncode=0, stderr=""):
    return CommandEvidence(list(argv), returncode, stdout, stderr)


def python_probe():
    return {
        "torch_version": "2.6.0",
        "torch_cuda_version": "12.4",
        "torch_cuda_available": True,
        "torch_cuda_device_count": 1,
        "transformers_version": "4.53.0",
        "vllm_version": None,
    }


def python_probe_two_gpus():
    result = python_probe()
    result["torch_cuda_device_count"] = 2
    return result


class FakeRunner:
    def __init__(self, values):
        self.values = values

    def __call__(self, argv):
        text = " ".join(argv)
        if "--query-gpu" in text:
            return evidence(argv, self.values.get("gpu", GPU_QUERY))
        if "--query-compute-apps" in text:
            return evidence(argv, self.values.get("processes", ""))
        if "-grs" in text:
            return evidence(argv, self.values.get("ready", "Ready state : Ready\n"))
        if "-f" in text:
            return evidence(argv, self.values.get("cc", "CC status : ON\n"))
        raise AssertionError("unexpected command %r" % (argv,))


class ParserTest(unittest.TestCase):
    def test_cc_and_ready_variants(self):
        self.assertEqual(parse_cc_state("CC status : ON\n"), "ON")
        self.assertEqual(parse_cc_state("  CC Mode: Enabled\n"), "ENABLED")
        self.assertEqual(parse_ready_state("Ready state : 1\n"), "1")
        self.assertEqual(
            parse_ready_state(
                "Confidential Compute GPUs Ready state: ready\n"
            ),
            "READY",
        )
        self.assertEqual(
            parse_ready_state(
                "\nConfidential Compute GPUs Ready state: not-ready\n"
            ),
            "NOT_READY",
        )
        self.assertIsNone(parse_cc_state("unrelated"))

    def test_process_parser(self):
        self.assertEqual(parse_compute_processes("No running processes found"), [])
        self.assertEqual(
            parse_compute_processes("123, python, 4096\n"),
            [{"pid": "123", "name": "python", "used_memory": "4096"}],
        )


class PreflightTest(unittest.TestCase):
    def test_cpu_only_torch_does_not_claim_a_cuda_version(self):
        class FakeCuda:
            @staticmethod
            def is_available():
                return False

            @staticmethod
            def device_count():
                return 0

        class FakeVersion:
            cuda = None

        class FakeTorch:
            __version__ = "2.8.0"
            version = FakeVersion()
            cuda = FakeCuda()

        with patch.dict("sys.modules", {"torch": FakeTorch()}):
            result = probe_python_environment()
        self.assertIsNone(result["torch_cuda_version"])

    def test_h20_cc_passes_only_with_all_evidence(self):
        report = collect_preflight(
            "h20_cc",
            runner=FakeRunner({}),
            file_exists=lambda path: path == "/dev/tdx_guest",
            read_text=lambda path: "flags: tdx_guest avx2",
            python_probe=python_probe,
        )
        self.assertTrue(report.passed, report.errors)
        self.assertTrue(all(report.checks.values()))
        self.assertEqual(report.environment["gpu_uuid"], "GPU-1234")

    def test_cc_off_fails_closed(self):
        report = collect_preflight(
            "h20_cc",
            runner=FakeRunner({"cc": "CC status : OFF\n"}),
            file_exists=lambda path: True,
            read_text=lambda path: "tdx_guest",
            python_probe=python_probe,
        )
        self.assertFalse(report.passed)
        with self.assertRaisesRegex(PreflightError, "not proven ON"):
            require_preflight(report)

    def test_busy_gpu_fails(self):
        report = collect_preflight(
            "h20_cc",
            runner=FakeRunner({"processes": "123, python, 4096\n"}),
            file_exists=lambda path: True,
            read_text=lambda path: "tdx_guest",
            python_probe=python_probe,
        )
        self.assertFalse(report.checks["gpu_idle"])
        self.assertIn("unrelated GPU compute processes are active", report.errors)

    def test_wrong_gpu_and_missing_tdx_fail(self):
        report = collect_preflight(
            "h20_cc",
            runner=FakeRunner(
                {
                    "gpu": "NVIDIA A40, GPU-x, 46068, 45000, 550.0, 300, 1700, 2400\n"
                }
            ),
            file_exists=lambda path: False,
            read_text=lambda path: "flags: avx2",
            python_probe=python_probe,
        )
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["expected_gpu_model"])
        self.assertFalse(report.checks["tdx_device"])
        self.assertFalse(report.checks["tdx_cpu_flag"])

    def test_a40_marks_cc_and_tdx_not_applicable(self):
        report = collect_preflight(
            "a40",
            runner=FakeRunner(
                {
                    "gpu": "NVIDIA A40, GPU-a40, 46068, 45000, 550.0, 300, 1700, 2400\n"
                }
            ),
            python_probe=python_probe,
        )
        self.assertTrue(report.passed, report.errors)
        self.assertEqual(report.environment["cc_state"], "off")
        self.assertEqual(report.environment["tdx_device"], "not_applicable")

    def test_multi_gpu_a40_requires_explicit_matching_count(self):
        two_gpus = (
            "NVIDIA A40, GPU-a, 46068, 45000, 550.0, 300, 1700, 2400\n"
            "NVIDIA A40, GPU-b, 46068, 45000, 550.0, 300, 1700, 2400\n"
        )
        report = collect_preflight(
            "a40", runner=FakeRunner({"gpu": two_gpus}),
            python_probe=python_probe_two_gpus, expected_gpu_count=2,
        )
        self.assertTrue(report.passed, report.errors)
        self.assertEqual(len(report.environment["gpus"]), 2)

    def test_unexpected_gpu_count_fails_closed(self):
        report = collect_preflight(
            "a40", runner=FakeRunner({
                "gpu": GPU_QUERY.replace("H20", "A40") * 2,
            }), python_probe=python_probe_two_gpus,
        )
        self.assertFalse(report.checks["gpu_count"])

    def test_report_is_written_even_for_failure(self):
        report = collect_preflight(
            "h20_cc",
            runner=FakeRunner({"ready": "Ready state : Not Ready\n"}),
            file_exists=lambda path: True,
            read_text=lambda path: "tdx_guest",
            python_probe=python_probe,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preflight.json"
            write_report(str(path), report)
            self.assertTrue(path.exists())
            self.assertIn('"passed":false', path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
