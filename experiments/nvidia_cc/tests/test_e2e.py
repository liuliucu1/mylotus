import argparse
import threading
import unittest

from experiments.nvidia_cc.e2e import (
    E2ERecord,
    NvmlPeakSampler,
    parse_sse_data,
    streamed_token_times,
    summarize_tpot,
    timing_from_arrivals,
)
from experiments.nvidia_cc.run_e2e_bench import request_payload


class StreamingTest(unittest.TestCase):
    def test_sse_and_arrival_timestamps_skip_role_only_chunks(self):
        lines = [
            b"event: message\n",
            b'data: {"choices":[{"text":""}]}\n',
            b'data: {"choices":[{"text":"ab","logprobs":{"tokens":["a","b"]}}]}\n',
            b'data: {"choices":[{"text":"b"}]}\n',
            b"data: [DONE]\n",
        ]
        times = iter([1200, 1700])
        arrivals = streamed_token_times(
            parse_sse_data(lines), 1000, clock_ns=lambda: next(times)
        )
        self.assertEqual(arrivals, [1200, 1200, 1700])
        timing = timing_from_arrivals(1000, 2000, arrivals)
        self.assertEqual(timing["ttft_us"], 0.2)
        self.assertEqual(timing["tpot_us"], [0.0, 0.5])

    def test_prompt_is_token_ids_and_eos_is_disabled(self):
        args = argparse.Namespace(
            served_model="qwen", max_tokens=128,
        )
        payload = request_payload(args, [3, 4, 5]).decode("utf-8")
        self.assertIn('"prompt":[3,4,5]', payload)
        self.assertIn('"temperature":0', payload)
        self.assertIn('"ignore_eos":true', payload)


class E2ERecordTest(unittest.TestCase):
    def make_record(self, **overrides):
        values = dict(
            run_id="run", hardware="h20_cc", cc_state="ON", mode="lotus",
            backend="vllm_openai_streaming", model="qwen", model_revision="rev",
            dtype="fp16", context_length=1024, input_hash="hash",
            request_index=0, generated_tokens=3, ttft_us=10.0,
            tpot_us=[2.0, 4.0], total_time_us=20.0,
            nvml_peak_per_gpu_bytes={"GPU-a": 100, "GPU-b": 120},
            nvml_peak_sum_bytes=220, nvml_peak_max_rank_bytes=120,
        )
        values.update(overrides)
        return E2ERecord(**values)

    def test_memory_derivations_and_tpot_count(self):
        self.make_record().validate()
        with self.assertRaisesRegex(ValueError, "sum derivation"):
            self.make_record(nvml_peak_sum_bytes=219).validate()
        with self.assertRaisesRegex(ValueError, "TPOT sample count"):
            self.make_record(tpot_us=[2.0]).validate()

    def test_tpot_summary(self):
        record = self.make_record(tpot_us=[1.0, 9.0])
        summary = summarize_tpot([record])
        self.assertEqual(summary["median_us"], 5.0)
        self.assertEqual(summary["p95_us"], 9.0)


class NvmlSamplerTest(unittest.TestCase):
    def test_peak_sampler_retains_per_gpu_maxima(self):
        samples = iter([
            {"GPU-a": 100, "GPU-b": 50},
            {"GPU-a": 80, "GPU-b": 120},
            {"GPU-a": 90, "GPU-b": 110},
        ])
        done = threading.Event()
        calls = 0

        def query():
            nonlocal calls
            calls += 1
            if calls >= 3:
                done.set()
            try:
                return next(samples)
            except StopIteration:
                return {"GPU-a": 90, "GPU-b": 110}

        sampler = NvmlPeakSampler(interval_seconds=0.0001, query=query)
        with sampler:
            self.assertTrue(done.wait(1.0))
        self.assertEqual(sampler.peaks["GPU-a"], 100)
        self.assertEqual(sampler.peaks["GPU-b"], 120)


if __name__ == "__main__":
    unittest.main()
