import unittest

from experiments.nvidia_cc.collectors import (
    CudaEventCollector,
    CudaMemoryCollector,
)


class FakeStream:
    def __init__(self, stream_id=91):
        self.cuda_stream = stream_id


class FakeEvent:
    def __init__(self, cuda, enable_timing):
        self.cuda = cuda
        self.enable_timing = enable_timing
        self.recorded_stream = None
        self.event_index = len(cuda.events)
        cuda.events.append(self)

    def record(self, stream):
        self.recorded_stream = stream.cuda_stream
        self.cuda.record_calls += 1

    def elapsed_time(self, end_event):
        self.cuda.elapsed_calls += 1
        return end_event.event_index - self.event_index + 0.25


class FakeCuda:
    def __init__(self):
        self.stream = FakeStream()
        self.events = []
        self.record_calls = 0
        self.elapsed_calls = 0
        self.synchronize_calls = 0
        self.reset_calls = 0
        self.memory_snapshots = []
        self.current_memory = None

    def current_device(self):
        return 0

    def current_stream(self, device):
        if device != 0:
            raise AssertionError("unexpected device")
        return self.stream

    def Event(self, enable_timing):
        return FakeEvent(self, enable_timing)

    def synchronize(self, device):
        if device != 0:
            raise AssertionError("unexpected device")
        self.synchronize_calls += 1
        if self.memory_snapshots:
            self.current_memory = self.memory_snapshots.pop(0)

    def reset_peak_memory_stats(self, device):
        self.reset_calls += 1

    def memory_allocated(self, device):
        return self.current_memory["allocated"]

    def memory_reserved(self, device):
        return self.current_memory["reserved"]

    def max_memory_allocated(self, device):
        return self.current_memory["peak_allocated"]

    def max_memory_reserved(self, device):
        return self.current_memory["peak_reserved"]


class FakeTorch:
    def __init__(self):
        self.cuda = FakeCuda()


class EventCollectorTest(unittest.TestCase):
    def test_events_defer_synchronization_until_flush(self):
        torch = FakeTorch()
        collector = CudaEventCollector(torch_module=torch)
        with collector.measure("qkv_projection", layer_id=1):
            pass
        with collector.measure("rope", layer_id=1):
            pass
        self.assertEqual(torch.cuda.synchronize_calls, 0)
        self.assertEqual(collector.pending_count, 2)

        samples = collector.flush()
        self.assertEqual(torch.cuda.synchronize_calls, 1)
        self.assertEqual([sample.call_index for sample in samples], [0, 1])
        self.assertEqual([sample.operator for sample in samples], ["qkv_projection", "rope"])
        self.assertEqual(samples[0].stream_id, 91)
        self.assertAlmostEqual(samples[0].cuda_time_us, 1250.0)
        self.assertEqual(collector.pending_count, 0)

    def test_double_end_is_rejected(self):
        torch = FakeTorch()
        collector = CudaEventCollector(torch_module=torch)
        token = collector.begin("attention", layer_id=1)
        collector.end(token)
        with self.assertRaisesRegex(RuntimeError, "already ended"):
            collector.end(token)

    def test_different_end_stream_is_rejected(self):
        torch = FakeTorch()
        collector = CudaEventCollector(torch_module=torch)
        token = collector.begin("attention", layer_id=1)
        torch.cuda.stream = FakeStream(stream_id=92)
        with self.assertRaisesRegex(RuntimeError, "different CUDA stream"):
            collector.end(token)


class MemoryCollectorTest(unittest.TestCase):
    def test_memory_sample_derives_peak_net_and_resident_values(self):
        torch = FakeTorch()
        torch.cuda.memory_snapshots = [
            {
                "allocated": 100,
                "reserved": 200,
                "peak_allocated": 100,
                "peak_reserved": 200,
            },
            {
                "allocated": 130,
                "reserved": 240,
                "peak_allocated": 180,
                "peak_reserved": 260,
            },
        ]
        collector = CudaMemoryCollector(
            torch_module=torch,
            model_baseline_allocated_bytes=80,
        )
        token = collector.begin("mlp_gate_up", layer_id=2)
        sample = collector.end(token)

        self.assertEqual(torch.cuda.synchronize_calls, 2)
        self.assertEqual(torch.cuda.reset_calls, 1)
        self.assertEqual(sample.temporary_peak_bytes, 80)
        self.assertEqual(sample.net_allocated_bytes, 30)
        self.assertEqual(sample.resident_delta_bytes, 50)
        self.assertEqual(sample.peak_reserved_bytes, 260)

    def test_memory_context_does_not_emit_on_failure(self):
        torch = FakeTorch()
        torch.cuda.memory_snapshots = [
            {
                "allocated": 100,
                "reserved": 200,
                "peak_allocated": 100,
                "peak_reserved": 200,
            }
        ]
        collector = CudaMemoryCollector(
            torch_module=torch,
            model_baseline_allocated_bytes=80,
        )
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with collector.measure("mlp_down", layer_id=2):
                raise RuntimeError("boom")
        self.assertEqual(collector.samples, [])


if __name__ == "__main__":
    unittest.main()
