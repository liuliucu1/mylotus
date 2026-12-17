import json
import socket
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover - test envs always have torch
    torch = None

from experiments.nvidia_cc.comm_bench import (
    bench_loopback,
    build_transfer_plan,
    estimate_link_us,
    plan_messages,
    summarize_loopback,
)
from tensor_rpc import (
    HEADER_SIZE,
    RpcByteStats,
    recv_msg,
    send_msg,
    serialize,
    set_rpc_stats,
)


SMALL = dict(
    hidden_size=16,
    num_hidden_layers=3,
    vocab_size=100,
    dtype="float16",
    logits_to_keep=1,
)


class TransferPlanTest(unittest.TestCase):
    def test_paper_payload_counts_only_fused_block_activations(self):
        plan = build_transfer_plan(phase="prefill", seq_len=8, kv_len=8, **SMALL)
        counts = plan.paper_payload(4)
        actual = sum(s.payload_bytes for s in plan.specs if (s.name.startswith("layer") and "_gamma_" not in s.name)
                     or s.name in {"init_h_enc", "finalize_h_enc"})
        self.assertEqual(counts["boundary_bytes"] + counts["initial_state_roundtrip_bytes"], actual)
        self.assertEqual(counts["standalone_mask_and_index_bytes"], 0)
        self.assertEqual(counts["ring_reduce_sent_per_rank_bytes"], 4*2*8*16*2*3/4)
        self.assertEqual(plan.paper_payload()["ring_reduce_sent_per_rank_bytes"], 0)

    def test_prefill_bytes_hand_computed(self):
        plan = build_transfer_plan(phase="prefill", seq_len=8, kv_len=8, **SMALL)
        # token_ids 64 + position_ids 64 + mask 8*8*2=128
        # + 2 layers * 5 hidden tensors * 8*16*2=256 -> 2560
        # + finalize_h_enc 256 + logits 1*1*100*4=400 + init_h_enc 256
        # + 2 layers * 2 gamma * 16*2=32 -> 128
        self.assertEqual(plan.payload_bytes(), 3856)
        self.assertEqual(plan.gpu_layers, 2)
        self.assertEqual(plan.rpc_calls_per_forward, 6)
        self.assertEqual(
            plan.wire_bytes(),
            plan.serialized_bytes() + 12 * HEADER_SIZE,
        )

    def test_decode_bytes_exclude_request_once_gamma(self):
        plan = build_transfer_plan(phase="decode", seq_len=1, kv_len=10, **SMALL)
        # token_ids 8 + position_ids 8 + mask 1*1*1*10*2=20
        # + 2 layers * 5 hidden tensors * 16*2=160 -> 320
        # + finalize_h_enc 32 + logits 400 + init_h_enc 32
        self.assertEqual(plan.payload_bytes(), 820)
        scopes = {spec.scope for spec in plan.specs}
        self.assertEqual(scopes, {"per_forward"})

    def test_plan_round_trip_dict(self):
        plan = build_transfer_plan(phase="prefill", seq_len=8, kv_len=8, **SMALL)
        payload = plan.to_dict()
        self.assertEqual(payload["payload_bytes"], plan.payload_bytes())
        self.assertEqual(len(payload["transfers"]), len(plan.specs))
        json.dumps(payload)  # must be JSON-serializable

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            build_transfer_plan(phase="decode", seq_len=2, kv_len=8, **SMALL)
        with self.assertRaises(ValueError):
            build_transfer_plan(
                phase="prefill", seq_len=8, kv_len=8, dtype="float32", **{
                    key: value for key, value in SMALL.items() if key != "dtype"
                }
            )


class LinkModelTest(unittest.TestCase):
    def test_link_estimate(self):
        plan = build_transfer_plan(phase="decode", seq_len=1, kv_len=10, **SMALL)
        link = estimate_link_us(plan, bandwidth_gbps=8.0, rtt_us=10.0)
        expected_transfer = plan.wire_bytes() * 8.0 / (8.0 * 1e3)
        self.assertAlmostEqual(link["link_transfer_us"], expected_transfer)
        self.assertAlmostEqual(link["link_rtt_us"], 60.0)
        self.assertAlmostEqual(
            link["link_total_us"], expected_transfer + 60.0
        )

    def test_link_rejects_bad_bandwidth(self):
        plan = build_transfer_plan(phase="decode", seq_len=1, kv_len=10, **SMALL)
        with self.assertRaises(ValueError):
            estimate_link_us(plan, bandwidth_gbps=0.0)


class MessageGroupingTest(unittest.TestCase):
    def test_messages_match_rpc_call_count(self):
        plan = build_transfer_plan(phase="prefill", seq_len=8, kv_len=8, **SMALL)
        messages = plan_messages(plan)
        self.assertEqual(len(messages), 2 * plan.rpc_calls_per_forward)
        # Every spec appears exactly once across all messages.
        seen = [spec.name for message in messages for spec in message.specs]
        self.assertEqual(sorted(seen), sorted(spec.name for spec in plan.specs))
        self.assertEqual(
            sum(message.payload_bytes for message in messages),
            plan.payload_bytes(),
        )

    def test_residual_transfer_keeps_existing_keys(self):
        plan = build_transfer_plan(phase="prefill", seq_len=8, kv_len=8, **SMALL)
        messages = plan_messages(plan)
        self.assertEqual(
            [[s.name for s in m.specs] for m in messages[2:6]],
            [["layer1_h_enc"], ["layer1_h_norm_perm", "layer1_r_mlp"],
             ["layer1_attn_out"], ["layer1_h_norm_mlp"]],
        )

    def test_decode_init_response_has_no_gamma(self):
        plan = build_transfer_plan(phase="decode", seq_len=1, kv_len=10, **SMALL)
        messages = plan_messages(plan)
        init_response = next(
            message
            for message in messages
            if message.call == "init_request"
            and message.direction == "tee_to_gpu"
        )
        self.assertEqual([spec.name for spec in init_response.specs], ["init_h_enc"])


@unittest.skipUnless(torch is not None, "torch required")
class SerializedByteModelTest(unittest.TestCase):
    def test_serialized_bytes_match_real_serializer(self):
        plan = build_transfer_plan(phase="prefill", seq_len=4, kv_len=4, **SMALL)
        tensors = {}
        for spec in plan.specs:
            if spec.dtype == "int64":
                tensors[spec.name] = torch.zeros(spec.shape, dtype=torch.int64)
            else:
                tensors[spec.name] = torch.zeros(
                    spec.shape, dtype=getattr(torch, spec.dtype)
                )
        for message in plan_messages(plan):
            payload = tuple(tensors[spec.name] for spec in message.specs)
            self.assertEqual(
                message.serialized_bytes, len(serialize(payload)),
                "message %r|%r" % (message.call, message.direction),
            )


@unittest.skipUnless(torch is not None, "torch required")
class LoopbackBenchTest(unittest.TestCase):
    def test_loopback_roundtrip_and_accounting(self):
        plan = build_transfer_plan(phase="decode", seq_len=1, kv_len=4, **SMALL)
        samples, wire_stats = bench_loopback(plan, repeats=2, device="cpu")
        message_count = 2 * plan.rpc_calls_per_forward
        self.assertEqual(len(samples), 2 * message_count)
        for sample in samples:
            self.assertGreaterEqual(sample.serialize_us, 0.0)
            self.assertGreaterEqual(sample.socket_send_us, 0.0)
            self.assertGreaterEqual(sample.deserialize_us, 0.0)
        self.assertEqual(wire_stats["tx_messages"], 2 * message_count)
        self.assertEqual(wire_stats["tx_bytes"], plan.wire_bytes() * 2)

    def test_summarize_medians(self):
        plan = build_transfer_plan(phase="decode", seq_len=1, kv_len=4, **SMALL)
        samples, _ = bench_loopback(plan, repeats=3, device="cpu")
        medians = summarize_loopback(samples)
        expected_keys = {
            "%s|%s" % (message.call, message.direction)
            for message in plan_messages(plan)
        }
        self.assertEqual(set(medians), expected_keys)
        for row in medians.values():
            self.assertEqual(row["repetitions"], 3)
            self.assertGreater(row["handling_median_us"], 0.0)


class RpcByteStatsTest(unittest.TestCase):
    def test_stats_count_framed_wire_bytes(self):
        left, right = socket.socketpair()
        stats = RpcByteStats()
        previous = set_rpc_stats(stats)
        try:
            payload = serialize({"probe": 1})
            send_msg(left, payload)
            received = recv_msg(right)
        finally:
            set_rpc_stats(previous)
            left.close()
            right.close()
        self.assertEqual(received, payload)
        snapshot = stats.snapshot()
        self.assertEqual(snapshot["tx_messages"], 1)
        self.assertEqual(snapshot["rx_messages"], 1)
        self.assertEqual(snapshot["tx_bytes"], HEADER_SIZE + len(payload))
        self.assertEqual(snapshot["rx_bytes"], HEADER_SIZE + len(payload))

    def test_stats_disabled_by_default(self):
        self.assertIsNone(set_rpc_stats(None))


if __name__ == "__main__":
    unittest.main()
