import ast
import re
import unittest
from pathlib import Path

from experiments.nvidia_cc.taxonomy import LEAF_OPERATORS


MODEL_PATH = (
    Path(__file__).parents[3]
    / "Lotus_pub"
    / "lotus"
    / "qwen3"
    / "modeling_qwen3.py"
)


class Qwen3InstrumentationSourceTest(unittest.TestCase):
    def test_lotus_forward_exposes_deterministic_request_seed(self):
        self.assertIn("init_rng_seed: Optional[int] = None", self.source)
        self.assertIn("init_rng_seed=init_rng_seed", self.source)

    @classmethod
    def setUpClass(cls):
        cls.source = MODEL_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source)
        cls.classes = {
            node.name: node
            for node in cls.tree.body
            if isinstance(node, ast.ClassDef)
        }

    def test_every_taxonomy_leaf_has_a_core_instrumentation_site(self):
        found = set(
            re.findall(
                r'_operator_measure\([^,]+,\s*["\']([^"\']+)',
                self.source,
            )
        )
        self.assertEqual(found, set(LEAF_OPERATORS))

    def test_plaintext_and_lotus_classes_expose_profiler_injection(self):
        for class_name in (
            "Qwen3MLP",
            "Qwen3Attention",
            "Qwen3DecoderLayer",
            "Qwen3Model",
            "Qwen3ForCausalLM",
            "TEESecureInferenceV3",
            "SecureQwen3AttentionV3",
            "SecureQwen3DecoderLayerV3",
            "SecureQwen3ForCausalLMV3",
        ):
            methods = {
                node.name
                for node in self.classes[class_name].body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            self.assertIn("set_operator_profiler", methods, class_name)

    def test_measure_helper_has_explicit_no_profiler_fast_path(self):
        helper = next(
            node
            for node in self.tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "_operator_measure"
        )
        helper_source = ast.get_source_segment(self.source, helper)
        self.assertIn('getattr(owner, "_operator_profiler", None)', helper_source)
        self.assertIn("if profiler is None", helper_source)

    def test_qwen3_mlp_preserves_gate_up_activation_down_order(self):
        mlp = self.classes["Qwen3MLP"]
        forward = next(
            node
            for node in mlp.body
            if isinstance(node, ast.FunctionDef) and node.name == "forward"
        )
        body = ast.get_source_segment(self.source, forward)
        labels = re.findall(r'_operator_measure\([^,]+,\s*"([^"]+)"', body)
        self.assertEqual(
            labels,
            [
                "mlp_gate_up",
                "mlp_activation",
                "mlp_gate_up",
                "mlp_activation",
                "mlp_down",
            ],
        )

    def test_plaintext_attention_preserves_projection_norm_order(self):
        attention = self.classes["Qwen3Attention"]
        forward = next(
            node
            for node in attention.body
            if isinstance(node, ast.FunctionDef) and node.name == "forward"
        )
        body = ast.get_source_segment(self.source, forward)
        labels = re.findall(r'_operator_measure\([^,]+,\s*"([^"]+)"', body)
        self.assertEqual(
            labels[:5],
            [
                "qkv_projection",
                "qk_rmsnorm",
                "qkv_projection",
                "qk_rmsnorm",
                "qkv_projection",
            ],
        )

    def test_direct_v4_residual_is_classified_by_final_layer(self):
        secure_layer = self.classes["SecureQwen3DecoderLayerV3"]
        body = ast.get_source_segment(self.source, secure_layer)
        self.assertIn('"final_residual" if self.is_final_layer', body)
        self.assertIn('else "next_layer_residual"', body)


if __name__ == "__main__":
    unittest.main()
