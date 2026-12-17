"""Stable operator names and non-overlapping summary definitions."""

from typing import Dict, FrozenSet, Tuple


SCHEMA_VERSION = "1.1.0"

PHASES: FrozenSet[str] = frozenset(
    {
        "model_load",
        "prefill",
        "decode_first",
        "decode_steady",
        "request_total",
    }
)

PASSES: FrozenSet[str] = frozenset({"timing", "memory", "end_to_end"})

OPERATOR_GROUPS: Dict[str, Tuple[str, ...]] = {
    "init_request": (
        "beta_generate",
        "sequence_permutation_generate",
        "qk_scale_generate",
        "qk_gamma_encrypt",
        "embedding",
        "layer0",
        "initial_feature_permutation",
        "initial_mask_add",
    ),
    "attention": (
        "next_layer_residual",
        "next_layer_mask_remove",
        "next_layer_inverse_sequence",
        "rmsnorm_attn",
        "qkv_projection",
        "qk_rmsnorm",
        "rope",
        "kv_cache_update",
        "attention",
        "output_projection",
        "attention_residual",
    ),
    "mlp": (
        "rmsnorm_mlp",
        "sequence_gather_mlp",
        "mask_add_mlp",
        "mlp_gate_up",
        "mlp_activation",
        "mlp_down",
    ),
    "finalize": (
        "final_residual",
        "final_mask_remove",
        "final_inverse_sequence",
        "final_inverse_feature",
        "final_rmsnorm",
        "lm_head",
        "token_select",
    ),
}

LEAF_OPERATORS: FrozenSet[str] = frozenset(
    operator
    for operators in OPERATOR_GROUPS.values()
    for operator in operators
)

# These definitions contain leaf operators only. Aggregators may sum a
# function summary without risking parent/child double counting.
FUNCTION_SUMMARIES: Dict[str, Tuple[str, ...]] = {
    "init_request": OPERATOR_GROUPS["init_request"],
    "rmsnorm_attn_v4": (
        "next_layer_residual",
        "next_layer_mask_remove",
        "next_layer_inverse_sequence",
        "rmsnorm_attn",
    ),
    "attention_total": (
        "qkv_projection",
        "qk_rmsnorm",
        "rope",
        "kv_cache_update",
        "attention",
        "output_projection",
        "attention_residual",
    ),
    "tee_mlp_with_residual": (
        "rmsnorm_mlp",
        "sequence_gather_mlp",
        "mask_add_mlp",
    ),
    "mlp_total": (
        "mlp_gate_up",
        "mlp_activation",
        "mlp_down",
    ),
    "finalize": OPERATOR_GROUPS["finalize"],
    "lotus_security_ops_total": (
        "beta_generate",
        "sequence_permutation_generate",
        "qk_scale_generate",
        "qk_gamma_encrypt",
        "initial_feature_permutation",
        "initial_mask_add",
        "next_layer_mask_remove",
        "next_layer_inverse_sequence",
        "rmsnorm_attn",
        "rmsnorm_mlp",
        "sequence_gather_mlp",
        "mask_add_mlp",
        "final_mask_remove",
        "final_inverse_sequence",
        "final_inverse_feature",
        "final_rmsnorm",
    ),
    "lotus_security_extra_total": (
        "beta_generate",
        "sequence_permutation_generate",
        "qk_scale_generate",
        "qk_gamma_encrypt",
        "initial_feature_permutation",
        "initial_mask_add",
        "next_layer_mask_remove",
        "next_layer_inverse_sequence",
        "sequence_gather_mlp",
        "mask_add_mlp",
        "final_mask_remove",
        "final_inverse_sequence",
        "final_inverse_feature",
    ),
    "model_compute_total": (
        "embedding",
        "layer0",
        "rmsnorm_attn",
        "qkv_projection",
        "qk_rmsnorm",
        "rope",
        "kv_cache_update",
        "attention",
        "output_projection",
        "attention_residual",
        "rmsnorm_mlp",
        "mlp_gate_up",
        "mlp_activation",
        "mlp_down",
        "next_layer_residual",
        "final_residual",
        "final_rmsnorm",
        "lm_head",
        "token_select",
    ),
}


def validate_taxonomy() -> None:
    """Raise when a summary references a non-leaf or groups overlap."""
    flattened = [op for group in OPERATOR_GROUPS.values() for op in group]
    if len(flattened) != len(set(flattened)):
        raise ValueError("operator groups contain duplicate leaf names")
    unknown = {
        op
        for members in FUNCTION_SUMMARIES.values()
        for op in members
        if op not in LEAF_OPERATORS
    }
    if unknown:
        raise ValueError("summaries contain unknown operators: %s" % sorted(unknown))


validate_taxonomy()
