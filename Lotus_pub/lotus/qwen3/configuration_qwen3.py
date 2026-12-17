# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen3 model configuration"""

try:
    from transformers.configuration_utils import PreTrainedConfig
except ImportError:
    from transformers import PretrainedConfig as PreTrainedConfig

try:
    from transformers.configuration_utils import layer_type_validation
except ImportError:
    def layer_type_validation(func):
        return func

try:
    from transformers.modeling_rope_utils import RopeParameters, RotaryEmbeddingConfigMixin
except ImportError:
    RopeParameters = None
    class RotaryEmbeddingConfigMixin:
        pass

from transformers.utils import logging


logger = logging.get_logger(__name__)


class Qwen3Config(PreTrainedConfig, RotaryEmbeddingConfigMixin):
    r"""
    Configuration class for Qwen3 model.

    Args:
        vocab_size (`int`, defaults to 151936): Vocabulary size.
        hidden_size (`int`, defaults to 4096): Hidden dimension.
        intermediate_size (`int`, defaults to 22016): MLP intermediate dimension.
        num_hidden_layers (`int`, defaults to 32): Number of transformer layers.
        num_attention_heads (`int`, defaults to 32): Number of attention heads.
        num_key_value_heads (`int`, defaults to 32): Number of KV heads (GQA).
        head_dim (`int`, defaults to 128): Attention head dimension.
        hidden_act (`str`, defaults to "silu"): Activation function.
        max_position_embeddings (`int`, defaults to 32768): Maximum sequence length.
        rms_norm_eps (`float`, defaults to 1e-6): RMSNorm epsilon.
        rope_parameters: RoPE configuration parameters.
        attention_bias (`bool`, defaults to False): Use bias in QKV/O projections.
        use_sliding_window (`bool`, defaults to False): Enable sliding window attention.
        sliding_window (`int`, defaults to 4096): Sliding window size.
        max_window_layers (`int`, defaults to 28): Layers using full attention.
        layer_types (`list[str]`): Per-layer attention type.
        attention_dropout (`float`, defaults to 0.0): Attention dropout rate.
    """

    model_type = "qwen3"
    keys_to_ignore_at_inference = ["past_key_values"]

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size: int | None = 151936,
        hidden_size: int | None = 4096,
        intermediate_size: int | None = 22016,
        num_hidden_layers: int | None = 32,
        num_attention_heads: int | None = 32,
        num_key_value_heads: int | None = 32,
        head_dim: int | None = 128,
        hidden_act: str | None = "silu",
        max_position_embeddings: int | None = 32768,
        initializer_range: float | None = 0.02,
        rms_norm_eps: int | None = 1e-6,
        use_cache: bool | None = True,
        tie_word_embeddings: bool | None = False,
        rope_parameters: RopeParameters | dict[str, RopeParameters] | None = None,
        attention_bias: bool | None = False,
        use_sliding_window: bool | None = False,
        sliding_window: int | None = 4096,
        max_window_layers: int | None = 28,
        layer_types: list[str] | None = None,
        attention_dropout: float | None = 0.0,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if self.use_sliding_window else None
        self.max_window_layers = max_window_layers

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        self.layer_types = layer_types
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention"
                if self.sliding_window is not None and i >= self.max_window_layers
                else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        layer_type_validation(self.layer_types, self.num_hidden_layers)

        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        self.rope_parameters = rope_parameters

        super().__init__(**kwargs)


__all__ = ["Qwen3Config"]
