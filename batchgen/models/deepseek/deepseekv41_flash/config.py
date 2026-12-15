# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #

"""DeepSeek-V4.1-Flash-1214 checkpoint schema and BatchGen configuration."""

import json
from copy import deepcopy
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from batchgen.config.model_config import BaseModelConfig

from .vision import IMAGE_TOKEN_ID, VisionConfig


@dataclass
class _TextFields:
    """Keep the HF text fields flat for BatchGen's model interfaces."""

    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    hidden_act: str = "silu"
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20
    attention_bias: bool = False
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    use_cache: bool = True
    tie_word_embeddings: bool = False

    max_position_embeddings: int = 1048576
    rope_theta: int = 10000
    rope_scaling: dict[str, Any] = field(
        default_factory=lambda: {
            "rope_type": "yarn",
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 65536,
        }
    )

    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5

    sliding_window: int = 128
    # Two local layers, 18 compressed, 20 uncompressed and three DSpark layers.
    compress_ratios: list[int] = field(
        default_factory=lambda: [0, 0] + [2] * 18 + [1] * 20 + [0] * 3
    )
    compress_rope_theta: int = 160000
    kv_source_layer_ids: list[int] = field(default_factory=lambda: [2, 8, 14, 20])
    index_source_layer_ids: list[int] = field(
        default_factory=lambda: [2, 8, 14, 20, 24, 28, 32, 36]
    )
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8

    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-06

    engram_layer_ids: list[int] = field(default_factory=lambda: [1, 14])
    engram_num_embeddings: list[int] = field(default_factory=lambda: [384006168, 384016682])
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092

    num_nextn_predict_layers: int = 3
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: list[int] = field(default_factory=lambda: [37, 38, 39])
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3


def _check(name: str, actual: Any, expected: Any) -> None:
    """Check the pinned layout, including element types (True is not a layer ID)."""
    if type(actual) is type(expected):
        if isinstance(expected, dict):
            # Report incompatible supplied fields before missing defaults.
            for key, value in actual.items():
                if key in expected:
                    _check(f"{name}.{key}", value, expected[key])
            for key in expected:
                if key not in actual:
                    raise ValueError(f"Missing {name}.{key}")
            return
        if isinstance(expected, list) and len(actual) == len(expected):
            for index, value in enumerate(expected):
                _check(f"{name}[{index}]", actual[index], value)
            return
        if actual == expected:
            return
    raise ValueError(f"Invalid {name}: expected {expected!r}, got {actual!r}")


@dataclass
class DeepSeekV41FlashConfig(_TextFields, BaseModelConfig):
    """Only the published Flash-1214 topology is supported."""

    model_type: str = "deepseek_v41"
    architectures: list[str] = field(default_factory=lambda: ["DeepseekV41ForCausalLM"])
    dtype: str = "bfloat16"
    transformers_version: str = "5.6.0"
    bos_token_id: int = 0
    eos_token_id: int = 1
    # The tokenizer pads with EOS. The checkpoint records Engram's pad ID instead.
    pad_token_id: int = 1
    image_token_id: int = IMAGE_TOKEN_ID

    attention_type: str = "mla"
    use_attention_sink: bool = True
    compressed_kv_dim: int = 512
    sliding_window_size: int = 128
    num_local_experts: int = 384
    intermediate_size: int = 2304
    initial_context_length: int = 65536
    rope_scaling_factor: float = 16.0
    quantization: str = "fp8"
    quantization_config: dict[str, Any] = field(
        default_factory=lambda: {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        }
    )
    vision_config: dict[str, Any] = field(
        default_factory=lambda: {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": VisionConfig.vision_n_layers,
            "hidden_size": VisionConfig.vision_dim,
            "num_attention_heads": VisionConfig.vision_n_heads,
            "intermediate_size": VisionConfig.vision_inter_dim,
            "patch_size": VisionConfig.vision_patch_size,
            "rope_theta": int(VisionConfig.vision_rope_theta),
            "downsample_ratio": VisionConfig.vision_downsample_ratio,
            "max_image_tokens": 1024,
            "min_pixels": 295936,
            "max_wh_ratio": None,
        }
    )

    def __post_init__(self) -> None:
        # The dataclass defaults are the schema. Check exact schedules as well as
        # shapes so an in-bounds but incompatible source layer cannot slip through.
        for attr in fields(self):
            if attr.name in {
                "_name_or_path",
                "_attn_implementation",
                "phase",
                "transformers_version",
            }:
                continue
            expected = attr.default if attr.default_factory is MISSING else attr.default_factory()
            _check(attr.name, getattr(self, attr.name), expected)

        self.weight_block_size = self.quantization_config["weight_block_size"]
        self.scale_fmt = self.quantization_config["scale_fmt"]
        self.expert_dtype = self.quantization_config["expert_dtype"]
        self.inference_dtype = self.quantization_config["quant_method"]
        self.activation_scheme = self.quantization_config["activation_scheme"]

        # Names used by the upstream inference model and image processor.
        self.dim = self.hidden_size
        self.moe_inter_dim = self.moe_intermediate_size
        self.n_layers = self.num_hidden_layers
        self.n_mtp_layers = self.num_nextn_predict_layers
        self.dspark_n_activated_experts = self.dspark_num_experts_per_tok
        self.n_heads = self.num_attention_heads
        self.n_activated_experts = self.num_experts_per_tok
        self.score_func = self.scoring_func
        self.route_scale = self.routed_scaling_factor
        self.rope_head_dim = self.qk_rope_head_dim
        self.norm_eps = self.rms_norm_eps
        self.window_size = self.sliding_window
        self.kv_source_layers = self.kv_source_layer_ids
        self.index_source_layers = self.index_source_layer_ids
        self.original_seq_len = self.rope_scaling["original_max_position_embeddings"]
        self.rope_factor = self.rope_scaling["factor"]
        self.beta_fast = self.rope_scaling["beta_fast"]
        self.beta_slow = self.rope_scaling["beta_slow"]
        self.candidate_source_layer = self.candidate_source_layer_id
        self.engram_pad_id = self.engram_pad_token_id
        self.vision_n_layers = self.vision_config["num_hidden_layers"]
        self.vision_enabled = self.vision_n_layers > 0
        self.vision_dim = self.vision_config["hidden_size"]
        self.vision_n_heads = self.vision_config["num_attention_heads"]
        self.vision_inter_dim = self.vision_config["intermediate_size"]
        self.vision_patch_size = self.vision_config["patch_size"]
        self.vision_downsample_ratio = self.vision_config["downsample_ratio"]
        self.vision_max_n_token = self.vision_config["max_image_tokens"]
        self.vision_min_pixels = self.vision_config["min_pixels"]
        self.vision_max_wh_ratio = self.vision_config["max_wh_ratio"]
        self.vision_rope_theta = self.vision_config["rope_theta"]

    @property
    def text_config(self) -> dict[str, Any]:
        return {
            "model_type": "deepseek_v41_text",
            **{attr.name: getattr(self, attr.name) for attr in fields(_TextFields)},
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize in checkpoint format, preserving both padding conventions."""
        return deepcopy(
            {
                "architectures": self.architectures,
                "model_type": self.model_type,
                "dtype": self.dtype,
                "transformers_version": self.transformers_version,
                "bos_token_id": self.bos_token_id,
                "eos_token_id": self.eos_token_id,
                "pad_token_id": self.engram_pad_token_id,
                "image_token_id": self.image_token_id,
                "quantization_config": self.quantization_config,
                "text_config": self.text_config,
                "vision_config": self.vision_config,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeepSeekV41FlashConfig":
        """Require nested fields explicitly, without filling missing checkpoint data."""
        template = cls().to_dict()
        del template["transformers_version"]
        _check("config.model_type", data.get("model_type"), template["model_type"])
        _check("config", data, template)
        args = {key: data[key] for key in template if key not in {"text_config", "pad_token_id"}}
        if "transformers_version" in data:
            args["transformers_version"] = data["transformers_version"]
        args.update({attr.name: data["text_config"][attr.name] for attr in fields(_TextFields)})
        return cls(**deepcopy(args))

    @classmethod
    def from_json(cls, path: str) -> "DeepSeekV41FlashConfig":
        with open(path, encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))
