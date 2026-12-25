"""HY4 flash / A12B (HF tencent/Hy4-flash) rich config.

Source of truth: the checkpoint's config.json (text model_type
"hy_v4_flash", text architectures ["HYV4FlashForCausalLM"]; the top level is
a VL wrapper like A49B's).

Structural differences from A49B (hy_v4) — the reason this is a separate
registry identity with NO family fallback:
- Mixed 42-layer stack: 12 "deepseek_sparse_attention" / 30
  "sliding_attention" (SWA layers are also MLA, shared latent cache).
- COMPRESSED indexer (compress_ratio 4, gated key pooling, group_topk 512)
  instead of A49B's full per-token indexer; indexer_types is all "full"
  (no cross-layer shared-buffer scheme).
- Engram: token-id n-gram lookup embeddings on layers [2, 12, 22, 32] with
  per-layer-head PRIME vocab sizes and config-pinned hash seeds.
- Per-layer-TYPE rope: DSA theta 1e7, SWA theta 1e4 (both MRoPE
  [12,10,10] interleaved) — A49B is uniform 1e7.
- Router scale 3.998 (A49B 2.827); 512 experts top-16; sandwich_norm.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

from batchgen.config.model_config import BaseModelConfig

from .vision import HyV4FlashVisionConfig

logger = logging.getLogger(__name__)

_HANDLED_IDENTITY_KEYS = {"model_type", "architectures"}

# Non-null in a real checkpoint text config; absent means truncated/wrong
# config.json — fail loud, never backfill defaults.
_REQUIRED_HF_KEYS = (
    "num_hidden_layers",
    "num_attention_heads",
    "swa_num_attention_heads",
    "qk_head_dim",
    "kv_lora_rank",
    "qk_rope_head_dim",
    "first_k_dense_replace",
    "layer_types",
    "indexer_types",
    "sliding_window",
    "use_compressed_indexer",
    "compressed_indexer_compress_ratio",
    "engram_layer_ids",
    "engram_layer_head_vocab_sizes",
    "n_routed_experts",
    "swiglu_limit",
    "hc_mult",
    "rope_parameters",
)

_VL_WRAPPER_IGNORE = {
    "text_config", "processor_class", "spatial_merge_size",
    "image_token_id", "image_start_token_id", "image_end_token_id",
    "image_newline_token_id", "vision_start_token_id",
}

_VIDEO_TOKEN_IDS = {
    "video_start_token_id": 120122,
    "video_end_token_id": 120123,
    "video_token_id": 120124,
}

_DFLY_KEYS = (
    "dfly_attn_causal", "dfly_block_size", "dfly_context_local_window",
    "dfly_enable_hidden_correction", "dfly_enable_ihc", "dfly_intermediate_size",
    "dfly_mask_token_id", "dfly_mlp_type", "dfly_mtp_fusion",
    "dfly_num_hidden_layers", "dfly_target_index_layer",
    "dfly_target_index_topk", "dfly_target_kv_layers",
    "hidden_correction_intermediate_size",
)

# Flat checkpoint keys gathered verbatim into nested blocks on the rich
# config (compressed indexer and engram each have ~12 keys; the engine
# consumes the blocks, tests pin the load-bearing entries).
_COMPRESSED_INDEXER_PREFIX = "compressed_indexer_"
_ENGRAM_PREFIX = "engram_"

_ATTENTION_KINDS = {"deepseek_sparse_attention", "sliding_attention"}


@dataclass
class HyV4FlashConfig(BaseModelConfig):
    """HY4 flash / A12B (HYV4FlashForCausalLM, text path) configuration."""

    # ==================== Identity ====================
    model_type: str = "hy_v4_flash"
    architectures: List[str] = field(
        default_factory=lambda: ["HYV4FlashForCausalLM"])

    # ==================== Core Architecture ====================
    vocab_size: int = 120832
    hidden_size: int = 3072
    intermediate_size: int = 13824
    num_hidden_layers: int = 42

    # ==================== Attention: MLA on BOTH layer kinds ============
    attention_type: str = "mla"
    # DSA layers run 32 heads; SWA layers run 64 heads over the SAME MLA
    # latent geometry (swa_* head dims equal the DSA ones on the release).
    num_attention_heads: int = 32
    swa_num_attention_heads: int = 64
    num_key_value_heads: int = 32
    head_dim: int = 64
    qk_head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    qk_norm: bool = True
    sandwich_norm: bool = True

    kv_lora_rank: int = 512
    q_lora_rank: int = 1024
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    compressed_kv_dim: int = 576  # kv_lora_rank + qk_rope_head_dim
    swa_qk_head_dim: int = 256
    swa_qk_nope_head_dim: int = 192
    swa_qk_rope_head_dim: int = 64
    swa_v_head_dim: int = 256

    gated_mla: bool = True
    gating_type: str = "elementwise"
    learnable_sink: bool = True
    learnable_sink_init: float = 0.0

    # ==================== Mixed layer stack ====================
    # Straight from the checkpoint; the engine consumes THESE arrays, never
    # a hardcoded pattern. Release: 12 DSA / 30 SWA over 42 layers.
    layer_types: List[str] = field(default_factory=list)
    indexer_types: List[str] = field(default_factory=list)
    sliding_window: int = 512
    window_size: Optional[List[int]] = None  # [511, 0] on the release
    swa_pattern: Optional[List[Any]] = None

    # ==================== Compressed DSA indexer ====================
    index_n_heads: int = 16
    index_head_dim: int = 128
    index_topk: int = 2048
    use_compressed_indexer: bool = True
    # Full compressed_indexer_* block verbatim (ratio, pooling, topk tiers).
    compressed_indexer: Dict[str, Any] = field(default_factory=dict)

    # ==================== Engram ====================
    # The checkpoint supplies the n-gram hash seeds and prime vocabulary sizes.
    engram: Dict[str, Any] = field(default_factory=dict)

    # ==================== Hyper-connections (iHC) ====================
    enable_ihc: bool = True
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_magnitude: float = 2.0
    ihc_kernel_backend: str = "naive"

    # ==================== MoE ====================
    num_local_experts: int = 512
    n_routed_experts: int = 512
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    first_k_dense_replace: int = 1
    moe_intermediate_size: int = 1536
    routed_expert_hidden_size: int = 1536
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 3.998
    norm_topk_prob: bool = True
    swiglu_limit: float = 10.0

    # ==================== Position Encoding (per layer TYPE) ============
    max_position_embeddings: int = 1048576
    # rope_parameters maps each attention kind to its own block:
    # deepseek_sparse_attention theta 1e7, sliding_attention theta 1e4,
    # both MRoPE [12,10,10] interleaved. There is NO single rope_theta.
    rope_parameters: Optional[Dict[str, Any]] = None
    mrope_interleaved: bool = True

    # ==================== Normalization & Activation ====================
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"

    # ==================== Output head ====================
    enable_lm_head_fp32: bool = True

    # ==================== Quantization ====================
    quantization: str = "bf16"
    quantization_config: Optional[Dict[str, Any]] = None

    vision_config: Optional[HyV4FlashVisionConfig] = None

    # ==================== Tokenizer ====================
    bos_token_id: Optional[int] = 120000
    eos_token_id: List[int] = field(default_factory=lambda: [120025])
    pad_token_id: int = 120002
    tie_word_embeddings: bool = False

    # ==================== Speculative decoding ====================
    num_nextn_predict_layers: int = 0
    dfly_config: Dict[str, Any] = field(default_factory=dict)

    # ==================== Other ====================
    ep_size: int = 1

    @property
    def num_kv_heads(self) -> int:
        return self.num_key_value_heads

    # ------------------------------------------------------------------ #
    @staticmethod
    def _text_view(hf: Dict[str, Any]) -> Dict[str, Any]:
        text = hf.get("text_config")
        if isinstance(text, dict):
            merged = dict(hf)
            merged.update(text)
            return merged
        return hf

    @classmethod
    def from_json(cls, path: str) -> "HyV4FlashConfig":
        with open(path, encoding="utf-8") as source:
            config = cls.from_hf(json.load(source))
        config.validate()
        return config

    @classmethod
    def from_hf(cls, hf_dict: Dict[str, Any]) -> "HyV4FlashConfig":
        hf = cls._text_view(hf_dict)
        for section in (hf_dict, hf):
            if section.get("model_type") != "hy_v4_flash":
                raise ValueError(f"Expected hy_v4_flash model_type, got {section.get('model_type')!r}")
        missing = [k for k in _REQUIRED_HF_KEYS if hf.get(k) is None]
        if missing:
            raise ValueError(
                f"{cls.__name__}.from_hf: checkpoint config.json is missing "
                f"required fields {missing}. Refusing to silently backfill "
                f"A12B defaults for a truncated/incompatible config.")
        if hf.get("use_compressed_indexer") is not True:
            raise ValueError(
                f"{cls.__name__}.from_hf: use_compressed_indexer="
                f"{hf.get('use_compressed_indexer')!r}; hy_v4_flash is the "
                f"compressed-indexer line (the full-indexer model is hy_v4 "
                f"and registers separately).")

        consumed = set(_HANDLED_IDENTITY_KEYS) | set(_VL_WRAPPER_IGNORE)
        kwargs: Dict[str, Any] = {}

        consumed.add("vision_config")
        consumed.update(_VIDEO_TOKEN_IDS)
        if hf_dict.get("vision_config") is not None:
            for key, expected in _VIDEO_TOKEN_IDS.items():
                value = hf_dict.get(key)
                if type(value) is not int or value != expected:
                    raise ValueError(f"Expected {key}={expected}, got {value!r}")
            vision = HyV4FlashVisionConfig.from_hf(hf_dict["vision_config"])
            if vision.out_hidden_size != hf["hidden_size"]:
                raise ValueError("vision_config.out_hidden_size must match text hidden_size")
            kwargs["vision_config"] = vision

        def put(name: str) -> None:
            consumed.add(name)
            if hf.get(name) is not None:
                kwargs[name] = hf[name]

        for name in (
            "vocab_size", "hidden_size", "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads", "swa_num_attention_heads",
            "num_key_value_heads", "head_dim",
            "qk_head_dim", "qk_nope_head_dim", "qk_rope_head_dim",
            "v_head_dim", "kv_lora_rank", "q_lora_rank",
            "swa_qk_head_dim", "swa_qk_nope_head_dim",
            "swa_qk_rope_head_dim", "swa_v_head_dim",
            "attention_bias", "attention_dropout", "qk_norm",
            "sandwich_norm",
            "gated_mla", "gating_type", "learnable_sink",
            "learnable_sink_init",
            "layer_types", "indexer_types", "sliding_window",
            "window_size", "swa_pattern",
            "index_n_heads", "index_head_dim", "index_topk",
            "use_compressed_indexer",
            "enable_ihc", "hc_mult", "hc_eps", "hc_magnitude",
            "ihc_kernel_backend",
            "n_routed_experts", "n_shared_experts", "num_experts_per_tok",
            "first_k_dense_replace", "moe_intermediate_size",
            "routed_expert_hidden_size",
            "n_group", "topk_group", "routed_scaling_factor",
            "norm_topk_prob", "swiglu_limit",
            "max_position_embeddings", "mrope_interleaved",
            "rms_norm_eps", "hidden_act",
            "enable_lm_head_fp32",
            "bos_token_id", "pad_token_id", "tie_word_embeddings",
            "num_nextn_predict_layers",
        ):
            put(name)

        consumed.add("num_local_experts")
        kwargs["num_local_experts"] = hf.get(
            "num_local_experts", hf["n_routed_experts"])
        kwargs["compressed_kv_dim"] = (
            hf["kv_lora_rank"] + hf["qk_rope_head_dim"])

        consumed.add("eos_token_id")
        if hf.get("eos_token_id") is not None:
            eos = hf["eos_token_id"]
            kwargs["eos_token_id"] = eos if isinstance(eos, list) else [eos]

        # Per-layer-type rope block, carried verbatim.
        consumed.add("rope_parameters")
        kwargs["rope_parameters"] = hf["rope_parameters"]

        # Nested blocks from flat prefixed keys, verbatim.
        ci = {k[len(_COMPRESSED_INDEXER_PREFIX):]: v for k, v in hf.items()
              if k.startswith(_COMPRESSED_INDEXER_PREFIX)}
        consumed.update(k for k in hf if k.startswith(
            _COMPRESSED_INDEXER_PREFIX))
        kwargs["compressed_indexer"] = ci
        eng = {k[len(_ENGRAM_PREFIX):]: v for k, v in hf.items()
               if k.startswith(_ENGRAM_PREFIX)}
        consumed.update(k for k in hf if k.startswith(_ENGRAM_PREFIX))
        kwargs["engram"] = eng

        consumed.add("quantization_config")
        if hf.get("quantization_config") is not None:
            kwargs["quantization_config"] = hf["quantization_config"]
            quant_method = hf["quantization_config"].get("quant_method")
            if quant_method:
                kwargs["quantization"] = quant_method

        consumed.update(_DFLY_KEYS)
        kwargs["dfly_config"] = {k: hf[k] for k in _DFLY_KEYS if k in hf}

        consumed.add("mlp_layer_types")
        ignore = {"torch_dtype", "dtype", "transformers_version", "use_cache",
                  "initializer_range", "bitwise_backward_align",
                  "moe_aux_loss_coeff", "output_router_logits",
                  "moe_router_enable_expert_bias", "moe_router_use_sigmoid",
                  "use_dsa", "use_mla", "use_grouped_mm", "full_nope",
                  "dsa_skip_attn_post_norm", "fast_op_fp32_linear_gemm",
                  "return_bos_score", "return_max_logit",
                  "gate_groups", "gate_lora_op", "gate_lora_rank",
                  "o_groups", "o_lora_op", "o_lora_rank"}
        dropped = sorted(set(hf) - consumed - ignore)
        if dropped:
            logger.warning(
                "%s.from_hf: checkpoint config.json keys seen but not "
                "consumed (silently ignored): %s. Verify none are "
                "structurally load-bearing.", cls.__name__, dropped)

        HyV4FlashConfig._assert_mlp_layer_types(
            hf, kwargs.get("first_k_dense_replace",
                           cls.first_k_dense_replace))

        return cls(**kwargs)

    @classmethod
    def _assert_mlp_layer_types(cls, hf: Dict[str, Any],
                                first_k_dense_replace: int) -> None:
        layer_types = hf.get("mlp_layer_types")
        if not isinstance(layer_types, list) or not layer_types:
            return
        expected = [
            "dense" if i < first_k_dense_replace else "sparse"
            for i in range(len(layer_types))
        ]
        if layer_types != expected:
            raise ValueError(
                f"{cls.__name__}.from_hf: mlp_layer_types is not a "
                f"contiguous dense prefix of length first_k_dense_replace="
                f"{first_k_dense_replace}; got {layer_types!r}.")

    def validate(self) -> None:
        if self.compressed_kv_dim != self.kv_lora_rank + self.qk_rope_head_dim:
            raise ValueError(
                f"{type(self).__name__}.validate: compressed_kv_dim="
                f"{self.compressed_kv_dim} != kv_lora_rank + "
                f"qk_rope_head_dim.")

        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"{type(self).__name__}.validate: layer_types length "
                f"{len(self.layer_types)} != num_hidden_layers "
                f"{self.num_hidden_layers}; the mixed DSA/SWA stack MUST "
                f"come from the checkpoint config.")
        bad = sorted(set(self.layer_types) - _ATTENTION_KINDS)
        if bad:
            raise ValueError(
                f"{type(self).__name__}.validate: unsupported layer_types "
                f"{bad} (refused by name).")
        if "deepseek_sparse_attention" not in self.layer_types:
            raise ValueError(
                f"{type(self).__name__}.validate: no DSA layer in the "
                f"stack; this is not an hy_v4_flash checkpoint.")

        if len(self.indexer_types) != self.num_hidden_layers:
            raise ValueError(
                f"{type(self).__name__}.validate: indexer_types length "
                f"{len(self.indexer_types)} != num_hidden_layers.")
        bad = sorted(set(self.indexer_types) - {"full", "shared"})
        if bad:
            raise ValueError(
                f"{type(self).__name__}.validate: unknown indexer_types "
                f"entries {bad}.")

        if not self.use_compressed_indexer:
            raise ValueError(
                f"{type(self).__name__}.validate: use_compressed_indexer "
                f"must be True for hy_v4_flash (refused by name).")
        ratio = self.compressed_indexer.get("compress_ratio")
        if not isinstance(ratio, int) or ratio <= 0:
            raise ValueError(
                f"{type(self).__name__}.validate: "
                f"compressed_indexer.compress_ratio={ratio!r} must be a "
                f"positive integer.")

        # Per-layer-type rope: every attention kind in the stack must have
        # its own rope block (DSA and SWA use DIFFERENT theta on the
        # release; a single shared block is the A49B shape, not this one).
        if not isinstance(self.rope_parameters, dict):
            raise ValueError(
                f"{type(self).__name__}.validate: rope_parameters must be "
                f"a per-layer-type mapping.")
        missing_rope = sorted(
            set(self.layer_types) - set(self.rope_parameters))
        if missing_rope:
            raise ValueError(
                f"{type(self).__name__}.validate: rope_parameters has no "
                f"block for layer kinds {missing_rope}.")

        # Engram: layer ids must be valid layer indices and every listed
        # layer must have a vocab-size table entry.
        layer_ids = self.engram.get("layer_ids") or []
        vocab_tbl = self.engram.get("layer_head_vocab_sizes") or {}
        for lid in layer_ids:
            if not (1 <= lid <= self.num_hidden_layers):
                raise ValueError(
                    f"{type(self).__name__}.validate: engram layer id "
                    f"{lid} out of range.")
            if str(lid) not in vocab_tbl and lid not in vocab_tbl:
                raise ValueError(
                    f"{type(self).__name__}.validate: engram layer {lid} "
                    f"has no layer_head_vocab_sizes entry.")

        if self.enable_ihc and self.hc_mult <= 1:
            raise ValueError(
                f"{type(self).__name__}.validate: enable_ihc with hc_mult="
                f"{self.hc_mult} <= 1 is not a hyper-connection.")
        if self.swiglu_limit is not None and self.swiglu_limit <= 0:
            raise ValueError(
                f"{type(self).__name__}.validate: swiglu_limit="
                f"{self.swiglu_limit} must be > 0.")
        if self.first_k_dense_replace >= self.num_hidden_layers:
            raise ValueError(
                f"{type(self).__name__}.validate: first_k_dense_replace="
                f"{self.first_k_dense_replace} must be < num_hidden_layers.")
        for name in ("num_hidden_layers", "num_attention_heads",
                     "swa_num_attention_heads", "num_local_experts",
                     "qk_head_dim", "sliding_window"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    f"{type(self).__name__}.validate: {name} must be > 0.")


def load_serving_config(directory):
    """Validate the released dimensions used by the Hopper and SM120 cache and projection kernels."""
    from pathlib import Path
    config = HyV4FlashConfig.from_json(Path(directory) / "config.json")
    validate_serving_config(config)
    return config


def validate_serving_config(config):
    expected = dict(num_hidden_layers=42, hidden_size=3072, vocab_size=120832, hc_mult=4,
                    q_lora_rank=1024, kv_lora_rank=512, qk_nope_head_dim=192,
                    qk_rope_head_dim=64, v_head_dim=256, compressed_kv_dim=576,
                    swa_qk_nope_head_dim=192, swa_qk_rope_head_dim=64, swa_v_head_dim=256,
                    num_attention_heads=32, swa_num_attention_heads=64,
                    sliding_window=512, n_routed_experts=512, num_experts_per_tok=16,
                    n_shared_experts=1, intermediate_size=13824, moe_intermediate_size=1536,
                    routed_expert_hidden_size=1536, first_k_dense_replace=1, swiglu_limit=10.0,
                    index_n_heads=16, index_head_dim=128, index_topk=2048, sandwich_norm=True)
    for name, value in expected.items():
        if getattr(config, name) != value:
            raise ValueError(f"hy_v4_flash requires {name}={value}, got {getattr(config, name)!r}")
    dsa = [i for i, kind in enumerate(config.layer_types) if kind == "deepseek_sparse_attention"]
    if dsa != [0, 1, *range(5, 42, 4)] or config.engram["layer_ids"] != [2, 12, 22, 32]:
        raise ValueError("hy_v4_flash DSA/Engram layer schedule mismatch")
    for name, required in (("deepseek_sparse_attention", 1e7), ("sliding_attention", 1e4)):
        params = config.rope_parameters[name]
        if config.vision_config is not None and (
                params.get("mrope_interleaved") is not True or params.get("mrope_section") != [12, 10, 10]):
            raise ValueError(f"hy_v4_flash {name} requires interleaved MRoPE [12, 10, 10]")
        if params["rope_theta"] != required:
            raise ValueError(f"hy_v4_flash {name} requires rope_theta={required}")
    for name, value in dict(group_topk=512, candidate_topk=2048, compress_ratio=4).items():
        if config.compressed_indexer[name] != value:
            raise ValueError(f"hy_v4_flash compressed indexer requires {name}={value}")
    if config.quantization == "fp8":
        q = config.quantization_config or {}
        if (q.get("weight_block_size") != [128, 128] or q.get("activation_scheme") != "dynamic"
                or q.get("fmt") != "e4m3"):
            raise ValueError("hy_v4_flash requires dynamic E4M3 with 128x128 weight blocks")
    elif config.quantization != "bf16" or config.quantization_config:
        raise ValueError(f"Unsupported hy_v4_flash checkpoint precision {config.quantization!r}")
