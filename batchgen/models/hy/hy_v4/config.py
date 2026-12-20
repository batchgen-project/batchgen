"""HY4 A49B (Tencent HY4, HF tencent/Hy4) rich config.

Source of truth: the checkpoint's config.json. The HF file is a VL wrapper: the top level
carries model_type "hy_v4_vl" + vision_config, and nests the full text
config under "text_config" (text model_type "hy_v4"). Resolve the nested text_config and
retain the wrapper’s vision_config for image prefill.

Evidence base: e1 claim ledger (e1-claim-ledger-a49b.md, two passes).
Defaults below describe the A49B release checkpoint; _REQUIRED_HF_KEYS
still fail loud so a truncated config.json is never silently backfilled.
"""

import json
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from batchgen.config.model_config import BaseModelConfig
from batchgen.config.model_registry import register_config

from .fp8_config import validate_fp8_config
from .vision import HyV4VisionConfig
from .weight_map import refuse_deferred_requests

logger = logging.getLogger(__name__)

# Identity keys owned by the config class (not read from HF).
_HANDLED_IDENTITY_KEYS = {"model_type", "architectures"}

# Keys that MUST be present (non-null) in a real checkpoint text config.
# Absent/null means a truncated or wrong config.json; fail loud instead of
# backfilling the A49B defaults onto an incompatible checkpoint.
_REQUIRED_HF_KEYS = (
    "hidden_size",
    "vocab_size",
    "intermediate_size",
    "moe_intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "qk_head_dim",
    "kv_lora_rank",
    "qk_rope_head_dim",
    "first_k_dense_replace",
    "indexer_types",
    "n_routed_experts",
    "swiglu_limit",
    "hc_mult",
)

# Top-level VL-wrapper keys that are legitimately absent from text_config and
# consumed outside the text field mapping.
_VL_WRAPPER_IGNORE = {
    "text_config", "vision_config", "requested_weight_keys",
    "image_token_id", "image_start_token_id", "image_end_token_id",
    "image_newline_token_id", "video_token_id", "video_start_token_id",
    "video_end_token_id",
}

# DFly (HY4's built-in speculative-decoding drafter) keys: consumed and
# carried verbatim; serving the drafter is deferred (e13 note in the record).
_DFLY_KEYS = (
    "dfly_attn_causal", "dfly_block_size", "dfly_context_local_window",
    "dfly_enable_hidden_correction", "dfly_enable_ihc", "dfly_mask_token_id",
    "dfly_mlp_type", "dfly_mtp_fusion", "dfly_num_hidden_layers",
    "dfly_target_index_layer", "dfly_target_index_topk", "dfly_target_kv_layers",
)


@register_config("hy_v4_vl")
@dataclass
class HyV4Config(BaseModelConfig):
    """HY4 A49B (HYV4VLForConditionalGeneration, text path) configuration."""

    # ==================== Identity ====================
    model_type: str = "hy_v4_vl"
    architectures: List[str] = field(
        default_factory=lambda: ["HYV4VLForConditionalGeneration"])

    # ==================== Core Architecture ====================
    vocab_size: int = 120832
    hidden_size: int = 6144
    intermediate_size: int = 18432
    num_hidden_layers: int = 78

    # ==================== Attention: MLA (+ per-head extras) ====================
    attention_type: str = "mla"
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 64
    qk_head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    qk_norm: bool = True

    # MLA dimensions (identical geometry to GLM-5 at A49B scale)
    kv_lora_rank: int = 512
    q_lora_rank: int = 2048
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    compressed_kv_dim: int = 576  # kv_lora_rank + qk_rope_head_dim

    # HY4-specific attention features (e1 ledger A3/A4):
    # elementwise gate multiplies the attention output BEFORE o_proj;
    # one learnable FP32 sink per head on EVERY attention branch.
    gated_mla: bool = True
    gating_type: str = "elementwise"
    learnable_sink: bool = True
    learnable_sink_init: float = 0.0

    # ==================== DSA (full per-token indexer; NOT compressed) ========
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    # Per-layer indexer schedule straight from the checkpoint ("full" computes
    # indices, "shared" reads the cross-layer top-k buffer). A49B release:
    # full at layers [0,1] then every 4th (21 full / 57 shared). The engine
    # consumes THIS array — never a hardcoded modulo (ledger risk B4).
    indexer_types: List[str] = field(default_factory=list)
    # Per-layer attention kinds; A49B release is uniformly
    # "deepseek_sparse_attention" (hy_v4_flash mixes in sliding_window —
    # that model registers its own config, no family fallback).
    layer_types: List[str] = field(default_factory=list)

    # ==================== Hyper-connections (iHC) ====================
    # [tokens, hc_mult, hidden] residual carry; FP32 pre/post gates
    # (ledger A7). A plain residual add is NOT a valid substitute.
    enable_ihc: bool = True
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_magnitude: float = 2.0

    # ==================== MoE ====================
    num_local_experts: int = 256
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 1
    moe_intermediate_size: int = 2048
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 2.827
    norm_topk_prob: bool = True
    # Clamp applies to ROUTED experts only (gate clamped to +limit, up to
    # [-limit, limit]); dense FFN and the shared expert stay unclamped
    # (ledger A5 / E4-clamp-route).
    swiglu_limit: float = 10.0

    # ==================== Position Encoding (MRoPE-capable) ====================
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000000.0
    rope_parameters: Optional[Dict[str, Any]] = None
    rope_type: str = "default"
    mrope_section: Optional[List[int]] = None       # [12, 10, 10] on A49B
    mrope_interleaved: bool = True
    vision_config: Optional[HyV4VisionConfig] = None

    # ==================== Normalization & Activation ====================
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"

    # ==================== Output head ====================
    # FP32-OUTPUT GEMM request; the accumulator dtype is NOT proven by the
    # reference (ledger E4-vLLM-head) — parity tolerances must not assume it.
    enable_lm_head_fp32: bool = True

    # ==================== Quantization ====================
    # Release serving precision comes from tencent/Hy4-FP8; the bf16 repo
    # carries no quantization_config. Resolved per checkpoint in from_hf.
    quantization: str = "bf16"
    quantization_config: Optional[Dict[str, Any]] = None

    # ==================== Tokenizer ====================
    bos_token_id: Optional[int] = 120000
    eos_token_id: List[int] = field(default_factory=lambda: [120025])
    pad_token_id: int = 120002
    tie_word_embeddings: bool = False

    # ==================== Speculative decoding ====================
    num_nextn_predict_layers: int = 0
    # DFly drafter block carried verbatim (serving deferred).
    dfly_config: Dict[str, Any] = field(default_factory=dict)

    # ==================== Other ====================
    ep_size: int = 1

    @property
    def num_kv_heads(self) -> int:
        return self.num_key_value_heads

    # ------------------------------------------------------------------ #
    #  Checkpoint resolution (HF config.json -> rich config)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _text_view(hf: Dict[str, Any]) -> Dict[str, Any]:
        """Return the dict the text path resolves against.

        tencent/Hy4 ships a VL wrapper whose top level duplicates the text
        keys AND nests them under text_config. Prefer the nested block (it is
        the text model's own config); fall back to the top level for keys the
        wrapper holds exclusively (the dfly_* block lives only there).
        """
        text = hf.get("text_config")
        if isinstance(text, dict):
            merged = dict(hf)
            merged.update(text)
            return merged
        return hf

    @classmethod
    def from_hf(cls, hf_dict: Dict[str, Any]) -> "HyV4Config":
        hf = cls._text_view(hf_dict)
        missing = [k for k in _REQUIRED_HF_KEYS if hf.get(k) is None]
        if missing:
            raise ValueError(
                f"{cls.__name__}.from_hf: checkpoint config.json is missing "
                f"required fields {missing}. Refusing to silently backfill "
                f"A49B defaults for a truncated/incompatible config.")

        consumed = set(_HANDLED_IDENTITY_KEYS)
        consumed.update(_VL_WRAPPER_IGNORE)
        kwargs: Dict[str, Any] = {}
        if hf_dict.get("vision_config") is not None:
            for key, expected in (
                ("image_start_token_id", 120118), ("image_end_token_id", 120119),
                ("image_token_id", 120120), ("image_newline_token_id", 120121),
                ("video_start_token_id", 120122), ("video_end_token_id", 120123),
                ("video_token_id", 120124),
            ):
                if hf_dict.get(key, expected) != expected:
                    raise ValueError(f"HY4 requires {key}={expected}")
            vision = HyV4VisionConfig.from_hf(hf_dict["vision_config"])
            if vision.out_hidden_size != hf["hidden_size"]:
                raise ValueError("HY4 vision projector width must match text hidden_size")
            kwargs["vision_config"] = vision

        def put(field_name: str, hf_key: str) -> None:
            consumed.add(hf_key)
            if hf.get(hf_key) is not None:
                kwargs[field_name] = hf[hf_key]

        for name in (
            "vocab_size", "hidden_size", "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "qk_head_dim", "qk_nope_head_dim", "qk_rope_head_dim",
            "v_head_dim", "kv_lora_rank", "q_lora_rank",
            "attention_bias", "attention_dropout", "qk_norm",
            "gated_mla", "gating_type", "learnable_sink",
            "learnable_sink_init",
            "index_n_heads", "index_head_dim", "index_topk",
            "indexer_types", "layer_types",
            "enable_ihc", "hc_mult", "hc_eps", "hc_magnitude",
            "n_routed_experts", "n_shared_experts", "num_experts_per_tok",
            "first_k_dense_replace", "moe_intermediate_size",
            "n_group", "topk_group", "routed_scaling_factor",
            "norm_topk_prob", "swiglu_limit",
            "max_position_embeddings",
            "rms_norm_eps", "hidden_act",
            "enable_lm_head_fp32",
            "bos_token_id", "pad_token_id", "tie_word_embeddings",
            "num_nextn_predict_layers",
        ):
            put(name, name)

        # num_local_experts mirrors n_routed_experts (no separate HF key).
        consumed.add("num_local_experts")
        kwargs["num_local_experts"] = hf.get(
            "num_local_experts", hf["n_routed_experts"])

        # compressed_kv_dim is derived, never stored.
        kwargs["compressed_kv_dim"] = hf["kv_lora_rank"] + hf["qk_rope_head_dim"]

        # eos: HY4 ships a scalar; the engine field is a list
        # (batch_scheduler reads eos_token_ids).
        consumed.add("eos_token_id")
        if hf.get("eos_token_id") is not None:
            eos = hf["eos_token_id"]
            kwargs["eos_token_id"] = eos if isinstance(eos, list) else [eos]

        # rope: nested rope_parameters block (mrope sections included).
        consumed.update({"rope_theta", "rope_parameters"})
        rope_params = hf.get("rope_parameters")
        if isinstance(rope_params, dict):
            kwargs["rope_parameters"] = rope_params
            if rope_params.get("rope_theta") is not None:
                kwargs["rope_theta"] = rope_params["rope_theta"]
            if rope_params.get("rope_type") is not None:
                kwargs["rope_type"] = rope_params["rope_type"]
            if rope_params.get("mrope_section") is not None:
                kwargs["mrope_section"] = rope_params["mrope_section"]
            if rope_params.get("mrope_interleaved") is not None:
                kwargs["mrope_interleaved"] = rope_params["mrope_interleaved"]
        elif hf.get("rope_theta") is not None:
            kwargs["rope_theta"] = hf["rope_theta"]

        if "vision_config" in kwargs and (
            kwargs.get("mrope_section") != [12, 10, 10]
            or kwargs.get("mrope_interleaved") is not True
            or kwargs.get("rope_theta") != 10000000
            or kwargs.get("rope_type") != "default"
            or hf["qk_rope_head_dim"] != 64
        ):
            raise ValueError("HY4 image prefill requires the released interleaved MRoPE configuration")

        # Quantization: present only on the FP8 repo.
        consumed.add("quantization_config")
        if hf.get("quantization_config") is not None:
            kwargs["quantization_config"] = hf["quantization_config"]
            validate_fp8_config(kwargs["quantization_config"])
            kwargs["quantization"] = "fp8"
        declared = hf.get("quantization")
        if declared is not None and declared != kwargs.get("quantization", "bf16"):
            raise ValueError(f"HY4 quantization={declared!r} conflicts with checkpoint schema")
        consumed.add("quantization")

        # DFly block: carried verbatim, serving deferred.
        consumed.update(_DFLY_KEYS)
        kwargs["dfly_config"] = {
            k: hf[k] for k in _DFLY_KEYS if k in hf}

        # mlp_layer_types is load-bearing via the cross-check below.
        consumed.add("mlp_layer_types")

        ignore = {"torch_dtype", "dtype", "transformers_version", "use_cache",
                  "initializer_range", "bitwise_backward_align"}
        dropped = sorted(set(hf) - consumed - ignore)
        if dropped:
            logger.warning(
                "%s.from_hf: checkpoint config.json keys seen but not consumed "
                "(silently ignored): %s. Verify none are structurally "
                "load-bearing.", cls.__name__, dropped)

        cls._assert_mlp_layer_types(
            hf, kwargs.get("first_k_dense_replace", cls.first_k_dense_replace))

        known = {f.name for f in fields(cls)}
        unknown = set(kwargs) - known
        if unknown:  # pragma: no cover - defensive
            logger.debug("Dropping HF keys not declared on %s: %s",
                         cls.__name__, unknown)
            kwargs = {k: v for k, v in kwargs.items() if k in known}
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
                f"{cls.__name__}.from_hf: mlp_layer_types is not a contiguous "
                f"dense prefix of length first_k_dense_replace="
                f"{first_k_dense_replace}; got {layer_types!r}.")

    def validate(self) -> None:
        required = {
            "model_type": self.model_type,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "num_local_experts": self.num_local_experts,
            "qk_head_dim": self.qk_head_dim,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "compressed_kv_dim": self.compressed_kv_dim,
            "first_k_dense_replace": self.first_k_dense_replace,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(
                f"{type(self).__name__}.validate: missing required fields "
                f"{missing}; refusing to build the engine.")

        if self.compressed_kv_dim != self.kv_lora_rank + self.qk_rope_head_dim:
            raise ValueError(
                f"{type(self).__name__}.validate: compressed_kv_dim="
                f"{self.compressed_kv_dim} != kv_lora_rank + qk_rope_head_dim.")

        if len(self.indexer_types) != self.num_hidden_layers:
            raise ValueError(
                f"{type(self).__name__}.validate: indexer_types length "
                f"{len(self.indexer_types)} != num_hidden_layers "
                f"{self.num_hidden_layers}; the full/shared schedule MUST come "
                f"from the checkpoint config (never a hardcoded modulo).")
        bad = sorted(set(self.indexer_types) - {"full", "shared"})
        if bad:
            raise ValueError(
                f"{type(self).__name__}.validate: unknown indexer_types "
                f"entries {bad}.")
        if self.indexer_types[0] != "full":
            raise ValueError(
                f"{type(self).__name__}.validate: layer 0 must be a full "
                f"indexer layer (nothing earlier to share from).")

        if self.layer_types:
            other = sorted(set(self.layer_types) -
                           {"deepseek_sparse_attention"})
            if other:
                raise ValueError(
                    f"{type(self).__name__}.validate: unsupported layer_types "
                    f"{other} for hy_v4_vl (refused by name; the mixed-stack "
                    f"model is hy_v4_flash and registers separately).")

        if self.enable_ihc and self.hc_mult <= 1:
            raise ValueError(
                f"{type(self).__name__}.validate: enable_ihc with hc_mult="
                f"{self.hc_mult} <= 1 is not a hyper-connection.")
        if self.quantization == "fp8" and (self.swiglu_limit != 10.0 or self.first_k_dense_replace != 1):
            raise ValueError("HY4 block-FP8 requires one dense layer and a routed SwiGLU limit of 10")
        if self.swiglu_limit is not None and self.swiglu_limit <= 0:
            raise ValueError(
                f"{type(self).__name__}.validate: swiglu_limit="
                f"{self.swiglu_limit} must be > 0 (routed experts only).")

        if self.first_k_dense_replace >= self.num_hidden_layers:
            raise ValueError(
                f"{type(self).__name__}.validate: first_k_dense_replace="
                f"{self.first_k_dense_replace} must be < num_hidden_layers.")
        for name in ("num_hidden_layers", "num_attention_heads",
                     "num_local_experts", "qk_head_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    f"{type(self).__name__}.validate: {name} must be > 0.")


_FULL_LAYER_COUNT = 78


def refuse_debug_num_layers(value):
    if value is not None:
        raise NotImplementedError(
            f"HY4 debug_num_layers={value!r}: only full A49B (78 layers) "
            "is supported in the first dispatch"
        )


def check_publication_layers(checkpoint_layers, requested_layers=None):
    if requested_layers is not None and (
        type(requested_layers) is not int or requested_layers != checkpoint_layers
    ):
        raise ValueError(
            f"HY4 requested num_hidden_layers={requested_layers!r} differs from checkpoint "
            f"num_hidden_layers={checkpoint_layers!r}. Only full A49B (78 layers) "
            "is supported in the first dispatch"
        )
    if type(checkpoint_layers) is not int or checkpoint_layers != _FULL_LAYER_COUNT:
        raise ValueError(
            f"HY4 checkpoint num_hidden_layers={checkpoint_layers!r}: only full A49B "
            "(78 layers) is supported in the first dispatch"
        )


def load_checkpoint_config(checkpoint_path: Path, *, publication=False, requested_layers=None,
                           load_dfly: bool = False):
    config_path = checkpoint_path / "config.json"
    with config_path.open(encoding="utf-8") as stream:
        hf_config = json.load(stream)
    if not isinstance(hf_config, dict):
        raise ValueError(f"HyV4Initializer: expected a JSON object in {config_path}")
    model_type = hf_config.get("model_type")
    if model_type not in ("hy_v4_vl", "hy_v4"):
        raise ValueError(f"HyV4Initializer: unsupported model_type={model_type!r} in {config_path}")
    text_config = hf_config.get("text_config", hf_config)
    if "text_config" in hf_config and (
        not isinstance(text_config, dict) or text_config.get("model_type") != "hy_v4"
    ):
        raise ValueError(f"HyV4Initializer: expected text_config.model_type='hy_v4' in {config_path}")

    refuse_debug_num_layers(hf_config.get("debug_num_layers"))
    refuse_deferred_requests(hf_config.get("requested_weight_keys"), load_dfly=load_dfly)
    if text_config is not hf_config:
        refuse_debug_num_layers(text_config.get("debug_num_layers"))
        refuse_deferred_requests(text_config.get("requested_weight_keys"), load_dfly=load_dfly)
    if publication or requested_layers is not None:
        check_publication_layers(text_config.get("num_hidden_layers"), requested_layers)
    return HyV4Config.from_hf(hf_config)
