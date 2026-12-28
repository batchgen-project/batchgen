# ---------------------------------------------------------------------------- #
#  BatchGen                                                                     #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#  Licensed under the Apache License, Version 2.0                               #
# ---------------------------------------------------------------------------- #
"""Kimi-Linear / Kimi-K3 family configuration for BatchGen.

Covers both:
  * Kimi-Linear-48B-A3B (testbed): flat config.json, hidden-space MoE (SiLU),
    low-rank KDA gate, NoPE-MLA (no output gate), BF16.
  * Kimi-K3 (2.8T): config.json with everything under `text_config`; full-rank KDA
    gate, gated NoPE-MLA, LatentMoE (routed_expert_hidden_size) + SiTU + AttnRes,
    MXFP4 weights, 2 shared experts, 896 experts top-16.

Architecture (shared): a hybrid decoder stack where most layers are KDA
(Kimi Delta Attention — linear/recurrent, fixed per-seq state, no KV cache) and
1-in-4 layers are MLA (paged KV, NoPE). `linear_attn_config.kda_layers` lists the
KDA layers using **1-indexed** layer numbers (layer_idx + 1); every other layer is MLA.
"""

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional
import json
from pathlib import Path

from batchgen.config.model_config import BaseModelConfig
from batchgen.config.model_identity import register_executor_cost_profile_spec
from batchgen.config.model_registry import register_config

# Loading this family's config (the model registry's auto-import) also
# registers its JIT coverage declarations.
from . import jit_coverage  # noqa: F401
from .kv_layout import MLA_KV_LORA_RANK, MLA_KV_ROPE_HEAD_DIM, MLA_LATENT_DIM


# HF config.json key -> BatchGen canonical dataclass field name.
_HF_ALIASES = {
    "num_experts": "n_routed_experts",
    "num_experts_per_token": "num_experts_per_tok",
    "num_shared_experts": "n_shared_experts",
    "num_expert_group": "n_group",
    "moe_router_activation_func": "scoring_func",
    "moe_renormalize": "norm_topk_prob",
}


def require_num_routed_experts(cfg) -> int:
    """Routed-expert count for a Kimi-Linear / Kimi-K3 config, or raise.

    K3's ``config.json`` declares the count as ``num_experts`` (896) and ships
    **no** ``n_routed_experts`` key; :data:`_HF_ALIASES` bridges the two, but
    only for a config that actually went through :meth:`from_hf_dict`.

    This replaces ``getattr(cfg, "n_routed_experts", 256) or 256``, which
    returns **256 for an 896-expert model** whenever the attribute is absent —
    and on :class:`batchgen.config.config.ModelConfig` it is *always* absent,
    since that class has no such field. Nothing raised: the EP shard layout,
    the routing pool and the expert copy task were all sized for the wrong
    model, and only the 48B's coincidental 256 hid it.

    Accepts either config class (``KimiLinearConfig`` has both fields,
    ``ModelConfig`` only ``num_local_experts``). There is no default.
    """
    for attr in ("n_routed_experts", "num_local_experts"):
        value = getattr(cfg, attr, None)
        if value:
            return int(value)
    raise RuntimeError(
        "Cannot determine the routed-expert count from a "
        f"{type(cfg).__name__}: neither 'n_routed_experts' nor "
        "'num_local_experts' is set. K3 declares it as 'num_experts' in "
        "config.json (aliased by KimiLinearConfig.from_hf_dict) — pass "
        "--cache-dir so that file is read. There is no default and there "
        "must not be one."
    )


# Wrapper (VLM) ``model_type`` values of the K3 family, and whether that
# identity carries the DSA indexer.  Both checkpoints declare
# ``text_config.model_type == "kimi_linear"``, so only the TOP-LEVEL value
# distinguishes them; stamping one of these is what `from_hf_dict` does.
_K3_WRAPPER_MODEL_TYPES = {
    "kimi_k3": False,
    "kimi_k31": True,
}


def is_k3_model_type(model_type) -> bool:
    """Kimi-K3 or Kimi-K3.1: the K3 architecture, with or without the DSA
    indexer. The ONE family test every K3 branch reads — the 48B testbed
    (``kimi_linear``) is the only other model type these modules serve, and a
    K3.1 routed down a ``== "kimi_k3"`` test lands on the 48B plan."""
    return model_type in _K3_WRAPPER_MODEL_TYPES


@register_config("kimi_linear")
@register_config("kimi_k3")
@register_config("kimi_k31")
@dataclass
class KimiLinearConfig(BaseModelConfig):
    """Kimi-Linear / Kimi-K3 / Kimi-K3.1 hybrid (KDA + NoPE-MLA) MoE config."""

    # ==================== Identity ====================
    model_type: str = "kimi_linear"
    architectures: List[str] = field(default_factory=lambda: ["KimiLinearForCausalLM"])

    # ==================== Core ====================
    vocab_size: int = 163840
    hidden_size: int = 2304
    intermediate_size: int = 9216          # dense-layer FFN
    num_hidden_layers: int = 27

    # ==================== Attention (MLA layers are NoPE-MLA) ====================
    attention_type: str = "mla"
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    kv_lora_rank: Optional[int] = MLA_KV_LORA_RANK
    q_lora_rank: Optional[int] = None       # testbed: None (direct q_proj); K3: 1536
    qk_nope_head_dim: Optional[int] = 128
    qk_rope_head_dim: Optional[int] = MLA_KV_ROPE_HEAD_DIM
    v_head_dim: Optional[int] = 128
    compressed_kv_dim: Optional[int] = MLA_LATENT_DIM
    mla_use_nope: bool = True               # NoPE: rope subdim carried but zeroed
    mla_use_output_gate: bool = False       # K3: True (sigmoid output gate on MLA)

    # ==================== KDA (linear attention) ====================
    # dict: {kda_layers:[1-indexed], full_attn_layers:[...], num_heads, head_dim,
    #        short_conv_kernel_size, use_full_rank_gate?, gate_lower_bound?}
    linear_attn_config: Optional[Dict[str, Any]] = None

    # ==================== DSA indexer (Kimi-K3.1 only) ====================
    # Raw ``text_config.dsa_config``: {dsa_layers:[1-indexed], index_topk,
    # index_head_dim, index_num_heads, index_rope_dim, index_k_norm_type,
    # index_topk_freq, index_skip_topk_offset}. None IS the Kimi-K3 (dense)
    # configuration — there is no default, because a defaulted indexer would
    # make a K3.1 checkpoint load as a dense K3 with 120 unused tensors.
    # Validated by k3/tensor_map.py (loader gate) and parsed into a checked
    # dataclass by :meth:`dsa` / kimi_k3/config.py (model gate).
    dsa_config: Optional[Dict[str, Any]] = None

    # K3 wrapper fields, outside text_config. Older text-only configurations
    # do not declare a tower and keep the original checkpoint partition.
    vision_config: Optional[Dict[str, Any]] = None
    media_placeholder_token_id: Optional[int] = None

    # ==================== MoE ====================
    num_local_experts: int = 256
    n_routed_experts: Optional[int] = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 1
    moe_intermediate_size: Optional[int] = 1024
    moe_layer_freq: int = 1
    topk_method: str = "noaux_tc"
    n_group: Optional[int] = 1
    topk_group: Optional[int] = 1
    routed_scaling_factor: float = 2.446
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    # LatentMoE (K3): experts operate in a compressed latent space.
    routed_expert_hidden_size: Optional[int] = None   # K3: 3584; testbed: None
    latent_moe_use_norm: bool = False

    # ==================== Activation ====================
    hidden_act: str = "silu"                 # K3: "situ"
    activation_situ_beta: Optional[float] = None
    activation_situ_linear_beta: Optional[float] = None

    # ==================== Block Attention Residuals (K3 only) ====================
    attn_res_block_size: Optional[int] = None   # K3: 12; testbed: None

    # ==================== Position ====================
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict[str, Any]] = None

    # ==================== Norm ====================
    rms_norm_eps: float = 1e-5

    # ==================== Quantization ====================
    quantization: str = "none"               # K3: "mxfp4"
    quantization_config: Optional[Dict[str, Any]] = None

    # ==================== Tokenizer ====================
    bos_token_id: Optional[int] = 163584
    eos_token_id: Optional[int] = 163586
    pad_token_id: Optional[int] = 163839
    tie_word_embeddings: bool = False

    # ==================== Misc ====================
    num_nextn_predict_layers: int = 0
    ep_size: int = 1

    # ------------------------------------------------------------------ #
    #  Loading: handle K3's nested `text_config` + HF->canonical aliases
    # ------------------------------------------------------------------ #
    @classmethod
    def from_json(cls, path: str) -> "KimiLinearConfig":
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_hf_dict(data)

    @classmethod
    def from_hf_dict(cls, data: Dict[str, Any]) -> "KimiLinearConfig":
        top_model_type = data.get("model_type", "kimi_linear")
        # K3 / K3.1: the language-model fields live under text_config; flatten
        # them up and keep the WRAPPER's identity. Both checkpoints declare
        # text_config.model_type == "kimi_linear", so stamping the flattened
        # value would erase the distinction between a dense K3 and a sparse
        # K3.1 — and K3.1's dsa_config would then be rejected as belonging to
        # the wrong identity.
        merged: Dict[str, Any] = {}
        if "text_config" in data and isinstance(data["text_config"], dict):
            if top_model_type not in _K3_WRAPPER_MODEL_TYPES:
                raise ValueError(
                    "A nested (text_config) Kimi config must declare a known "
                    "wrapper model_type at top level; got {!r}, expected one "
                    "of {}. The wrapper identity selects the attention graph "
                    "(dense MLA vs DSA-gated MLA) and is never defaulted."
                    .format(top_model_type, sorted(_K3_WRAPPER_MODEL_TYPES)))
            merged.update(data["text_config"])
            merged["model_type"] = top_model_type
            for key in ("vision_config", "media_placeholder_token_id"):
                merged[key] = data.get(key)
        else:
            merged.update(data)
            merged.setdefault("model_type", top_model_type)
        # apply HF -> canonical aliases (without clobbering an explicit canonical key)
        for hf_key, canon in _HF_ALIASES.items():
            if hf_key in merged and canon not in merged:
                merged[canon] = merged[hf_key]
        # num_experts also feeds num_local_experts
        if "num_experts" in merged:
            merged.setdefault("num_local_experts", merged["num_experts"])
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in merged.items() if k in known}
        return cls(**filtered)

    def __post_init__(self):
        if self.vision_config is not None:
            from .k3.vision import MEDIA_PAD_ID, MoonViTV2Config

            if not is_k3_model_type(self.model_type):
                raise ValueError("MoonViT-V2 requires a Kimi-K3 wrapper")
            vision = MoonViTV2Config.from_hf_dict(self.vision_config)
            if (type(self.media_placeholder_token_id) is not int
                    or self.media_placeholder_token_id != MEDIA_PAD_ID):
                raise ValueError(f"Kimi-K3 requires media_placeholder_token_id={MEDIA_PAD_ID}")
            if vision.text_hidden_size != self.hidden_size:
                raise ValueError("vision_config.text_hidden_size must match the language model hidden_size")

        # derived attention dims
        if self.qk_nope_head_dim is not None and self.qk_rope_head_dim is not None:
            self.head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        if self.kv_lora_rank is not None and self.qk_rope_head_dim is not None:
            self.compressed_kv_dim = self.kv_lora_rank + self.qk_rope_head_dim
        # SiTU implies act name
        if self.activation_situ_beta is not None and self.hidden_act != "situ":
            self.hidden_act = "situ"
        # quantization label from compressed-tensors mxfp4 config
        qc = self.quantization_config or {}
        fmt = (qc.get("format") or qc.get("quant_method") or "")
        if "mxfp4" in str(fmt).lower() or self.model_type in _K3_WRAPPER_MODEL_TYPES:
            if self.quantization == "none" and self.quantization_config:
                self.quantization = "mxfp4"

    # ------------------------------------------------------------------ #
    #  Hybrid-layer helpers
    # ------------------------------------------------------------------ #
    def is_kda_layer(self, layer_idx: int) -> bool:
        """KDA layers are listed 1-indexed in linear_attn_config['kda_layers']."""
        lac = self.linear_attn_config
        return bool(lac) and (layer_idx + 1) in lac.get("kda_layers", [])

    def is_mla_layer(self, layer_idx: int) -> bool:
        return not self.is_kda_layer(layer_idx)

    # ------------------------------------------------------------------ #
    #  DSA indexer helpers (Kimi-K3.1)
    # ------------------------------------------------------------------ #
    def dsa(self):
        """The parsed, validated ``dsa_config``, or ``None`` for dense K3.

        Parsing is delegated to ``kimi_k3/config.py:parse_dsa_config`` so the
        serving config and the reference model agree by construction rather
        than by two transcriptions of the same eight keys. Imported lazily:
        that module is torch-free and batchgen-free, and nothing on the
        Kimi-Linear-48B path should pay for it.
        """
        if self.dsa_config is None:
            return None
        from batchgen.models.moonshotai.kimi_k3.config import parse_dsa_config

        return parse_dsa_config(self.dsa_config, int(self.num_hidden_layers))

    def is_dsa_layer(self, layer_idx: int) -> bool:
        """Whether this MLA layer is indexer-gated. False for all of K3."""
        dsa = self.dsa_config
        if not dsa:
            return False
        return (layer_idx + 1) in [int(x) for x in dsa.get("dsa_layers", [])]

    @property
    def num_dsa_layers(self) -> int:
        return sum(self.is_dsa_layer(i) for i in range(self.num_hidden_layers))

    @property
    def kda_num_heads(self) -> int:
        return int(self.linear_attn_config["num_heads"])

    @property
    def kda_head_dim(self) -> int:
        return int(self.linear_attn_config["head_dim"])

    @property
    def kda_conv_size(self) -> int:
        return int(self.linear_attn_config.get("short_conv_kernel_size", 4))

    @property
    def kda_use_full_rank_gate(self) -> bool:
        return bool(self.linear_attn_config.get("use_full_rank_gate", False))

    @property
    def kda_gate_lower_bound(self) -> Optional[float]:
        return self.linear_attn_config.get("gate_lower_bound", None)

    @property
    def use_latent_moe(self) -> bool:
        return self.routed_expert_hidden_size is not None

    @property
    def use_attn_residuals(self) -> bool:
        return self.attn_res_block_size is not None

    @property
    def num_kda_layers(self) -> int:
        return sum(self.is_kda_layer(i) for i in range(self.num_hidden_layers))

    @property
    def num_mla_layers(self) -> int:
        return self.num_hidden_layers - self.num_kda_layers

    @property
    def num_kv_heads(self) -> int:
        return self.num_key_value_heads


# Kimi-K3.1-Pro DP8 prefill on one 8-rank sm_10x node: every rank is its own
# prefill executor (group 1) while the eight ranks form one decode group. A
# STRUCTURAL PRIOR, not a regression fit (``fitted=False``):
#
# * Calibrated DSA indexer quadratic term (``0.02`` per 1e9 causal attention
#   pairs, i.e. 2,000 token-equivalents per 1e9 pairs): while most layers are
#   linear-time KDA and DSA attends over a fixed top-k, the 24 DSA layers run
#   an O(L^2) FP8 indexer score GEMM + ReLU/top-k scan over the full prompt.
#   Negligible at short prompts (<0.5% at 4K), ~6.6% of linear cost at 64K so
#   longer 64K+ prompts balance across DP ranks and cut straggler handoff skew.
# * Computed tokens are the unit: 1.0 per 100K computed tokens, so the packer
#   balances computed tokens first, exactly as it would without a profile.
# * Each item row costs 512 token-equivalents (0.512 per 100 rows): a sequence
#   carries fixed work no token count shows -- its recurrent state slot, its
#   sampling row and its Host KV offload -- so a rank with many short prompts
#   is not scored as idle next to one long prompt.
# * Each chunk costs 8,192 token-equivalents: a micro-batch pass carries the
#   streamed expert exchange and its weight schedule once, whatever its row
#   count.
# * No intercept: only score differences between ranks reach a decision.
#
# The packer consumes only the ranking these scores induce, so a fit may
# rescale all four terms together without changing a placement; it must
# replace this entry before the predicted seconds are read as seconds.
register_executor_cost_profile_spec(
    {
        "model": "kimi-k3.1-pro",
        "machine": "sm10x",
        "group_size": 1,
        "world_size": 8,
        "fitted_world_size": 8,
        "compute_capability": (10, None),
        # The sm_10x data-centre parts this deployment runs on.
        "memory_gib": (150.0, 320.0),
        "intercept": 0.0,
        "per_1e5_computed_tokens": 1.0,
        "per_1e9_attention_pairs": 0.02,
        "per_100_item_rows": 0.512,
        "per_chunk": 0.08192,
        "fitted": False,
    }
)
